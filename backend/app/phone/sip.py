"""A small SIP phone: registers one account with a provider (SIP over UDP) and answers calls with
G.711 audio over RTP. Enough for a provider's "register" mode (Verimor: Gelen Çağrı Yönetimi →
Register Bilgisine), where incoming calls to the number are sent to whoever registered the account.

No public address is needed: registering opens the way through the home router (NAT) and keeps it
open. Sockets bind to the address of the network card that reaches the provider (not 0.0.0.0), and
SIP from any other address than the provider's is dropped.

    phone = SipPhone("sip.verimor.com.tr", "90850…", password, on_call=handler)
    await phone.start()          # registers, re-registers before it runs out
    phone = SipPhone("", "agent", "", on_call=handler, direct=True)
    await phone.start()          # no provider: a SIP app on the home Wi-Fi calls sip:agent@<this PC>

Direct mode is for trying calls for free: it listens on port 5060 of the home network card, says yes
to any REGISTER and answers INVITEs, but only from private addresses (the home network); anything
from the internet is dropped as before.
    async def handler(call): …   # call.audio_in(frame) / call.rtp.source / await call.ended.wait()
"""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import logging
import random
import re
import socket
import struct
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable
from typing import Any

import numpy as np

log = logging.getLogger("phone")

RATE = 8000           # G.711 is 8 kHz
FRAME = 160           # samples in 20 ms
PCMU, PCMA = 0, 8     # RTP payload types
DTMF = 101


# ── G.711 (Python 3.13 has no audioop) ───────────────────────────────────────

def _ulaw_decode_table() -> np.ndarray:
    u = ~np.arange(256) & 0xFF
    exp, mant = (u >> 4) & 7, u & 0x0F
    s = (((mant << 3) + 0x84) << exp) - 0x84
    return np.where(u & 0x80, -s, s).astype(np.int16)


def _alaw_decode_table() -> np.ndarray:
    a = np.arange(256) ^ 0x55
    exp, mant = (a >> 4) & 7, a & 0x0F
    s = np.where(exp == 0, (mant << 4) + 8, ((mant << 4) + 0x108) << np.maximum(exp - 1, 0))
    return np.where(a & 0x80, s, -s).astype(np.int16)


def _top_bit(x: np.ndarray) -> np.ndarray:
    return np.floor(np.log2(np.maximum(x, 1))).astype(np.int64)


def _ulaw_encode_table() -> np.ndarray:
    s = np.arange(-32768, 32768, dtype=np.int64)
    sign = (s < 0).astype(np.int64) << 7
    mag = np.minimum(np.abs(s), 32635) + 0x84
    exp = np.clip(_top_bit(mag) - 7, 0, 7)
    mant = (mag >> (exp + 3)) & 0x0F
    return (~(sign | (exp << 4) | mant) & 0xFF).astype(np.uint8)


def _alaw_encode_table() -> np.ndarray:
    s = np.arange(-32768, 32768, dtype=np.int64)
    sign = (s >= 0).astype(np.int64) << 7
    mag = np.minimum(np.abs(s), 32767)
    exp = np.where(mag < 256, 0, np.clip(_top_bit(mag) - 7, 1, 7))
    mant = np.where(mag < 256, mag >> 4, mag >> (exp + 3)) & 0x0F
    return ((sign | (exp << 4) | mant) ^ 0x55).astype(np.uint8)


_DECODE = {PCMU: _ulaw_decode_table(), PCMA: _alaw_decode_table()}
_ENCODE = {PCMU: _ulaw_encode_table(), PCMA: _alaw_encode_table()}
SILENCE = {PCMU: 0xFF, PCMA: 0xD5}


def g711_decode(data: bytes, codec: int) -> np.ndarray:
    """float32 samples in -1..1."""
    return _DECODE[codec][np.frombuffer(data, np.uint8)].astype(np.float32) / 32768


def g711_encode(x: np.ndarray, codec: int) -> bytes:
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int64) + 32768
    return _ENCODE[codec][pcm].tobytes()


# ── SIP messages ─────────────────────────────────────────────────────────────

COMPACT = {"v": "via", "f": "from", "t": "to", "i": "call-id", "m": "contact", "l": "content-length",
           "c": "content-type", "k": "supported"}


class Msg:
    """One SIP request or response."""

    def __init__(self, first: str, headers: list[tuple[str, str]], body: str = ""):
        self.first, self.headers, self.body = first, headers, body
        parts = first.split(" ", 2)
        self.is_response = parts[0].startswith("SIP/")
        self.status = int(parts[1]) if self.is_response else 0
        self.method = "" if self.is_response else parts[0]
        self.uri = "" if self.is_response else parts[1]

    def all(self, name: str) -> list[str]:
        name = name.lower()
        return [v for k, v in self.headers if k == name]

    def get(self, name: str, default: str = "") -> str:
        found = self.all(name)
        return found[0] if found else default

    @property
    def cseq(self) -> tuple[int, str]:
        n, _, method = self.get("cseq").partition(" ")
        return int(n or 0), method.strip()

    @classmethod
    def parse(cls, data: bytes) -> Msg:
        text = data.decode("utf-8", errors="replace")
        head, _, body = text.partition("\r\n\r\n")
        lines = head.split("\r\n")
        headers: list[tuple[str, str]] = []
        for line in lines[1:]:
            if line[:1] in (" ", "\t") and headers:  # a folded line continues the header above
                k, v = headers[-1]
                headers[-1] = (k, v + " " + line.strip())
                continue
            k, _, v = line.partition(":")
            k = k.strip().lower()
            k = COMPACT.get(k, k)
            # Via and Contact may list several values on one line
            values = _split_commas(v) if k in ("via", "record-route", "route") else [v.strip()]
            headers.extend((k, x) for x in values)
        return cls(lines[0], headers, body)

    def encode(self) -> bytes:
        body = self.body.encode()
        lines = [self.first] + [f"{_title(k)}: {v}" for k, v in self.headers if k != "content-length"]
        lines.append(f"Content-Length: {len(body)}")
        return ("\r\n".join(lines) + "\r\n\r\n").encode() + body


def _split_commas(v: str) -> list[str]:
    out, depth, quote, cur = [], 0, False, ""
    for ch in v:
        if ch == '"':
            quote = not quote
        elif not quote and ch == "<":
            depth += 1
        elif not quote and ch == ">":
            depth -= 1
        if ch == "," and not quote and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def _title(k: str) -> str:
    special = {"call-id": "Call-ID", "cseq": "CSeq", "www-authenticate": "WWW-Authenticate"}
    return special.get(k, "-".join(p.capitalize() for p in k.split("-")))


def tag_of(header: str) -> str:
    m = re.search(r";\s*tag=([^;>\s]+)", header)
    return m.group(1) if m else ""


def uri_of(header: str) -> str:
    """The URI inside a From/To/Contact value."""
    m = re.search(r"<([^>]+)>", header)
    return m.group(1) if m else header.split(";")[0].strip()


def user_of(header: str) -> str:
    m = re.match(r"sips?:([^@;>]+)@", uri_of(header))
    return m.group(1) if m else ""


def digest(challenge: str, method: str, uri: str, user: str, password: str, cnonce: str = "") -> str:
    """The Authorization value answering a 401/407 challenge (MD5, qop=auth when offered)."""
    p = dict(re.findall(r'(\w+)\s*=\s*"?([^",]*)"?', challenge))
    realm, nonce = p.get("realm", ""), p.get("nonce", "")
    md5 = lambda s: hashlib.md5(s.encode()).hexdigest()  # noqa: E731
    ha1, ha2 = md5(f"{user}:{realm}:{password}"), md5(f"{method}:{uri}")
    out = f'Digest username="{user}", realm="{realm}", nonce="{nonce}", uri="{uri}", algorithm=MD5'
    if "auth" in [q.strip() for q in p.get("qop", "").split(",")]:
        cnonce, nc = cnonce or uuid.uuid4().hex[:16], "00000001"
        out += f', response="{md5(f"{ha1}:{nonce}:{nc}:{cnonce}:auth:{ha2}")}", qop=auth, nc={nc}, cnonce="{cnonce}"'
    else:
        out += f', response="{md5(f"{ha1}:{nonce}:{ha2}")}"'
    if "opaque" in p:
        out += f', opaque="{p["opaque"]}"'
    return out


def challenge_of(r: Msg) -> str:
    return r.get("www-authenticate") or r.get("proxy-authenticate")


def parse_sdp(body: str) -> dict[str, Any]:
    """The audio address and payload types of an offer (a c= line under m=audio wins over the session one)."""
    session_ip = media_ip = ""
    port, pts, section = 0, [], ""
    for line in body.splitlines():
        line = line.strip()
        if line.startswith("m="):
            section = line.split()[0][2:]
            if section == "audio" and not port:
                f = line.split()
                port, pts = int(f[1]), [int(x) for x in f[3:] if x.isdigit()]
        elif line.startswith("c=IN IP4 "):
            if not section:
                session_ip = line.split()[-1]
            elif section == "audio" and not media_ip:
                media_ip = line.split()[-1]
    return {"ip": media_ip or session_ip, "port": port, "pts": pts, "dtmf": DTMF if "telephone-event" in body else None}


def make_sdp(ip: str, port: int, codec: int, dtmf_pt: int | None) -> str:
    name = "PCMU" if codec == PCMU else "PCMA"
    fmts = f"{codec}" + (f" {dtmf_pt}" if dtmf_pt is not None else "")
    lines = ["v=0", f"o=- {random.randint(1, 1 << 30)} 1 IN IP4 {ip}", "s=agent", f"c=IN IP4 {ip}", "t=0 0",
             f"m=audio {port} RTP/AVP {fmts}", f"a=rtpmap:{codec} {name}/8000"]
    if dtmf_pt is not None:
        lines += [f"a=rtpmap:{dtmf_pt} telephone-event/8000", f"a=fmtp:{dtmf_pt} 0-16"]
    lines += ["a=ptime:20", "a=sendrecv"]
    return "\r\n".join(lines) + "\r\n"


# ── RTP ──────────────────────────────────────────────────────────────────────

class Rtp(asyncio.DatagramProtocol):
    """One call's audio. Incoming frames go to `on_audio`; every 20 ms `source()` is asked for the next
    160 samples to send (None → silence, which keeps the router's path open)."""

    def __init__(self, codec: int, remote: tuple[str, int], allowed: set[str]):
        self.codec, self.remote, self.allowed = codec, remote, allowed
        self.on_audio: Callable[[np.ndarray], None] = lambda frame: None
        self.source: Callable[[], np.ndarray | None] = lambda: None
        self.transport: asyncio.DatagramTransport | None = None
        self.latched = False
        self.received = 0
        self.sent = 0
        self._seq = random.randint(0, 0xFFFF)
        self._ts = random.randint(0, 0xFFFFFFFF)
        self._ssrc = random.randint(1, 0xFFFFFFFF)
        self._task: asyncio.Task | None = None
        self._talking = False

    def connection_made(self, transport) -> None:
        self.transport = transport

    def datagram_received(self, data: bytes, addr) -> None:
        if addr[0] not in self.allowed and addr[0] != self.remote[0]:
            return
        if len(data) < 12 or data[0] >> 6 != 2:
            return
        if not self.latched and addr != self.remote:
            self.remote = addr  # symmetric RTP: answer where the audio really comes from (NAT)
        self.latched = True
        cc, ext, pt = data[0] & 0x0F, data[0] & 0x10, data[1] & 0x7F
        at = 12 + 4 * cc
        if ext and len(data) >= at + 4:
            at += 4 + 4 * struct.unpack("!H", data[at + 2:at + 4])[0]
        if pt != self.codec:
            return  # DTMF and comfort noise are not listened to
        self.received += 1
        try:
            self.on_audio(g711_decode(data[at:], self.codec))
        except Exception:  # noqa: BLE001 - a bad frame must not end the call
            log.exception("phone: audio frame failed")

    async def run(self) -> None:
        """Sends a packet every 20 ms until cancelled."""
        loop = asyncio.get_running_loop()
        start, n = loop.time(), 0
        silence = bytes([SILENCE[self.codec]]) * FRAME
        while True:
            frame = None
            try:
                frame = self.source()
            except Exception:  # noqa: BLE001
                log.exception("phone: audio source failed")
            payload = g711_encode(frame, self.codec) if frame is not None else silence
            marker = frame is not None and not self._talking
            self._talking = frame is not None
            header = struct.pack("!BBHII", 0x80, (0x80 if marker else 0) | self.codec, self._seq, self._ts, self._ssrc)
            if self.transport:
                self.transport.sendto(header + payload, self.remote)
                self.sent += 1
            self._seq = (self._seq + 1) & 0xFFFF
            self._ts = (self._ts + FRAME) & 0xFFFFFFFF
            n += 1
            delay = start + n * 0.02 - loop.time()
            if delay < -0.2:  # fell far behind (the machine was busy): start the clock again
                start, n, delay = loop.time(), 0, 0
            await asyncio.sleep(max(0.0, delay))

    def start(self) -> None:
        self._task = asyncio.get_running_loop().create_task(self.run())

    def close(self) -> None:
        if self._task:
            self._task.cancel()
        if self.transport:
            self.transport.close()


async def open_rtp(local_ip: str, codec: int, remote: tuple[str, int], allowed: set[str]) -> tuple[Rtp, int]:
    loop = asyncio.get_running_loop()
    for _ in range(50):
        port = random.randrange(20000, 40000, 2)  # RTP takes an even port by custom
        try:
            _, proto = await loop.create_datagram_endpoint(lambda: Rtp(codec, remote, allowed), local_addr=(local_ip, port))
            return proto, port
        except OSError:
            continue
    raise OSError("no free port for audio")


def _lan_ip() -> str:
    """The address of the network card that leads out (the home network's address of this PC)."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect(("192.0.2.1", 9))  # no packet is sent: this only picks the network card
        return probe.getsockname()[0]
    finally:
        probe.close()


class Refused(RuntimeError):
    """The provider turned the account down (wrong username or password)."""


# ── calls and the phone ──────────────────────────────────────────────────────

class Call:
    """One answered call (a SIP dialog plus its audio)."""

    def __init__(self, phone: SipPhone, invite: Msg, addr: tuple[str, int], rtp: Rtp, codec: int, answer: Msg):
        self.phone, self.invite, self.addr, self.rtp, self.codec, self.answer = phone, invite, addr, rtp, codec, answer
        self.id = invite.get("call-id")
        self.caller = user_of(invite.get("from")) or "unknown"
        self.local_tag = tag_of(answer.get("to"))
        self.started = time.time()
        self.acked = asyncio.Event()
        self.ended = asyncio.Event()
        self.end_reason = ""
        self._cseq = random.randint(1000, 9000)

    def finish(self, reason: str) -> None:
        if self.ended.is_set():
            return
        self.end_reason = reason
        self.rtp.close()
        self.ended.set()
        self.phone.calls.pop(self.id, None)
        self.phone.note(f"call from {self.caller} ended: {reason}")

    async def hangup(self) -> None:
        """We end the call (BYE)."""
        if self.ended.is_set():
            return
        self._cseq += 1
        inv = self.invite
        routes = inv.all("record-route")
        target = uri_of(inv.get("contact")) or uri_of(inv.get("from"))
        headers = [("via", self.phone.via()), ("max-forwards", "70"),
                   ("from", self.answer.get("to")), ("to", inv.get("from")),
                   ("call-id", self.id), ("cseq", f"{self._cseq} BYE")]
        headers += [("route", r) for r in routes]
        headers.append(("user-agent", SipPhone.AGENT))
        self.finish("we hung up")
        try:
            r = await self.phone.request(Msg(f"BYE {target} SIP/2.0", headers), self.addr)
            if r.status in (401, 407):
                self._cseq += 1
                headers = [("via", self.phone.via()) if k == "via" else ("cseq", f"{self._cseq} BYE") if k == "cseq" else (k, v)
                           for k, v in headers]
                headers.append(self.phone.answer_challenge(r, "BYE", target))
                await self.phone.request(Msg(f"BYE {target} SIP/2.0", headers), self.addr)
        except Exception as exc:  # noqa: BLE001 - the call is over on our side either way
            log.warning("phone: BYE failed: %s", exc)

    def info(self) -> dict[str, Any]:
        return {"id": self.id, "caller": self.caller, "started": self.started, "codec": "PCMU" if self.codec == PCMU else "PCMA",
                "audio_in": self.rtp.received, "audio_out": self.rtp.sent}


class SipPhone(asyncio.DatagramProtocol):
    AGENT = "AgentStudio/0.1"

    def __init__(self, server: str, user: str, password: str, *, on_call: Callable[[Call], Awaitable[None]],
                 port: int = 5060, domain: str | None = None, expires: int = 300, max_calls: int = 1,
                 direct: bool = False):
        self.server, self.port, self.user, self.password = server, port, user, password
        self.direct = direct
        self.domain = domain or server
        self.on_call, self.expires, self.max_calls = on_call, expires, max_calls
        self.server_ip = ""
        self.allowed: set[str] = set()
        self.local: tuple[str, int] = ("", 0)
        self.transport: asyncio.DatagramTransport | None = None
        self.state = "off"          # off | registering | registered | error | listening (direct)
        self.error = ""
        self.registered_at: float | None = None
        self.calls: dict[str, Call] = {}
        self.log: deque[str] = deque(maxlen=60)
        self._pending: dict[str, asyncio.Future] = {}   # branch → final response
        self._answers: dict[str, Msg] = {}               # call-id → our 200 OK, re-sent until ACK
        self._call_id = f"{uuid.uuid4().hex}@agentstudio"
        self._cseq = 1
        self._tag = uuid.uuid4().hex[:10]
        self._tasks: list[asyncio.Task] = []

    def note(self, text: str) -> None:
        self.log.append(f"{time.strftime('%H:%M:%S')} {text}")
        log.info("phone: %s", text)

    # ── start / stop ──
    async def start(self) -> None:
        loop = asyncio.get_running_loop()
        if self.direct:
            local_ip = _lan_ip()
            self.transport, _ = await loop.create_datagram_endpoint(lambda: self, local_addr=(local_ip, self.port))
            self.local = self.transport.get_extra_info("sockname")[:2]
            self.state = "listening"
            self.note(f"direct mode: call sip:{self.user}@{self.local[0]} from the home network")
            return
        infos = await loop.getaddrinfo(self.server, self.port, family=socket.AF_INET, type=socket.SOCK_DGRAM)
        self.allowed = {i[4][0] for i in infos}
        self.server_ip = infos[0][4][0]
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            probe.connect((self.server_ip, self.port))  # no packet is sent: this only picks the network card
            local_ip = probe.getsockname()[0]
        finally:
            probe.close()
        self.transport, _ = await loop.create_datagram_endpoint(lambda: self, local_addr=(local_ip, 0))
        self.local = self.transport.get_extra_info("sockname")[:2]
        self.note(f"listening on {self.local[0]}:{self.local[1]}, provider {self.server} ({self.server_ip})")
        self._tasks = [loop.create_task(self._register_loop()), loop.create_task(self._keepalive())]

    async def stop(self) -> None:
        for call in list(self.calls.values()):
            await call.hangup()
        if self.state == "registered":
            try:
                await asyncio.wait_for(self._register(0), 3)
            except Exception:  # noqa: BLE001 - leaving anyway
                pass
        for t in self._tasks:
            t.cancel()
        if self.transport:
            self.transport.close()
        self.state = "off"

    # ── registering ──
    async def _register_loop(self) -> None:
        while True:
            try:
                self.state = "registering" if self.state != "registered" else self.state
                granted = await self._register(self.expires)
                self.state, self.error, self.registered_at = "registered", "", time.time()
                self.note(f"registered for {granted} s")
                await asyncio.sleep(max(20, granted * 0.8))
            except asyncio.CancelledError:
                raise
            except Refused as exc:  # trying again would only get this address blocked
                self.state, self.error = "error", str(exc)
                self.note(f"register refused: {exc} (not trying again; fix the settings and start again)")
                return
            except Exception as exc:  # noqa: BLE001 - shown in the status, tried again
                self.state, self.error = "error", str(exc)
                self.note(f"register failed: {exc}")
                await asyncio.sleep(30)

    async def _register(self, expires: int) -> int:
        uri = f"sip:{self.domain}"
        auth: tuple[str, str] | None = None
        for _ in range(3):
            self._cseq += 1
            headers = [("via", self.via()), ("max-forwards", "70"),
                       ("from", f"<sip:{self.user}@{self.domain}>;tag={self._tag}"),
                       ("to", f"<sip:{self.user}@{self.domain}>"), ("call-id", self._call_id),
                       ("cseq", f"{self._cseq} REGISTER"), ("contact", f"{self.contact()};expires={expires}"),
                       ("expires", str(expires)), ("allow", "INVITE, ACK, CANCEL, BYE, OPTIONS, INFO, NOTIFY"),
                       ("user-agent", self.AGENT)]
            if auth:
                headers.append(auth)
            r = await self.request(Msg(f"REGISTER {uri} SIP/2.0", headers), (self.server_ip, self.port))
            if r.status in (401, 407):
                if auth and "stale=true" not in challenge_of(r).lower():
                    raise Refused("wrong username or password (the provider refused it)")
                auth = self.answer_challenge(r, "REGISTER", uri)
                continue
            if 200 <= r.status < 300:
                m = re.search(r"expires=(\d+)", " ".join(r.all("contact")))
                return int(m.group(1)) if m else int(r.get("expires") or expires)
            raise RuntimeError(f"{r.status} {r.first.split(' ', 2)[-1]}")
        raise RuntimeError("the provider kept asking for the password")

    async def _keepalive(self) -> None:
        """A blank line every 25 s keeps the router's path to us open between registrations."""
        while True:
            await asyncio.sleep(25)
            if self.transport:
                self.transport.sendto(b"\r\n\r\n", (self.server_ip, self.port))

    def answer_challenge(self, r: Msg, method: str, uri: str) -> tuple[str, str]:
        challenge = challenge_of(r)
        if not challenge:
            raise RuntimeError(f"{r.status} without a challenge")
        name = "authorization" if r.status == 401 else "proxy-authorization"
        return name, digest(challenge, method, uri, self.user, self.password)

    def via(self) -> str:
        return f"SIP/2.0/UDP {self.local[0]}:{self.local[1]};rport;branch=z9hG4bK{uuid.uuid4().hex[:16]}"

    def contact(self) -> str:
        return f"<sip:{self.user}@{self.local[0]}:{self.local[1]};transport=udp>"

    async def request(self, msg: Msg, addr: tuple[str, int]) -> Msg:
        """Sends a request (again at 0.5, 1, 2, 4 s… as UDP needs) and waits for its final response."""
        branch = re.search(r"branch=([^;\s]+)", msg.get("via")).group(1)
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._pending[branch] = fut
        data, wait, total = msg.encode(), 0.5, 0.0
        try:
            while total < 16:
                self.transport.sendto(data, addr)
                try:
                    return await asyncio.wait_for(asyncio.shield(fut), wait)
                except asyncio.TimeoutError:
                    total += wait
                    wait = min(wait * 2, 4)
            raise RuntimeError(f"no answer from {self.server}")
        finally:
            self._pending.pop(branch, None)

    # ── incoming ──
    def connection_made(self, transport) -> None:
        self.transport = transport

    def may_talk(self, ip: str) -> bool:
        """The provider; in direct mode, anyone on the home network (never the internet)."""
        if ip in self.allowed:
            return True
        return self.direct and ipaddress.ip_address(ip).is_private

    def datagram_received(self, data: bytes, addr) -> None:
        if not self.may_talk(addr[0]) or not data.strip():
            return  # only the provider talks to us; blank lines are keep-alives
        try:
            msg = Msg.parse(data)
        except Exception:  # noqa: BLE001
            return
        if msg.is_response:
            m = re.search(r"branch=([^;\s]+)", msg.get("via"))
            fut = self._pending.get(m.group(1)) if m else None
            if fut and not fut.done() and msg.status >= 200:
                fut.set_result(msg)
            return
        asyncio.get_running_loop().create_task(self._on_request(msg, addr))

    def reply(self, req: Msg, status: int, reason: str, *, to_tag: str = "", extra: list[tuple[str, str]] = (),
              body: str = "", addr: tuple[str, int]) -> Msg:
        to = req.get("to")
        if to_tag and not tag_of(to):
            to = f"{to};tag={to_tag}"
        headers = [("via", v) for v in req.all("via")]
        if req.method == "INVITE" and status < 300:
            headers += [("record-route", r) for r in req.all("record-route")]
        headers += [("from", req.get("from")), ("to", to), ("call-id", req.get("call-id")),
                    ("cseq", req.get("cseq")), ("user-agent", self.AGENT), *extra]
        if body:
            headers.append(("content-type", "application/sdp"))
        out = Msg(f"SIP/2.0 {status} {reason}", headers, body)
        self.transport.sendto(out.encode(), addr)
        return out

    async def _on_request(self, req: Msg, addr: tuple[str, int]) -> None:
        cid = req.get("call-id")
        m = req.method
        if m == "INVITE":
            await self._on_invite(req, addr)
        elif m == "ACK":
            self._answers.pop(cid, None)
            if cid in self.calls:
                self.calls[cid].acked.set()
        elif m == "BYE":
            self.reply(req, 200, "OK", addr=addr)
            if cid in self.calls:
                self.calls[cid].finish("the caller hung up")
        elif m == "CANCEL":
            self.reply(req, 200, "OK", addr=addr)
            call = self.calls.get(cid)
            if call and not call.acked.is_set():
                self._answers.pop(cid, None)
                call.finish("the caller gave up before the answer")
        elif m == "REGISTER" and self.direct:  # a SIP app wants an account: any one will do
            self.reply(req, 200, "OK", addr=addr, extra=[("contact", f"{req.get('contact')};expires=3600"),
                                                         ("expires", "3600")])
        elif m in ("OPTIONS", "INFO", "NOTIFY", "UPDATE"):
            self.reply(req, 200, "OK", addr=addr)
        else:
            self.reply(req, 405, "Method Not Allowed", addr=addr, extra=[("allow", "INVITE, ACK, CANCEL, BYE, OPTIONS, INFO")])

    async def _on_invite(self, req: Msg, addr: tuple[str, int]) -> None:
        cid = req.get("call-id")
        if cid in self._answers:  # the provider did not get our 200 yet
            self.transport.sendto(self._answers[cid].encode(), addr)
            return
        if cid in self.calls:  # a re-INVITE in the call (hold, refresh): keep the audio as it is
            call = self.calls[cid]
            self.reply(req, 200, "OK", to_tag=call.local_tag, addr=addr, extra=[("contact", self.contact())],
                       body=make_sdp(self.local[0], call.rtp.transport.get_extra_info("sockname")[1], call.codec, DTMF))
            return
        self.reply(req, 100, "Trying", addr=addr)
        caller = user_of(req.get("from")) or "unknown"
        if len(self.calls) >= self.max_calls:
            self.note(f"call from {caller} refused: busy")
            self.reply(req, 486, "Busy Here", to_tag=uuid.uuid4().hex[:10], addr=addr)
            return
        sdp = parse_sdp(req.body)
        codec = next((pt for pt in sdp["pts"] if pt in (PCMA, PCMU)), None)
        if codec is None or not sdp["port"]:
            self.note(f"call from {caller} refused: no G.711 audio offered ({sdp['pts']})")
            self.reply(req, 488, "Not Acceptable Here", to_tag=uuid.uuid4().hex[:10], addr=addr)
            return
        tag = uuid.uuid4().hex[:10]
        rtp, port = await open_rtp(self.local[0], codec, (sdp["ip"], sdp["port"]), self.allowed | {sdp["ip"], addr[0]})
        dtmf = DTMF if sdp["dtmf"] is not None and DTMF in sdp["pts"] else None
        answer = self.reply(req, 200, "OK", to_tag=tag, addr=addr, extra=[("contact", self.contact()),
                            ("allow", "INVITE, ACK, CANCEL, BYE, OPTIONS, INFO")],
                            body=make_sdp(self.local[0], port, codec, dtmf))
        call = Call(self, req, addr, rtp, codec, answer)
        self.calls[cid] = call
        self._answers[cid] = answer
        self.note(f"call from {caller} answered ({'PCMU' if codec == PCMU else 'PCMA'}, audio {sdp['ip']}:{sdp['port']})")
        rtp.start()
        asyncio.get_running_loop().create_task(self._resend_answer(call, addr))
        try:
            await self.on_call(call)
        except Exception as exc:  # noqa: BLE001 - one bad call must not stop the phone
            log.exception("phone: call failed")
            self.note(f"call from {caller} failed: {type(exc).__name__}: {exc}")
        finally:
            if not call.ended.is_set():
                await call.hangup()

    async def _resend_answer(self, call: Call, addr: tuple[str, int]) -> None:
        wait = 0.5
        for _ in range(7):
            await asyncio.sleep(wait)
            if call.acked.is_set() or call.ended.is_set() or call.id not in self._answers:
                return
            self.transport.sendto(call.answer.encode(), addr)
            wait = min(wait * 2, 4)
        if not call.acked.is_set() and not call.ended.is_set():
            self._answers.pop(call.id, None)
            await call.hangup()  # never acknowledged: the answer did not get through
