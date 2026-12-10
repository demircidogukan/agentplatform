"""Phone calls (app/phone/): G.711, SIP over a fake provider on 127.0.0.1, and a call's conversation
with the voice models and the flow faked."""

from __future__ import annotations

import asyncio
import struct
import time

import numpy as np
import pytest

from app import phone as phone_service
from app import voice
from app.phone import call as phone_call
from app.phone import isolate, sip
from app.phone.call import Listener, PhoneCall, Speaker, cut_sentences, is_echo, speakable
from app.schema import VoiceSettings
from tests.conftest import edge, node, project


def tone(seconds: float, rate: int = sip.RATE, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return (amp * np.sin(2 * np.pi * 300 * t)).astype(np.float32)


# ── G.711 and SIP pieces ─────────────────────────────────────────────────────

def test_g711_round_trip():
    x = tone(0.1)
    for codec in (sip.PCMU, sip.PCMA):
        data = sip.g711_encode(x, codec)
        assert len(data) == len(x)
        assert np.abs(sip.g711_decode(data, codec) - x).max() < 0.02
    assert sip.g711_encode(np.zeros(1), sip.PCMU) == b"\xff"
    assert sip.g711_encode(np.zeros(1), sip.PCMA) == b"\xd5"


def test_digest_matches_rfc2617():
    challenge = 'Digest realm="testrealm@host.com", qop="auth,auth-int", nonce="dcd98b7102dd2f0e8b11d0f600bfb0c093", opaque="5ccc069c403ebaf9f0171e9517f40e41"'
    out = sip.digest(challenge, "GET", "/dir/index.html", "Mufasa", "Circle Of Life", cnonce="0a4f113b")
    assert 'response="6629fae49393a05397450978507c4ef1"' in out and 'opaque="5ccc069c403ebaf9f0171e9517f40e41"' in out


def test_parse_message_and_sdp():
    raw = ("INVITE sip:90850@10.0.0.2:5060 SIP/2.0\r\nv: SIP/2.0/UDP 1.2.3.4;branch=z9hG4bKa, SIP/2.0/UDP 5.6.7.8;branch=z9hG4bKb\r\n"
           'f: "Ali" <sip:905551112233@sip.example>;tag=abc\r\nTo: <sip:90850@sip.example>\r\ni: x1\r\nCSeq: 7 INVITE\r\n\r\n'
           "v=0\r\nc=IN IP4 9.9.9.9\r\nm=audio 4000 RTP/AVP 18 8 0 101\r\nc=IN IP4 8.8.8.8\r\na=rtpmap:101 telephone-event/8000\r\n")
    m = sip.Msg.parse(raw.encode())
    assert m.method == "INVITE" and len(m.all("via")) == 2 and m.cseq == (7, "INVITE")
    assert sip.user_of(m.get("from")) == "905551112233" and sip.tag_of(m.get("from")) == "abc"
    assert sip.parse_sdp(m.body) == {"ip": "8.8.8.8", "port": 4000, "pts": [18, 8, 0, 101], "dtmf": 101}
    assert b"Content-Length: 0" in sip.Msg("SIP/2.0 200 OK", [("call-id", "x")]).encode()


def test_sentences_and_echo():
    assert cut_sentences("Merhaba. Nasıl yardım edeb") == (["Merhaba."], " Nasıl yardım edeb")
    assert cut_sentences("Tamam", final=True) == (["Tamam"], "")
    assert speakable("**Bakiye:** [link](http://x) 100 TL 🎉") == "Bakiye: link 100 TL"
    assert is_echo("bakiyeniz yüz lira", "Bakiyeniz yüz lira.") and not is_echo("hayır", "Bakiyeniz yüz lira.")


# ── SIP against a fake provider ──────────────────────────────────────────────

class Provider(asyncio.DatagramProtocol):
    """Asks for the password once, then accepts the registration; can place a call."""

    def __init__(self):
        self.got: asyncio.Queue = asyncio.Queue()
        self.transport = None
        self.accept = True

    def connection_made(self, transport):
        self.transport = transport

    def datagram_received(self, data, addr):
        if not data.strip():
            return
        m = sip.Msg.parse(data)
        if m.method == "REGISTER":
            ok = self.accept and "authorization" in dict(m.headers)
            first = "SIP/2.0 200 OK" if ok else "SIP/2.0 401 Unauthorized"
            extra = [("contact", m.get("contact").split(";expires")[0] + ";expires=60")] if ok else \
                [("www-authenticate", 'Digest realm="test", nonce="n1", qop="auth"')]
            headers = [("via", m.get("via")), ("from", m.get("from")), ("to", m.get("to") + ";tag=p"),
                       ("call-id", m.get("call-id")), ("cseq", m.get("cseq")), *extra]
            self.transport.sendto(sip.Msg(first, headers).encode(), addr)
        self.got.put_nowait((m, addr))

    async def next(self, what: str) -> sip.Msg:
        while True:
            m, _ = await asyncio.wait_for(self.got.get(), 5)
            if (m.method or str(m.status)) == what:
                return m


class Media(asyncio.DatagramProtocol):
    def __init__(self):
        self.packets: list[bytes] = []

    def connection_made(self, transport):
        self.transport = transport

    def datagram_received(self, data, addr):
        self.packets.append(data)
        self.addr = addr


async def test_registers_answers_a_call_and_carries_audio():
    loop = asyncio.get_running_loop()
    pt, provider = await loop.create_datagram_endpoint(Provider, local_addr=("127.0.0.1", 0))
    mt, media = await loop.create_datagram_endpoint(Media, local_addr=("127.0.0.1", 0))
    pport, mport = pt.get_extra_info("sockname")[1], mt.get_extra_info("sockname")[1]
    calls, heard = [], []

    async def on_call(call):
        calls.append(call)
        call.rtp.on_audio = heard.append
        frames = iter([tone(0.02)] * 10)
        call.rtp.source = lambda: next(frames, None)
        await call.ended.wait()

    phone = sip.SipPhone("127.0.0.1", "90850", "secret", on_call=on_call, port=pport)
    await phone.start()
    try:
        reg = await provider.next("REGISTER")
        assert "authorization" not in dict(reg.headers)
        reg = await provider.next("REGISTER")
        assert 'username="90850"' in reg.get("authorization") and "qop=auth" in reg.get("authorization")
        for _ in range(50):
            if phone.state == "registered":
                break
            await asyncio.sleep(0.02)
        assert phone.state == "registered"

        sdp = f"v=0\r\nc=IN IP4 127.0.0.1\r\nm=audio {mport} RTP/AVP 0 101\r\na=rtpmap:101 telephone-event/8000\r\n"
        invite = sip.Msg(f"INVITE sip:90850@{phone.local[0]}:{phone.local[1]} SIP/2.0", [
            ("via", "SIP/2.0/UDP 127.0.0.1;branch=z9hG4bKinv"), ("from", "<sip:905551112233@test>;tag=c1"),
            ("to", "<sip:90850@test>"), ("call-id", "call-1"), ("cseq", "1 INVITE"),
            ("contact", f"<sip:905551112233@127.0.0.1:{pport}>"), ("content-type", "application/sdp")], sdp)
        pt.sendto(invite.encode(), phone.local)
        assert (await provider.next("100")).status == 100
        ok = await provider.next("200")
        assert ok.cseq == (1, "INVITE") and sip.tag_of(ok.get("to")) and "PCMU/8000" in ok.body
        rtp_port = sip.parse_sdp(ok.body)["port"]
        ack = sip.Msg(f"ACK sip:90850@{phone.local[0]} SIP/2.0", [("via", "SIP/2.0/UDP 127.0.0.1;branch=z9hG4bKack"),
                      ("from", invite.get("from")), ("to", ok.get("to")), ("call-id", "call-1"), ("cseq", "1 ACK")])
        pt.sendto(ack.encode(), phone.local)
        for i in range(5):  # the caller speaks: five frames of μ-law
            mt.sendto(struct.pack("!BBHII", 0x80, 0, i, i * 160, 7) + sip.g711_encode(tone(0.02), sip.PCMU), ("127.0.0.1", rtp_port))
        await asyncio.sleep(0.3)
        assert calls and calls[0].caller == "905551112233" and calls[0].acked.is_set()
        assert len(heard) == 5 and np.abs(heard[0]).max() > 0.2
        assert len(media.packets) >= 10 and media.packets[0][1] & 0x7F == 0
        assert any(p[12:] != b"\xff" * 160 for p in media.packets)  # the tone, then silence

        bye = sip.Msg(f"BYE sip:90850@{phone.local[0]} SIP/2.0", [("via", "SIP/2.0/UDP 127.0.0.1;branch=z9hG4bKbye"),
                      ("from", invite.get("from")), ("to", ok.get("to")), ("call-id", "call-1"), ("cseq", "2 BYE")])
        pt.sendto(bye.encode(), phone.local)
        assert (await provider.next("200")).cseq == (2, "BYE")
        await asyncio.wait_for(calls[0].ended.wait(), 2)
        assert calls[0].end_reason == "the caller hung up" and not phone.calls
    finally:
        await phone.stop()
        pt.close()
        mt.close()


# ── a call's conversation ────────────────────────────────────────────────────

def test_listener_ends_a_turn_after_the_pause():
    ended, checks = [], []
    lis = Listener(playing=lambda: False, on_start=lambda: None, on_check=lambda pcm, n: checks.append(len(pcm)),
                   on_end=lambda pcm, how: ended.append((len(pcm), how["by"])))
    for _ in range(25):
        lis.feed(np.zeros(160, np.float32) + 1e-4)
    for f in np.split(tone(1.0), 50):
        lis.feed(f)
    for _ in range(110):
        lis.feed(np.zeros(160, np.float32) + 1e-4)
    assert checks and ended and ended[0][1] == "pause"


class FakeRtp:
    def __init__(self):
        self.on_audio = self.source = None


class FakeCall:
    caller = "905551112233"

    def __init__(self):
        self.rtp = FakeRtp()
        self.ended = asyncio.Event()

    async def hangup(self):
        self.ended.set()


async def test_call_greets_hears_and_answers(monkeypatch):
    monkeypatch.setattr(voice, "speak", lambda text, speed=1.0: (np.full(2400, 0.1, np.float32), 24000, 1))
    monkeypatch.setattr(voice, "transcribe", lambda pcm, rate, lang, prompt, model: {"text": "Bakiyem ne kadar?"})
    monkeypatch.setattr(voice, "turn_complete", lambda pcm, rate: {"complete": True, "probability": 0.9})
    turns = []

    async def turn(message=None, conversation_id=None, interrupted=None):
        turns.append((message, conversation_id, interrupted))
        yield {"type": "start", "conversation_id": "c1"}
        yield {"type": "token", "id": "a", "node": "agent", "text": "Merhaba. " if message is None else "Bakiyeniz "}
        text = "Merhaba. Size nasıl yardımcı olabilirim?" if message is None else "Bakiyeniz 100 TL."
        yield {"type": "message", "node": "agent", "kind": "reply", "text": text}
        yield {"type": "done", "messages": [{"role": "assistant", "text": text, "node": "agent"}]}

    call = FakeCall()
    pc = PhoneCall(call, turn)
    task = asyncio.create_task(pc.run())
    await asyncio.sleep(0.2)
    assert turns == [(None, None, None)]
    n = 0
    while call.rtp.source() is not None:
        n += 1
    assert n == 10  # two sentences of 100 ms: 5 frames of 20 ms each
    # the caller speaks, then pauses: Smart Turn says done → the text goes to the flow
    for f in np.split(tone(0.6), 30):
        call.rtp.on_audio(f)
    for _ in range(20):
        call.rtp.on_audio(np.zeros(160, np.float32))
    await asyncio.sleep(0.3)
    assert turns[-1] == ("Bakiyem ne kadar?", "c1", None)
    assert any(line.startswith("caller: Bakiyem") for line in pc.lines)
    call.ended.set()
    await asyncio.wait_for(task, 2)


async def test_speaking_over_the_reply_cuts_it():
    sp = Speaker(lambda text: np.full(1600, 0.1, np.float32))  # 200 ms a sentence
    sp.on_event({"type": "message", "node": "agent", "kind": "reply", "text": "Bir iki üç dört. Beş altı."})
    await asyncio.sleep(0.05)
    for _ in range(5):  # half of the first sentence
        sp.next_frame()
    sp.hold()
    assert sp.next_frame() is None and sp.playing
    cut = sp.stop()
    assert cut == {"node": "agent", "heard": "Bir iki"} and not sp.playing


async def test_a_tools_fixed_text_is_said_after_streamed_tokens():
    said = []
    sp = Speaker(lambda text: said.append(text) or np.zeros(160, np.float32))
    # only a blank token streamed before the tool call
    sp.on_event({"type": "token", "node": "agent", "id": "a", "text": "\n\n"})
    sp.on_event({"type": "message", "node": "agent", "kind": "progress", "text": "Doğum yılınızı kontrol ediyorum."})
    # the model's own words streamed, then the engine replaced them with the tool's text
    sp.on_event({"type": "token", "node": "agent", "id": "b", "text": "\n\nKimliğiniz doğrulandı.\n\n"})
    sp.on_event({"type": "message", "node": "agent", "kind": "progress", "text": "Borç bilgilerinize bakıyorum."})
    # a reply streamed with a leading blank line ends where its message ends
    sp.on_event({"type": "token", "node": "agent", "id": "c", "text": "\n\nBorcunuz 100 dolar. Ne zaman"})
    sp.on_event({"type": "message", "node": "agent", "kind": "reply", "text": "Borcunuz 100 dolar. Ne zaman ödersiniz?"})
    await asyncio.sleep(0.1)
    # the model's words had not started playing: they are not heard
    assert [q["text"] for q in sp.queue] == ["Doğum yılınızı kontrol ediyorum.", "Borç bilgilerinize bakıyorum.",
                                             "Borcunuz 100 dolar.", "Ne zaman ödersiniz?"]
    assert "Kimliğiniz doğrulandı." in said


async def test_a_refused_password_is_not_tried_again():
    loop = asyncio.get_running_loop()
    pt, provider = await loop.create_datagram_endpoint(Provider, local_addr=("127.0.0.1", 0))
    provider.accept = False
    phone = sip.SipPhone("127.0.0.1", "90850", "wrong", on_call=None, port=pt.get_extra_info("sockname")[1])
    await phone.start()
    try:
        for _ in range(100):
            if phone.state == "error":
                break
            await asyncio.sleep(0.02)
        assert phone.state == "error" and "password" in phone.error
        assert all(t.done() for t in phone._tasks[:1])  # the register loop has ended
    finally:
        await phone.stop()
        pt.close()


async def test_direct_mode_takes_calls_from_the_home_network_only():
    loop = asyncio.get_running_loop()
    pt, app = await loop.create_datagram_endpoint(Provider, local_addr=("127.0.0.1", 0))
    calls = []

    async def on_call(call):
        calls.append(call)
        await call.ended.wait()

    phone = sip.SipPhone("", "agent", "", on_call=on_call, port=0, direct=True)
    sip_lan, sip._lan_ip = sip._lan_ip, lambda: "127.0.0.1"
    try:
        await phone.start()
        assert phone.state == "listening" and phone.may_talk("192.168.1.20") and not phone.may_talk("8.8.8.8")
        aport = pt.get_extra_info("sockname")[1]
        reg = sip.Msg(f"REGISTER sip:{phone.local[0]} SIP/2.0", [("via", "SIP/2.0/UDP 127.0.0.1;branch=z9hG4bKr1"),
                      ("from", "<sip:iphone@x>;tag=a"), ("to", "<sip:iphone@x>"), ("call-id", "r1"), ("cseq", "1 REGISTER"),
                      ("contact", f"<sip:iphone@127.0.0.1:{aport}>")])
        pt.sendto(reg.encode(), phone.local)
        ok = await app.next("200")
        assert ok.cseq == (1, "REGISTER") and ok.get("expires") == "3600"
        sdp = "v=0\r\nc=IN IP4 127.0.0.1\r\nm=audio 40000 RTP/AVP 8\r\n"
        invite = sip.Msg(f"INVITE sip:agent@{phone.local[0]} SIP/2.0", [("via", "SIP/2.0/UDP 127.0.0.1;branch=z9hG4bKi1"),
                         ("from", "<sip:iphone@x>;tag=a"), ("to", "<sip:agent@x>"), ("call-id", "c1"), ("cseq", "1 INVITE"),
                         ("contact", f"<sip:iphone@127.0.0.1:{aport}>")], sdp)
        pt.sendto(invite.encode(), phone.local)
        ok = await app.next("200")
        assert "PCMA/8000" in ok.body and calls and calls[0].caller == "iphone"
        await calls[0].hangup()
    finally:
        sip._lan_ip = sip_lan
        await phone.stop()
        pt.close()


def test_the_dialled_name_picks_the_project(monkeypatch):
    from app import phone, storage

    def load(pid):
        if pid in ("collection", "bank-support"):
            return pid
        raise storage.NotFound(pid)

    monkeypatch.setattr(storage, "load_project", load)
    svc = phone.PhoneService(None)
    svc.config = {"project": "collection"}

    def call(uri):
        return type("C", (), {"invite": sip.Msg(f"INVITE {uri} SIP/2.0", [])})()

    assert svc._project_for(call("sip:bank-support@192.168.1.106")) == "bank-support"
    assert svc._project_for(call("sip:agent@192.168.1.106")) == "collection"
    assert svc._project_for(call("sip:908500000000@10.0.0.1:5060")) == "collection"
    assert svc._project_for(call("sip:..%2Fx@192.168.1.106")) == "collection"


# ── each agent's voice settings (the Reply part) ─────────────────────────────

def test_each_agents_voice_settings_and_the_one_that_starts(monkeypatch):
    p = project("p", [
        node("state", "state"),
        node("second", "agent", voice={"speed": 1.2}),
        node("first", "agent", voice={"isolate": True, "stt_model": "stt-small"}),
        node("response", "response"),
    ], [edge("state", "first"), edge("first", "second"), edge("second", "response")])
    voices, first = phone_service.agent_voices(p)
    assert first == "first" and voices["first"].isolate and not voices["second"].isolate
    assert voices["second"].speed == 1.2 and voices["second"].barge_in and voices["second"].language == "tr"
    started = []
    monkeypatch.setattr(voice.Part, "start", lambda self: started.append(self.name))
    phone_service.load_models(voices, "stt")
    assert sorted(started) == ["isolate", "stt", "stt-small", "tts", "turn"]


async def test_a_call_follows_the_settings_of_the_agent_speaking(monkeypatch):
    heard, spoken = [], []
    monkeypatch.setattr(voice, "transcribe",
                        lambda pcm, rate, lang, prompt, model: heard.append((lang, model)) or {"text": "x"})
    monkeypatch.setattr(voice, "speak",
                        lambda text, speed=1.0: spoken.append(speed) or (np.zeros(2400, np.float32), 24000, 1))
    voices = {"a": VoiceSettings(speed=1.3, stt_model="stt-small", language="en", barge_in=False,
                                 smart_turn=False, end_pause_ms=900),
              "b": VoiceSettings(language="auto")}
    pc = PhoneCall(FakeCall(), None, stt_model="stt-large", voices=voices, first="a")
    assert pc.listener.max_pause_ms == 900 and pc.isolator is None
    pc._stt(tone(0.1), "")
    pc.speaker.on_event({"type": "message", "node": "a", "kind": "reply", "text": "Bir."})
    pc.speaker.on_event({"type": "message", "node": "b", "kind": "reply", "text": "İki."})
    await asyncio.sleep(0.1)
    assert sorted(spoken) == [1.0, 1.3]
    # "a" lets nobody speak over it: what is heard while it talks is not a turn
    pc._on_start()
    assert not pc.speaker.held
    pc._on_end(tone(0.5), {"by": "pause"})
    assert pc._utterances.empty() and pc.lines[-1].startswith("(ignored speech over the reply")
    pc._use("a-box-that-is-no-agent")
    assert pc.listener.max_pause_ms == 900
    pc._use("b")
    assert pc.listener.max_pause_ms == 2000 and not pc._talked_over()
    pc._on_start()
    assert pc.speaker.held
    pc._stt(tone(0.1), "")
    assert heard == [("en", "stt-small"), (None, "stt-large")]


class FakeIsolator:
    def __init__(self, model, note):
        self.wanted, self.learnt, self.fed = False, [], 0

    def learn(self, utterance):
        self.learnt.append(len(utterance))

    def feed(self, samples):
        self.fed += len(samples)
        return samples


async def test_the_callers_voice_is_learnt_from_what_they_really_said(monkeypatch):
    monkeypatch.setattr(phone_call, "CallIsolator", FakeIsolator)
    said = iter(["Merhaba", "", "Evet"])
    monkeypatch.setattr(voice, "transcribe", lambda pcm, rate, lang, prompt, model: {"text": next(said)})
    pc = PhoneCall(FakeCall(), None, voices={"a": VoiceSettings(isolate=True), "b": VoiceSettings()}, first="b")
    assert pc.isolator and not pc.isolator.wanted  # learnt from the start, used when an agent asks
    pc._use("a")
    assert pc.isolator.wanted

    async def say(text, cut):
        pass

    pc.say = say
    await pc._heard(tone(1.0), {"by": "pause"}, None)
    await pc._heard(tone(0.5), {"by": "pause"}, None)                    # no words: noise
    await pc._heard(tone(0.8), {"by": "pause"}, None, over_reply=True)   # the reply may be in it
    assert pc.isolator.learnt == [8000]
    pc.call.rtp.on_audio(np.zeros(160, np.float32))
    assert pc.isolator.fed == 160


# ── keeping only the caller's voice (phone/isolate.py) ───────────────────────

def noise(seconds: float, seed: int = 0) -> np.ndarray:
    """Noise in the telephone band at the call's rate: no stretch of it repeats."""
    n = int(seconds * sip.RATE)
    spectrum = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    spectrum[np.fft.rfftfreq(n, 1 / sip.RATE) > 3000] = 0
    x = np.fft.irfft(spectrum, n)
    return (0.3 * x / np.abs(x).max()).astype(np.float32)


def test_resampling_keeps_every_sample_in_place():
    x = noise(2.0)
    up, down, rng = isolate.Resampler(up=True), isolate.Resampler(up=False), np.random.default_rng(1)
    out, fed = [], 0
    while fed < len(x):
        n = int(rng.integers(1, 400))
        out.append(down(up(x[fed:fed + n])))
        fed = min(fed + n, len(x))
        assert fed - sum(map(len, out)) <= 32  # no more than 4 ms behind
    y = np.concatenate(out)
    assert np.abs(y[100:] - x[100:len(y)]).max() < 0.005
    assert len(isolate.to_model_rate(x[:12345])) == 2 * 12345


def fake_voxlock(gain: float):
    """voxlock's own streaming code over stand-ins for its two models: the audio comes back times `gain`."""
    core = pytest.importorskip("voxlock.core")

    class Enroll:
        def run(self, outputs, feeds):
            assert feeds["enroll"].shape == (1, core.SAMPLE)
            return [np.zeros(1), np.zeros(1), np.zeros(1)]

    class Chunk:
        def run(self, outputs, feeds):
            seg = feeds["wav"][0]
            k = 1 + (len(seg) - core.NFFT) // core.HOP
            frames = np.stack([seg[j * core.HOP: j * core.HOP + core.NFFT] for j in range(k)])
            return [(frames * core.WIN2 * (gain / core.GAIN))[None].astype(np.float32), feeds["h"], feeds["c"]]

    vl = core.VoxLock.__new__(core.VoxLock)
    vl.enroll, vl.chunk, vl.state = Enroll(), Chunk(), (1, 1, 1)
    return vl


def until(condition, seconds: float = 10.0) -> None:
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.01)


def test_the_isolated_audio_takes_the_place_of_the_plain_one_sample_for_sample():
    x, model = noise(8.0), fake_voxlock(0.5)  # "isolated" here: half as loud, so it can be told apart
    notes, out, fed = [], [], 0
    iso = isolate.CallIsolator(lambda: model, notes.append)

    def feed(upto):
        nonlocal fed
        while fed < upto:
            out.append(iso.feed(x[fed:fed + 160]))
            fed += 160
            if iso.ready:  # a call comes in real time: let the model keep up with it
                until(lambda: fed - (iso._out_at + len(iso._out)) < sip.RATE // 2)

    iso.learn(x[:2 * sip.RATE])
    assert not iso.learnt
    iso.learn(x[2 * sip.RATE:4 * sip.RATE])
    assert iso.learnt
    feed(5 * sip.RATE)  # not wanted: the plain audio, and the model not started
    assert iso._thread is None and np.array_equal(np.concatenate(out), x[:fed])
    iso.wanted = True
    feed(6 * sip.RATE)
    until(lambda: iso.ready)
    feed(len(x))

    def handed_out():
        out.append(iso.feed(np.zeros(0, np.float32)))
        return sum(map(len, out)) >= len(x) - sip.RATE // 5

    until(handed_out)
    y = np.concatenate(out)
    plain, isolated = np.abs(y - x[:len(y)]) < 0.005, np.abs(y - 0.5 * x[:len(y)]) < 0.005
    assert np.all(plain | isolated)          # every sample in its place, none repeated
    assert plain[:5 * sip.RATE].all() and isolated[-sip.RATE:].all()
    assert notes == ["voice isolation is on: only the caller's voice is listened to"]
    iso.wanted = False
    assert np.array_equal(iso.feed(x[:160])[-160:], x[:160])  # back to the plain audio at once
    iso.close()


def test_a_model_that_fails_leaves_the_call_on_the_plain_audio():
    def broken():
        raise RuntimeError("no model")

    x, notes = noise(4.0), []
    iso = isolate.CallIsolator(broken, notes.append)
    iso.wanted = True
    iso.learn(np.concatenate([x[:28000], np.zeros(8000, np.float32)]))
    assert iso._voice_len == 28000  # the silence is no part of the voice sample
    out = [iso.feed(x[i:i + 160]) for i in range(0, 8000, 160)]
    until(lambda: notes)  # said once the model's thread has given up
    out.append(iso.feed(x[8000:8160]))
    assert iso.failed and "no model" in notes[-1] and np.array_equal(np.concatenate(out), x[:8160])
    iso.close()
