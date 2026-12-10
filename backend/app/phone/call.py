"""One phone call with a flow.

    caller's audio → (voice isolation) → voice activity → Smart Turn at each short pause → Whisper → the flow's turn
    the flow's reply, sentence by sentence → TTS → 8 kHz → the call

Speaking over the reply pauses it; it stops only when real words arrive (a cough or the line's echo
comes back as nothing, or as the reply's own words, and the reply goes on). The flow is then told
what the caller heard of it (`interrupted`).

How the call listens and speaks (speech-to-text model, language, speed, barge-in, end of turn, voice
isolation) is set per agent (schema.VoiceSettings); it follows the agent that spoke last.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from typing import Any

import numpy as np

from .. import voice
from ..schema import VoiceSettings
from .isolate import CallIsolator
from .sip import FRAME, RATE, Call

log = logging.getLogger("phone")

FRAME_MS = 20
# Voice activity.
START_MS, BARGE_MS = 160, 280     # this much voice opens an utterance (more while the reply plays)
CHECK_MS, MAX_PAUSE_MS = 250, 2000  # a pause this long asks Smart Turn; this long ends the turn anyway
PREROLL_MS, MAX_MS = 300, 30000
MARGIN, BARGE_MARGIN, MIN_DB = 12, 18, -52
MAX_CALL_S = 20 * 60


# ── what a reply sounds like ─────────────────────────────────────────────────

def speakable(text: str) -> str:
    """A reply read aloud: no Markdown, links or emoji."""
    t = re.sub(r"```[\s\S]*?```", " ", text)
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", t)
    t = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", t)
    t = re.sub(r"https?://\S+", " ", t)
    t = re.sub(r"`([^`]*)`", r"\1", t)
    t = re.sub(r"(?m)^\s{0,3}(#{1,6}|>|[-*+]|\d+[.)])\s+", "", t)
    t = re.sub(r"[*_~#|]+", " ", t)
    t = re.sub(r"[\U0001F000-\U0001FAFF☀-➿️]", " ", t)
    return re.sub(r"[ \t]+", " ", t).strip()


_SENTENCE = re.compile(r"^[\s\S]*?(?:[.!?…;:](?=[\"'”’)\]]*\s)|\n+)")
_WORDY = re.compile(r"\w")


def cut_sentences(buf: str, final: bool = False) -> tuple[list[str], str]:
    """The finished sentences off the front of `buf`, and the rest."""
    out, rest = [], buf
    while True:
        m = _SENTENCE.match(rest)
        cut = m.end() if m else -1
        if cut < 0 and len(rest) > 180:
            comma = rest.rfind(", ", 0, 180)
            if comma > 40:
                cut = comma + 1
        if cut < 0:
            break
        s, rest = rest[:cut].strip(), rest[cut:]
        if _WORDY.search(s):
            out.append(s)
    if final and _WORDY.search(rest):
        out.append(rest.strip())
        rest = ""
    return out, rest


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def is_echo(text: str, said: str) -> bool:
    """Mostly the reply's own words: the line or the handset leaking the reply back."""
    w, s = words(text), set(words(said))
    return len(w) >= 2 and sum(x in s for x in w) >= 0.7 * len(w)


# ── speaking ─────────────────────────────────────────────────────────────────

class Speaker:
    """Turns a turn's events into speech, 20 ms at a time for the call (`next_frame`)."""

    def __init__(self, synth: Callable[..., np.ndarray], args: Callable[[str | None], tuple] = lambda node: ()):
        self.synth = synth            # blocking: text, *args(the box that says it) → float32 at 8 kHz
        self.args = args
        self.queue: deque[dict[str, Any]] = deque()
        self.said: list[str] = []
        self.held = False
        self.gen = 0
        self.new_turn()

    def new_turn(self) -> None:
        self.streams: dict[str, dict[str, Any]] = {}
        self.spoken: set[str] = set()
        self.muted = False
        self.held = False
        self.messages: dict[str, dict[str, Any]] = {}
        self.played: list[dict[str, str]] = []
        self.current: dict[str, Any] | None = None
        self.count = 0

    @property
    def playing(self) -> bool:
        return bool(self.queue)

    def _message(self, node: str | None, progress: bool = False) -> str:
        self.count += 1
        key = f"m{self.count}"
        self.messages[key] = {"node": node, "progress": progress}
        return key

    def on_event(self, ev: dict[str, Any]) -> None:
        if self.muted:
            return
        kind = ev["type"]
        if kind == "token":
            s = self.streams.setdefault(ev.get("id") or "", {"node": ev.get("node"), "buf": "", "text": "",
                                                              "key": self._message(ev.get("node")), "closed": False})
            s["buf"] += ev["text"]
            s["text"] += ev["text"]
            done, s["buf"] = cut_sentences(s["buf"])
            for x in done:
                self.say(x, s["key"])
        elif kind == "message":
            progress = ev.get("kind") == "progress"
            open_ = next((s for s in self.streams.values() if s["node"] == ev.get("node") and not s["closed"]), None)
            if open_:
                open_["closed"] = True
                self.messages[open_["key"]]["progress"] = progress
                text, streamed = ev.get("text", "").strip(), open_["text"].strip()
                if text.startswith(streamed):
                    tail = open_["buf"] + text[len(streamed):]
                elif progress:
                    # The model wrote its own words next to the tool call (queued as they came,
                    # then dropped by the engine): what has not started playing goes, and the
                    # tool's fixed text is said instead.
                    self.queue = deque(q for q in self.queue if q["key"] != open_["key"] or q["pos"] > 0)
                    tail = text
                else:
                    tail = open_["buf"]
                for x in cut_sentences(tail, True)[0]:
                    self.say(x, open_["key"])
            else:
                key = self._message(ev.get("node"), progress)
                for x in cut_sentences(ev.get("text", ""), True)[0]:
                    self.say(x, key)
            self.spoken.add(ev.get("text", ""))
        elif kind == "done":
            for s in self.streams.values():
                if not s["closed"]:
                    for x in cut_sentences(s["buf"], True)[0]:
                        self.say(x, s["key"])
            for m in ev.get("messages") or []:
                if m.get("role") == "assistant" and m["text"] not in self.spoken \
                        and not any(s["text"] == m["text"] for s in self.streams.values()):
                    key = self._message(m.get("node"), m.get("kind") == "progress")
                    for x in cut_sentences(m["text"], True)[0]:
                        self.say(x, key)
            self.streams = {}

    def recent(self) -> str:
        return " ".join(self.said)

    def say(self, text: str, key: str | None = None) -> None:
        clean = speakable(text)
        if not clean:
            return
        key = key or self._message(None)
        self.said = (self.said + [clean])[-3:]
        gen = self.gen
        node = (self.messages.get(key) or {}).get("node")
        audio = asyncio.get_running_loop().run_in_executor(None, self.synth, clean, *self.args(node))
        item = {"audio": audio, "text": clean, "key": key, "pos": 0, "gen": gen}
        audio.add_done_callback(lambda f: not f.cancelled() and f.exception() and log.warning("phone: TTS failed: %s", f.exception()))
        self.queue.append(item)

    def next_frame(self) -> np.ndarray | None:
        """The next 20 ms of the reply, or None (silence: nothing ready, held, or nothing to say)."""
        while self.queue and not self.held:
            item = self.queue[0]
            fut = item["audio"]
            if not fut.done():
                return None
            audio = None if fut.cancelled() or fut.exception() else fut.result()
            if audio is None or item["pos"] >= len(audio):
                self.queue.popleft()
                if audio is not None:
                    self.played.append({"key": item["key"], "text": item["text"]})
                self.current = None
                continue
            self.current = item
            frame = audio[item["pos"]:item["pos"] + FRAME]
            item["pos"] += FRAME
            return np.pad(frame, (0, FRAME - len(frame))) if len(frame) < FRAME else frame
        return None

    def heard(self) -> dict[str, Any]:
        """What the caller heard of the message being spoken (or the last one): {node, heard}."""
        cur = self.current
        key = cur["key"] if cur else (self.played[-1]["key"] if self.played else None)
        msg = self.messages.get(key) if key else None
        if not msg or msg["progress"]:
            return {"node": msg["node"] if msg else None, "heard": ""}
        parts = [p["text"] for p in self.played if p["key"] == key]
        if cur and cur["audio"].done() and not cur["audio"].exception():
            total = len(cur["audio"].result())
            w = cur["text"].split()
            n = math.floor(len(w) * min(1.0, cur["pos"] / total)) if total else 0
            if n:
                parts.append(" ".join(w[:n]))
        return {"node": msg["node"], "heard": " ".join(parts)}

    def hold(self) -> None:
        if self.playing:
            self.held = True

    def resume(self) -> None:
        self.held = False

    def stop(self, mute: bool = True) -> dict[str, Any]:
        cut = self.heard()
        self.gen += 1
        self.queue.clear()
        self.current = None
        self.held = False
        if mute:
            self.muted = True
        return cut


# ── listening ────────────────────────────────────────────────────────────────

def level_db(frame: np.ndarray) -> float:
    return 10 * math.log10(float(np.mean(frame * frame)) + 1e-12)


class Listener:
    """Voice activity on 8 kHz phone frames: calls `on_start()` when speech begins, `on_check(pcm, n)` at
    each short pause, and `on_end(pcm, how)` when the turn ends by the pause alone (`max_pause_ms`)."""

    def __init__(self, *, playing: Callable[[], bool], on_start: Callable[[], None],
                 on_check: Callable[[np.ndarray, int], None], on_end: Callable[[np.ndarray, dict], None]):
        self.playing, self.on_start, self.on_check, self.on_end = playing, on_start, on_check, on_end
        self.max_pause_ms = MAX_PAUSE_MS
        self.floor = -60.0
        self.voiced = 0
        self.silent = 0
        self.speech: list[np.ndarray] | None = None
        self.preroll: deque[np.ndarray] = deque(maxlen=PREROLL_MS // FRAME_MS)
        self.asked = False
        self.check = 0  # bumps when speech resumes or the turn ends: a late Smart Turn answer is ignored

    def feed(self, frame: np.ndarray) -> None:
        level = level_db(frame)
        playing = self.playing()
        loud = level > max(MIN_DB, self.floor + (BARGE_MARGIN if playing else MARGIN))
        if self.speech is None and not loud:
            self.floor = self.floor * 0.9 + level * 0.1 if level < self.floor else self.floor * 0.995 + level * 0.005
        if self.speech is None:
            self.preroll.append(frame)
            self.voiced = self.voiced + 1 if loud else 0
            if self.voiced * FRAME_MS >= (BARGE_MS if playing else START_MS):
                self.speech = list(self.preroll)
                self.preroll.clear()
                self.silent, self.asked = 0, False
                self.on_start()
            return
        self.speech.append(frame)
        if loud:
            self.silent, self.asked = 0, False
            self.check += 1
        else:
            self.silent += 1
        pause = self.silent * FRAME_MS
        if not self.asked and pause >= CHECK_MS:
            self.asked = True
            self.check += 1
            self.on_check(np.concatenate(self.speech), self.check)
        if pause >= self.max_pause_ms or len(self.speech) * FRAME_MS >= MAX_MS:
            keep = len(self.speech) - max(0, self.silent - 10)  # keep 200 ms of the tail
            self.end(np.concatenate(self.speech[:keep]), {"by": "pause", "wait_ms": pause})

    def end(self, pcm: np.ndarray, how: dict) -> None:
        if self.speech is None:
            return
        self.speech, self.voiced = None, 0
        self.check += 1
        self.on_end(pcm, how)


# ── the call ─────────────────────────────────────────────────────────────────

Turn = Callable[..., AsyncIterator[dict[str, Any]]]


class PhoneCall:
    """A call talking to one flow. `turn(message=…, conversation_id=…, interrupted=…)` runs a turn
    (ConversationService.turn bound to the project). `voices` holds each agent's settings by box id and
    `first` names the agent the call starts with; `stt_model` serves agents that name none."""

    def __init__(self, call: Call, turn: Turn, *, stt_model: str = "stt", note: Callable[[str], None] = lambda s: None,
                 voices: dict[str, VoiceSettings] | None = None, first: str | None = None):
        self.call, self.turn, self.stt_model, self.note = call, turn, stt_model, note
        self.voices = voices or {}
        self.settings = self.voices.get(first) or VoiceSettings()  # of the agent that spoke last
        # The caller's voice is learnt from the start when any agent may want it isolated.
        self.isolator = CallIsolator(voice.ISOLATE.get, note) if any(v.isolate for v in self.voices.values()) else None
        self.speaker = Speaker(self._synth, args=lambda node: ((self.voices.get(node) or self.settings).speed,))
        self.listener = Listener(playing=lambda: self.speaker.playing, on_start=self._on_start,
                                 on_check=self._on_check, on_end=self._on_end)
        self._over_reply = False                   # the utterance being heard began while the reply played
        self._apply()
        self.cid: str | None = None
        self.running: asyncio.Task | None = None   # the flow's turn in progress
        self.tools_open = 0
        self.over_busy = False
        self.cut: dict[str, Any] | None = None
        self.early: dict[str, Any] | None = None   # {pcm, stt}: text started at the pause, before Smart Turn decided
        self.lines: list[str] = []                 # what was said, for the status
        self._utterances: asyncio.Queue = asyncio.Queue()
        call.rtp.on_audio = self._on_audio
        call.rtp.source = self.speaker.next_frame
        self._frame = np.zeros(0, np.float32)

    # the agent's settings
    def _apply(self) -> None:
        s = self.settings
        pause = s.max_pause_ms if s.smart_turn else s.end_pause_ms
        self.listener.max_pause_ms = min(max(pause, 300), 6000)
        if self.isolator:
            self.isolator.wanted = s.isolate

    def _use(self, node: str | None) -> None:
        """From here the call follows this agent's settings (other boxes change nothing)."""
        if node in self.voices:
            self.settings = self.voices[node]
            self._apply()

    def _talked_over(self) -> bool:
        """The reply is playing and may not be interrupted: what is heard now is not a turn."""
        return self.speaker.playing and not self.settings.barge_in

    # blocking helpers, run in worker threads
    def _synth(self, text: str, speed: float = 1.0) -> np.ndarray:
        audio, rate, _ = voice.speak(text, speed)
        return voice.resample(audio, rate, RATE) * 0.9

    def _stt(self, pcm: np.ndarray, prompt: str) -> dict[str, Any]:
        s = self.settings
        model = s.stt_model if s.stt_model in voice.STT_PARTS else self.stt_model
        return voice.transcribe(pcm, RATE, None if s.language == "auto" else s.language or "tr", prompt, model)

    def _bg(self, fn, *args) -> asyncio.Future:
        return asyncio.get_running_loop().run_in_executor(None, fn, *args)

    # audio in (the event loop, every 20 ms)
    def _on_audio(self, samples: np.ndarray) -> None:
        if self.isolator:
            samples = self.isolator.feed(samples)
        self._frame = np.concatenate([self._frame, samples])
        while len(self._frame) >= FRAME:
            frame, self._frame = self._frame[:FRAME], self._frame[FRAME:]
            self.listener.feed(frame)

    def _on_start(self) -> None:
        self._over_reply = self.speaker.playing
        if not self.settings.barge_in:
            return
        if self.speaker.playing:
            self.speaker.hold()  # maybe a barge-in: decided when the words are known
        elif self.running and not self.running.done():
            self.over_busy = True

    def _on_check(self, pcm: np.ndarray, check: int) -> None:
        if not self.settings.smart_turn or self._talked_over():
            return  # no model to ask: the pause alone ends the turn
        stt = self._bg(self._stt, pcm, self.speaker.recent())
        stt.add_done_callback(lambda f: f.exception())  # read here so an unused failure is not logged as lost
        self.early = {"pcm": pcm, "stt": stt}
        turn = self._bg(voice.turn_complete, pcm, RATE)

        def decided(f: asyncio.Future) -> None:
            if f.cancelled() or f.exception():
                return
            r = f.result()
            if r["complete"] and self.listener.check == check:
                self.listener.end(pcm, {"by": "model", "probability": r["probability"]})
        turn.add_done_callback(decided)

    def _on_end(self, pcm: np.ndarray, how: dict) -> None:
        early = self.early if self.early and self.early["pcm"] is pcm else None
        self.early = None
        if self._talked_over():
            self.lines.append(f"(ignored speech over the reply, {len(pcm) / RATE:.1f}s)")
            return
        self._utterances.put_nowait((pcm, how, early, self._over_reply))

    # the conversation
    async def run(self) -> None:
        self.note(f"call from {self.call.caller}: talking to the flow")
        await self.send(None)  # like picking up: the flow speaks first
        worker = asyncio.get_running_loop().create_task(self._hear_loop())
        try:
            await asyncio.wait_for(self.call.ended.wait(), MAX_CALL_S)
        except asyncio.TimeoutError:
            self.note("call too long: hanging up")
            await self.call.hangup()
        finally:
            worker.cancel()
            if self.running and not self.running.done():
                self.running.cancel()
            if self.isolator:
                self.isolator.close()

    async def _hear_loop(self) -> None:
        while True:
            pcm, how, early, over_reply = await self._utterances.get()
            try:
                await self._heard(pcm, how, early, over_reply)
            except Exception as exc:  # noqa: BLE001 - one bad utterance must not end the call
                log.exception("phone: utterance failed")
                self.note(f"could not hear: {type(exc).__name__}: {exc}")
                self.speaker.resume()

    async def _heard(self, pcm: np.ndarray, how: dict, early: dict | None, over_reply: bool = False) -> None:
        t0 = time.perf_counter()
        r = await (early["stt"] if early else self._bg(self._stt, pcm, self.speaker.recent()))
        text = r["text"]
        echo = self.speaker.held and is_echo(text, self.speaker.recent())
        ms = round((time.perf_counter() - t0) * 1000)
        if not text or echo:
            self.lines.append(f"(ignored {r.get('dropped') or text or 'noise'!r}, {len(pcm) / RATE:.1f}s)")
            self.speaker.resume()  # not words: the paused reply goes on
            return
        if self.isolator and not over_reply:
            self.isolator.learn(pcm)  # real words, and none of the reply in them
        self.lines.append(f"caller: {text}")
        log.info("phone: heard %r (%.1fs audio, end by %s, text %d ms)", text, len(pcm) / RATE, how.get("by"), ms)
        if self.cut is None and (self.speaker.held or (self.over_busy and self.running and not self.running.done())):
            self.cut = self.speaker.stop()
        self.speaker.stop(mute=False)
        cut, self.cut, self.over_busy = self.cut, None, False
        await self.say(text, cut)

    async def say(self, text: str, cut: dict[str, Any] | None) -> None:
        """A transcribed utterance; `cut` when the caller spoke over the flow: a turn still running is
        cancelled, unless one of its tools is running (that one finishes first)."""
        if cut and self.running and not self.running.done() and self.tools_open == 0:
            self.running.cancel()
        while self.running and not self.running.done():
            try:
                await asyncio.shield(self.running)
            except (asyncio.CancelledError, Exception):  # noqa: BLE001 - the old turn's end, whatever it was
                pass
        await self.send(text, cut)

    async def send(self, message: str | None, cut: dict[str, Any] | None = None) -> None:
        self.running = asyncio.get_running_loop().create_task(self._turn(message, cut))
        # not awaited: listening goes on while the flow answers

    async def _turn(self, message: str | None, cut: dict[str, Any] | None) -> None:
        self.speaker.new_turn()
        self.tools_open = 0
        async for ev in self.turn(message=message, conversation_id=self.cid, interrupted=cut):
            if ev["type"] in ("token", "message"):
                self._use(ev.get("node"))
            self.speaker.on_event(ev)
            kind = ev["type"]
            if kind == "start":
                self.cid = ev["conversation_id"]
            elif kind == "tool":
                self.tools_open += 1 if ev.get("phase") == "call" else -1
            elif kind == "done":
                for m in ev.get("messages") or []:
                    if m.get("role") == "assistant":
                        self._use(m.get("node"))
                        self.lines.append(f"flow: {m['text'][:200]}")
            elif kind == "error":
                self.note(f"the flow failed: {ev.get('message')}")
                self.speaker.say("Üzgünüm, bir sorun oluştu.")
