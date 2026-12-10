"""Keeping only the caller's voice on a call, with VoxLock (`voice.ISOLATE`).

The audio passes through unchanged until there are 3 s of the caller's own speech (utterances that came
back as words and were not spoken over the reply). VoxLock takes that as the voice to keep and runs on
its own thread: first over the call so far (a stream started in mid-call can take the caller for
background), then on the new audio, 40 ms or more at a time, a little behind. Every sample keeps its
place, so going between the plain and the isolated audio repeats none. A missing or failing model, or a
machine that cannot keep up, leaves the call on the plain audio.

What to expect on a phone: Turkish recordings through a simulated G.711 line (8 kHz), four pairs of
voices, the fp16 model (calls run the int8 one). The caller was kept. Another voice as loud as the
caller's, speaking alone, came down by 20-40 dB for three pairs and passed for the fourth (at 16 kHz,
which a phone line does not give, it was removed for all four). A voice talking over the caller came
down by 5-20 dB, noise by 7-25 dB. A caller in a somewhat echoing room lost up to 6 dB; far from the
microphone in a very echoing one (two pairs tried), 11-28 dB. A line that cuts more of the low and high
end makes it worse. The model was trained on English.
"""

from __future__ import annotations

import logging
import queue
import threading
from collections import deque
from collections.abc import Callable
from typing import Any

import numpy as np

from .sip import RATE

log = logging.getLogger("phone")

TAPS = 63               # of the low-pass between the call's 8 kHz and the model's 16 kHz
SAMPLE_S = 3.0          # the voice sample VoxLock takes
VOICED_DB = 30          # 20 ms frames within this of the utterance's loudest are speech
FRAME = RATE // 50
CHUNK = RATE // 25      # 40 ms: the model runs on at least this much (smaller runs cost much more CPU)
HISTORY_S = 30          # of the call, run through the model before its output is used
READY_LAG_S = 0.3       # closer than this: the model has caught up with the call
MAX_LAG_S = 2.0         # further behind than this: listen to the plain audio


class Resampler:
    """The call's 8 kHz to the model's 16 (`up`) or back, a piece at a time. Every sample keeps its place and
    comes out about 2 ms late. (soxr's stream, which voxlock brings, holds back up to 60 ms each way.)"""

    def __init__(self, up: bool):
        self.up = up
        n = np.arange(TAPS) - TAPS // 2
        h = np.sinc(n / 2) * np.kaiser(TAPS, 8.0)  # cut off at 4 kHz of 16 kHz
        self.h = (h / h.sum() * (2 if up else 1)).astype(np.float32)
        self.tail = np.zeros(TAPS - 1, np.float32)
        self.skip = TAPS // 2   # the filter's delay, in 16 kHz samples
        self.odd = 0            # (down) where the next sample to keep is

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if not len(x):
            return np.zeros(0, np.float32)
        if self.up:
            wide = np.zeros(2 * len(x), np.float32)
            wide[::2] = x
        else:
            wide = np.asarray(x, np.float32)
        buf = np.concatenate([self.tail, wide])
        self.tail = buf[-(TAPS - 1):]
        y = np.convolve(buf, self.h, "valid")
        skip = min(self.skip, len(y))
        self.skip -= skip
        y = y[skip:]
        if not self.up:
            y, self.odd = y[self.odd::2], (self.odd - len(y)) % 2
        return y.astype(np.float32)


def to_model_rate(audio: np.ndarray) -> np.ndarray:
    """A whole piece at the model's rate (the voice sample)."""
    flush = np.zeros(TAPS // 4 + 1, np.float32)
    return Resampler(up=True)(np.concatenate([audio, flush]))[: 2 * len(audio)]


class CallIsolator:
    """One call's audio: `learn()` is given the caller's utterances, `feed()` the audio as it comes in.

    `model()` returns the loaded VoxLock (blocking). `wanted` says whether to hand out the isolated audio
    now (the agent talking may have it off). The voice is learnt either way; the model starts the first
    time it is wanted and then runs for the rest of the call.
    """

    def __init__(self, model: Callable[[], Any], note: Callable[[str], None] = lambda s: None):
        self.model, self.note = model, note
        self.wanted = False
        self.ready = False      # the model has caught up with the call
        self.failed = False
        self._voice: list[np.ndarray] = []      # the caller's speech, for the voice sample
        self._voice_len = 0
        self._history: deque[np.ndarray] = deque()
        self._history_len = 0
        self._raw = np.zeros(0, np.float32)     # input not yet handed out
        self._total = 0                         # input samples so far
        self._out = np.zeros(0, np.float32)     # the model's audio from position _out_at on
        self._out_at = 0
        self._lock = threading.Lock()           # for _out and _out_at
        self._inbox: queue.SimpleQueue = queue.SimpleQueue()
        self._thread: threading.Thread | None = None
        self._closed = False
        self._behind = False

    @property
    def learnt(self) -> bool:
        return self._voice_len >= int(SAMPLE_S * RATE) + FRAME  # a frame over: resampling cannot leave it short

    def learn(self, utterance: np.ndarray) -> None:
        """An utterance that is the caller's own words (at the call's rate)."""
        if self.learnt or len(utterance) < FRAME:
            return
        frames = utterance[: len(utterance) // FRAME * FRAME].reshape(-1, FRAME)
        energy = np.mean(frames * frames, axis=1)
        speech = frames[energy > energy.max() * 10 ** (-VOICED_DB / 10)].reshape(-1)
        self._voice.append(speech)
        self._voice_len += len(speech)

    def feed(self, samples: np.ndarray) -> np.ndarray:
        """Audio from the line in; the audio to listen to out: the plain audio as it comes, or what the model
        has finished of it (a little behind)."""
        samples = np.asarray(samples, np.float32)
        self._total += len(samples)
        self._raw = np.concatenate([self._raw, samples])
        if self._thread:
            if not self.failed:
                self._inbox.put(samples)
        else:
            self._history.append(samples)
            self._history_len += len(samples)
            while self._history_len - len(self._history[0]) >= HISTORY_S * RATE:
                self._history_len -= len(self._history.popleft())
            if self.wanted and self.learnt:
                self._start()
        return self._hand_out()

    def close(self) -> None:
        self._closed = True
        self._inbox.put(None)

    def _start(self) -> None:
        history = np.concatenate(self._history)
        self._history.clear()
        self._out_at = self._total - len(history)
        self._thread = threading.Thread(target=self._work, args=(np.concatenate(self._voice), history),
                                        name="voxlock", daemon=True)
        self._thread.start()

    def _hand_out(self) -> np.ndarray:
        at = self._total - len(self._raw)  # the position of the next sample to hand out
        isolated = self.wanted and self.ready and not self.failed
        if isolated:
            with self._lock:
                behind = self._total - (self._out_at + len(self._out)) > MAX_LAG_S * RATE
            if behind and not self._behind:
                self.note("voice isolation cannot keep up: listening to the plain audio")
            self._behind, isolated = behind, not behind
        if not isolated:
            out, self._raw = self._raw, np.zeros(0, np.float32)
            with self._lock:
                self._drop(self._total)
            return out
        with self._lock:
            out = self._out[max(0, at - self._out_at):]
            self._drop(at + len(out))
        self._raw = self._raw[len(out):]
        return out

    def _drop(self, upto: int) -> None:
        """Forgets the model's audio before position `upto` (holding _lock)."""
        cut = min(max(upto - self._out_at, 0), len(self._out))
        self._out = self._out[cut:]
        self._out_at += cut

    # the model's thread
    def _work(self, voice_sample: np.ndarray, history: np.ndarray) -> None:
        try:
            vl = self.model()
            up, down = Resampler(up=True), Resampler(up=False)
            stream = vl.stream(to_model_rate(voice_sample))
            x: np.ndarray | None = history
            while x is not None:
                for i in range(0, len(x), RATE):  # a second at a time: a call that ends stops it soon
                    if self._closed:
                        return
                    y = down(stream.push(up(x[i:i + RATE])))
                    with self._lock:
                        self._out = np.concatenate([self._out, y])
                with self._lock:
                    lag = self._total - (self._out_at + len(self._out))
                if not self.ready and lag <= READY_LAG_S * RATE:
                    self.ready = True
                    self.note("voice isolation is on: only the caller's voice is listened to")
                x = self._next()
        except Exception as exc:  # noqa: BLE001 - the call goes on with the plain audio
            self.failed = True
            log.exception("phone: voice isolation failed")
            self.note(f"voice isolation failed, listening to the plain audio: {type(exc).__name__}: {exc}")

    def _next(self) -> np.ndarray | None:
        """At least CHUNK new samples (with all else that has come), or None when the call is over."""
        parts: list[np.ndarray] = []
        n = 0
        while n < CHUNK or not self._inbox.empty():
            item = self._inbox.get()
            if item is None:
                return None
            parts.append(item)
            n += len(item)
        return np.concatenate(parts)
