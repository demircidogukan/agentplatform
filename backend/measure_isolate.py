"""Measures VoxLock on this machine, the way a phone call uses it (app/phone/isolate.py).

    .venv\\Scripts\\python measure_isolate.py [speech.wav] [--seconds 30] [--fake]

Feeds 20 ms frames in real time and prints: how long the model took to load, when it caught up with the
call, how far the isolated audio runs behind the line (the delay it adds), and the CPU it takes.
Give it a recording of someone talking (any rate); without one, speech-like noise is used (same speed).
--fake: a stand-in model, only to check this script.
"""
from __future__ import annotations

import sys
import time

import numpy as np

from app import voice
from app.phone import isolate, sip

RATE, FRAME = sip.RATE, sip.FRAME


def audio(path: str | None, seconds: int) -> np.ndarray:
    if path:
        import soundfile as sf

        x, sr = sf.read(path, dtype="float32", always_2d=True)
        x = voice.resample(x.mean(1), sr, RATE)
        x = np.tile(x, seconds * RATE // max(len(x), 1) + 1)
    else:
        rng = np.random.default_rng(0)
        x = rng.standard_normal(seconds * RATE).astype(np.float32)
        x *= (0.5 + 0.5 * np.sin(2 * np.pi * 3 * np.arange(len(x)) / RATE)).astype(np.float32) * 0.1
    return x[: seconds * RATE]


class Fake:
    def stream(self, sample):
        return self

    def push(self, chunk, frames_per_run=100):
        return np.asarray(chunk, np.float32)


def main() -> None:
    args = sys.argv[1:]
    fake = "--fake" in args
    seconds = int(args[args.index("--seconds") + 1]) if "--seconds" in args else 30
    path = next((a for a in args if a.endswith((".wav", ".flac", ".ogg"))), None)
    t = time.perf_counter()
    model = Fake() if fake else voice.ISOLATE.get()
    print(f"model loaded in {time.perf_counter() - t:.1f} s" + ("  (fake)" if fake else ""))
    x = audio(path, seconds)
    iso = isolate.CallIsolator(lambda: model, print)
    iso.learn(x[: 5 * RATE])
    iso.wanted = True
    fed = handed = 0
    lags: list[float] = []
    ready_at = None
    cpu0, wall0 = time.process_time(), time.perf_counter()
    for i in range(0, len(x) - FRAME + 1, FRAME):
        t_next = wall0 + (i + FRAME) / RATE  # real time: a frame every 20 ms
        handed += len(iso.feed(x[i:i + FRAME]))
        fed += FRAME
        if iso.ready and ready_at is None:
            ready_at = time.perf_counter() - wall0
        if ready_at is not None:
            lags.append((fed - handed) / RATE * 1000)
        time.sleep(max(0.0, t_next - time.perf_counter()))
    wall, cpu = time.perf_counter() - wall0, time.process_time() - cpu0
    iso.close()
    if iso.failed:
        print("FAILED: see the message above")
        return
    if ready_at is None:
        print("never caught up with the call: too slow for this machine")
        return
    lags = np.array(lags[50:] or lags)
    print(f"caught up with the call after {ready_at:.1f} s")
    print(f"delay the isolation adds: mean {lags.mean():.0f} ms, worst {lags.max():.0f} ms (plus ~4 ms resampling)")
    print(f"CPU: {100 * cpu / wall:.0f}% of one core over {wall:.0f} s")


if __name__ == "__main__":
    main()
