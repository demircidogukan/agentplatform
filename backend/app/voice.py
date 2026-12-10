"""Local voice for phone calls: speech to text, text to speech and voice isolation, all on this machine.

Optional engines, loaded on first use (or when the phone starts) and kept in memory:

| part      | model (Hugging Face)               | package                   |
|-----------|------------------------------------|---------------------------|
| `stt`     | Whisper large-v3-turbo (CTranslate2) | faster-whisper          |
| `stt-large`, `stt-small`, `stt-mihu`, `stt-bitig` | others to compare (see below) | faster-whisper, sherpa-onnx |
| `stt-balbal` | erayyapagci/balbal-v2-manas, in its own process (`balbal serve`) | httpx |
| `tts`     | canberkkkkkk/ema-lightning (tr)    | ema-lightning             |
| `isolate` | arbazsiddiqui/voxlock (int8)       | voxlock                   |
| `turn`    | pipecat-ai/smart-turn-v3 (v3.2)    | onnxruntime (faster-whisper brings it) |

`turn` tells whether the speaker has finished their turn, from the sound (intonation, a trailing
word), so a call need not wait a fixed pause. `isolate` keeps only the caller's voice, as a stream
during the call (app/phone/isolate.py).

They are not in requirements.txt: `requirements-voice.txt` installs them. Without them the rest of
the studio works and `GET /api/phone` says what is missing. Phone calls (app/phone/) do the listening
(voice activity, barge-in); this module only turns audio into text and text into audio. What a call
uses is set per agent (the agent's Reply part).
"""

from __future__ import annotations

import os
import re
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np

# Turkish, 20 FLEURS clips on an RTX 3050: small 17% word errors, large-v3-turbo 7% (~0.6 s for 10 s
# of speech; on a CPU it takes seconds). VOICE_STT_MODEL picks another.
STT_MODEL = os.environ.get("VOICE_STT_MODEL", "deepdml/faster-whisper-large-v3-turbo-ct2")
# To compare (same clips): Turkish fine-tuned large-v3 7.0% but ~2 s; turkish-stt-66m-v2 11.8%, CPU, text
# ~70 ms after speech when streamed; small 17.4%.
# Phone audio (100 FLEURS-TR test clips through 8 kHz A-law, tr-norm-v1; clean in brackets): turbo 12.0% (5.8),
# balbal-v2-manas 7.8% (5.9) ~0.25 s on CPU, bitig 6.8% (4.2) but ~4 s, mihu 15.1% (6.1).
LARGE_MODEL = "altintasutku/whisper-large-v3-turkish-ct2-int8"
SMALL_MODEL = "Systran/faster-whisper-small"
MIHU_MODEL = "mihuai/turkish-stt-66m-v2"
# Whisper large-v3 fine-tuned on commercially licensed Turkish (Apache-2.0); its CTranslate2 files are in ct2/.
BITIG_MODEL = "turkish-sa-asr/bitig-large-v1.0"
BALBAL_MODEL = "erayyapagci/balbal-v2-manas"
BALBAL_URL = os.environ.get("VOICE_BALBAL_URL", "http://127.0.0.1:8090")  # where `balbal serve` runs
DEVICE = os.environ.get("VOICE_DEVICE", "auto")  # auto: Whisper on the NVIDIA GPU when there is one
STT_RATE = 16_000      # what Whisper reads
TTS_RATE = 24_000      # asked of EMA (it makes 48 kHz); a call brings it down to 8 kHz
TURN_MODEL = ("pipecat-ai/smart-turn-v3", "smart-turn-v3.2-cpu.onnx")
TURN_SECONDS = 8       # Smart Turn reads the last 8 s of the turn

# Phrases Whisper invents for silence or noise (subtitle credits from its training data).
HALLUCINATIONS = re.compile(
    r"^(altyaz[ıi].*|.*izledi[gğ]iniz i[cç]in te[sş]ekk[uü]r.*|.*abone ol.*|thanks? (you )?for watching.*|"
    r"subtitles? by.*|\[?m[uü]zik\]?|\.+)$",
    re.IGNORECASE,
)


class Part:
    """One engine: loads once in the background, then serves calls one at a time."""

    def __init__(self, name: str, package: str, model: str, loader: Callable[[], Any]):
        self.name, self.package, self.model_name = name, package, model
        self._loader = loader
        self.model: Any = None
        self.state = "off"          # off | loading | ready | error
        self.error = ""
        self.load_ms: int | None = None
        self.device = ""            # where it runs, once loaded
        self._lock = threading.Lock()
        self._loaded = threading.Event()

    def installed(self) -> bool:
        if self.model is not None:
            return True
        import importlib.util

        return importlib.util.find_spec(self.package.split(".")[0]) is not None

    def info(self) -> dict[str, Any]:
        return {"state": self.state if self.installed() else "missing", "model": self.model_name,
                "error": self.error, "load_ms": self.load_ms, "device": self.device}

    def start(self) -> None:
        """Loads in a background thread; a second call while loading or loaded does nothing."""
        with self._lock:
            if self.state in ("loading", "ready") or not self.installed():
                return
            self.state, self.error = "loading", ""
            self._loaded.clear()
        threading.Thread(target=self._load, name=f"voice-{self.name}", daemon=True).start()

    def _load(self) -> None:
        t = time.perf_counter()
        try:
            self.model = self._loader()
            self.state, self.load_ms = "ready", round((time.perf_counter() - t) * 1000)
        except Exception as exc:  # noqa: BLE001 - shown to the user as the part's error
            self.state, self.error = "error", f"{type(exc).__name__}: {exc}"[:500]
        finally:
            self._loaded.set()

    def get(self, timeout: float = 600) -> Any:
        """The loaded model, loading it first if needed (blocking: call from a worker thread)."""
        if self.model is not None:
            return self.model
        if not self.installed():
            raise VoiceError(f"{self.name}: install {self.package.split('.')[0]} (pip install -r requirements-voice.txt)")
        self.start()
        if not self._loaded.wait(timeout):
            raise VoiceError(f"{self.name}: still loading")
        if self.model is None:
            raise VoiceError(f"{self.name}: {self.error}")
        return self.model


class VoiceError(RuntimeError):
    pass


def _cuda_dlls() -> None:
    """Windows: the CUDA libraries come as pip wheels (nvidia-cublas-cu12, nvidia-cudnn-cu12); let CTranslate2 find them."""
    if os.name != "nt":
        return
    import glob
    import sys

    for d in glob.glob(os.path.join(sys.prefix, "Lib", "site-packages", "nvidia", "*", "bin")):
        os.add_dll_directory(d)
        os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")


def stt_device() -> str:
    if DEVICE != "auto":
        return DEVICE
    try:
        import ctranslate2

        return "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
    except Exception:  # noqa: BLE001 - no CUDA → CPU
        return "cpu"


def torch_device() -> str:
    if DEVICE != "auto":
        return DEVICE
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001
        return "cpu"


def _whisper(name: str, repo: str, folder: str = "") -> Callable[[], Any]:
    """`folder`: the CTranslate2 files sit in this folder of the repo, not at its root."""
    def load() -> Any:
        from faster_whisper import WhisperModel

        part = PARTS[name]
        if folder:
            from huggingface_hub import snapshot_download

            repo_path = os.path.join(snapshot_download(repo, allow_patterns=[f"{folder}/*"]), folder)
        else:
            repo_path = repo
        if stt_device() == "cuda":
            _cuda_dlls()
            part.device = "cuda"
            return WhisperModel(repo_path, device="cuda", compute_type=os.environ.get("VOICE_STT_COMPUTE", "int8_float16"))
        part.device = "cpu"
        threads = max(1, (os.cpu_count() or 4) - 2)
        return WhisperModel(repo_path, device="cpu", compute_type=os.environ.get("VOICE_STT_COMPUTE", "int8"), cpu_threads=threads)
    return load


def _load_mihu() -> Any:
    """turkish-stt-66m-v2: a small streaming Zipformer for Turkish (sherpa-onnx, CPU). Its license is not
    open source: free below USD 500k yearly revenue, with "Powered by mihu" shown (see the model card)."""
    import sherpa_onnx
    from huggingface_hub import hf_hub_download

    get = lambda f: hf_hub_download(MIHU_MODEL, f)  # noqa: E731
    PARTS["stt-mihu"].device = "cpu"
    return sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=get("tokens.txt"), encoder=get("encoder.int8.onnx"), decoder=get("decoder.int8.onnx"),
        joiner=get("joiner.int8.onnx"), num_threads=4, sample_rate=STT_RATE, feature_dim=80,
        decoding_method="modified_beam_search", max_active_paths=4)


def _load_balbal() -> Any:
    """balbal-v2-manas runs in its own process: its package needs Python 3.11-3.12 and ships a native decoder.
    `balbal serve` (an OpenAI-style transcription server, pip install "balbal[server]") must be running at
    BALBAL_URL. Weights: balbal Community License 1.1 (free for small companies, "Powered by balbal")."""
    import httpx

    client = httpx.Client(base_url=BALBAL_URL, timeout=30)
    try:
        client.get("/health").raise_for_status()
    except httpx.HTTPError as exc:
        client.close()
        raise VoiceError(f"no balbal server at {BALBAL_URL} ({type(exc).__name__}); start one with: "
                         f"balbal serve --model manas --port {BALBAL_URL.rsplit(':', 1)[-1]}") from exc
    PARTS["stt-balbal"].device = "cpu"
    return client


def _wav16(audio: np.ndarray) -> bytes:
    """16-bit mono WAV at STT_RATE, in memory."""
    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(STT_RATE)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    return buf.getvalue()


def _load_tts() -> Any:
    from ema_lightning import EMA

    TTS.device = torch_device()
    tts = EMA(device=TTS.device)
    tts.say("Merhaba.", seed=0, sample_rate=TTS_RATE)  # the first call sets itself up (~10 s); do it now, not mid-reply
    return tts


def _load_isolator() -> Any:
    from voxlock import VoxLock

    ISOLATE.device = "cpu"
    # int8 on one CPU thread; by its author's numbers about 0.8 of that thread during a call
    return VoxLock(precision="int8", threads=int(os.environ.get("VOICE_ISOLATE_THREADS", "1")))


def _load_turn() -> Any:
    import onnxruntime as ort
    from faster_whisper.feature_extractor import FeatureExtractor
    from huggingface_hub import hf_hub_download

    so = ort.SessionOptions()
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(hf_hub_download(*TURN_MODEL), sess_options=so, providers=["CPUExecutionProvider"])
    TURN.device = "cpu"
    return session, FeatureExtractor(chunk_length=TURN_SECONDS)


# Speech to text: "stt" is the default; the others can be picked per agent to compare.
STT = Part("stt", "faster_whisper", STT_MODEL, _whisper("stt", STT_MODEL))
STT_LARGE = Part("stt-large", "faster_whisper", LARGE_MODEL, _whisper("stt-large", LARGE_MODEL))
STT_SMALL = Part("stt-small", "faster_whisper", SMALL_MODEL, _whisper("stt-small", SMALL_MODEL))
STT_MIHU = Part("stt-mihu", "sherpa_onnx", MIHU_MODEL, _load_mihu)
STT_BITIG = Part("stt-bitig", "faster_whisper", BITIG_MODEL, _whisper("stt-bitig", BITIG_MODEL, folder="ct2"))
STT_BALBAL = Part("stt-balbal", "httpx", BALBAL_MODEL, _load_balbal)
STT_PARTS = {p.name: p for p in (STT, STT_LARGE, STT_SMALL, STT_MIHU, STT_BITIG, STT_BALBAL)}
TTS = Part("tts", "ema_lightning", "canberkkkkkk/ema-lightning", _load_tts)
ISOLATE = Part("isolate", "voxlock", "arbazsiddiqui/voxlock", _load_isolator)
TURN = Part("turn", "onnxruntime", "/".join(TURN_MODEL), _load_turn)
PARTS = {**STT_PARTS, **{p.name: p for p in (TTS, ISOLATE, TURN)}}

_stt_lock = threading.Lock()
_tts_lock = threading.Lock()
_turn_lock = threading.Lock()


def status() -> dict[str, Any]:
    return {"device": DEVICE, "parts": {name: p.info() for name, p in PARTS.items()}}


# ── audio helpers ─────────────────────────────────────────────────────────────

def resample(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    """Band-limited resampling for speech: a windowed-sinc low-pass, then interpolation."""
    if src == dst or not len(x):
        return x.astype(np.float32)
    if dst < src:
        cutoff = 0.45 * dst / src  # of the source rate
        taps = 63
        n = np.arange(taps) - (taps - 1) / 2
        h = 2 * cutoff * np.sinc(2 * cutoff * n) * np.hamming(taps)
        x = np.convolve(x, h / h.sum(), mode="same")
    if src % dst == 0:
        return x[:: src // dst].astype(np.float32)
    out_len = int(round(len(x) * dst / src))
    t = np.arange(out_len) * (src / dst)
    return np.interp(t, np.arange(len(x)), x).astype(np.float32)


# ── the calls (blocking: a phone call runs them in worker threads) ───────────

def transcribe(audio: np.ndarray, rate: int, language: str | None = "tr",
               prompt: str = "", model: str = "stt") -> dict[str, Any]:
    """Text of one utterance. `prompt` is what was said just before (the flow's last words): Whisper hears
    a short answer much better knowing the question. `model` is one of STT_PARTS."""
    if model not in STT_PARTS:
        raise VoiceError(f"Unknown speech-to-text model: {model}")
    ms: dict[str, int] = {}
    seconds = len(audio) / rate if rate else 0
    audio = resample(audio, rate, STT_RATE)
    part = STT_PARTS[model]
    engine = part.get()
    t = time.perf_counter()
    if part is STT_MIHU:
        with _stt_lock:
            stream = engine.create_stream()
            stream.accept_waveform(STT_RATE, np.concatenate([audio, np.zeros(STT_RATE // 2, np.float32)]))
            stream.input_finished()
            while engine.is_ready(stream):
                engine.decode_stream(stream)
            text = engine.get_result(stream).strip()
        ms["stt"] = round((time.perf_counter() - t) * 1000)
        return {"text": text, "language": "tr", "seconds": round(seconds, 2), "ms": ms, "model": part.model_name}
    if part is STT_BALBAL:  # its own process; numbers come back as digits (its ITN)
        try:
            r = engine.post("/v1/audio/transcriptions", files={"file": ("speech.wav", _wav16(audio), "audio/wav")},
                            data={"model": "balbal-v2-manas", "response_format": "json"})
            r.raise_for_status()
        except Exception as exc:  # noqa: BLE001 - the server went away or refused
            raise VoiceError(f"stt-balbal: {type(exc).__name__}: {exc}"[:300]) from exc
        ms["stt"] = round((time.perf_counter() - t) * 1000)
        return {"text": (r.json().get("text") or "").strip(), "language": "tr", "seconds": round(seconds, 2),
                "ms": ms, "model": part.model_name}
    with _stt_lock:
        segments, info = engine.transcribe(audio, language=language or None, beam_size=5, vad_filter=False,
                                          condition_on_previous_text=False, without_timestamps=True,
                                          initial_prompt=prompt.strip()[-300:] or None)
        segments = list(segments)
    ms["stt"] = round((time.perf_counter() - t) * 1000)
    kept = [s for s in segments if not (s.no_speech_prob > 0.6 and s.avg_logprob < -1.0)]
    text = " ".join(s.text.strip() for s in kept).strip()
    dropped = ""
    if HALLUCINATIONS.match(text):
        dropped, text = text, ""
    return {"text": text, "language": info.language, "seconds": round(seconds, 2), "ms": ms, "model": part.model_name,
            **({"dropped": dropped} if dropped else {})}


def speak(text: str, speed: float = 1.0) -> tuple[np.ndarray, int, int]:
    """`text` read aloud: (float32 samples, their rate, ms it took)."""
    text = text.strip()
    if not text:
        raise VoiceError("nothing to say")
    model = TTS.get()
    t = time.perf_counter()
    with _tts_lock:
        speech = model.say(text, speed=max(0.5, min(2.0, speed)), seed=0, sample_rate=TTS_RATE)
    audio = np.asarray(speech.audio, dtype=np.float32).reshape(-1)
    return audio, speech.sample_rate, round((time.perf_counter() - t) * 1000)


def turn_features(audio16: np.ndarray, extractor: Any) -> np.ndarray:
    """Smart Turn's input: the last 8 s (zeros in front when shorter), normalized, as 80 x 800 log-mel."""
    n = TURN_SECONDS * STT_RATE
    a = audio16[-n:] if len(audio16) > n else np.pad(audio16, (n - len(audio16), 0))
    a = (a - a.mean()) / np.sqrt(a.var() + 1e-7)
    return extractor(a.astype(np.float32), padding=0)[:, : n // 160].astype(np.float32)


def turn_complete(audio: np.ndarray, rate: int, threshold: float = 0.5) -> dict[str, Any]:
    """Whether the speaker has finished: Smart Turn's probability that this turn is complete."""
    session, extractor = TURN.get()
    t = time.perf_counter()
    features = turn_features(resample(audio, rate, STT_RATE), extractor)
    with _turn_lock:
        p = float(np.asarray(session.run(None, {"input_features": features[None]})[0]).reshape(-1)[0])
    return {"complete": p > threshold, "probability": round(p, 3), "ms": round((time.perf_counter() - t) * 1000)}
