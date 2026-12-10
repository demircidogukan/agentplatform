"""The local voice engines a phone call uses (app/voice.py): offline, with fakes in place of the models."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from app import voice


class FakeWhisper:
    def __init__(self, text="Merhaba", no_speech=0.0):
        self.text, self.no_speech, self.calls = text, no_speech, []

    def transcribe(self, audio, **kw):
        self.calls.append((len(audio), kw))
        seg = SimpleNamespace(text=f" {self.text} ", no_speech_prob=self.no_speech, avg_logprob=-1.5 if self.no_speech else -0.2)
        return iter([seg]), SimpleNamespace(language=kw.get("language") or "tr")


class FakeEMA:
    def say(self, text, speed=1.0, seed=None, sample_rate=48000):
        audio = np.zeros(sample_rate // 2, dtype=np.float32)
        return SimpleNamespace(audio=audio, sample_rate=sample_rate, duration=0.5)


class FakeTurnSession:
    def __init__(self):
        self.shapes = []

    def run(self, outputs, feeds):
        x = feeds["input_features"]
        self.shapes.append(x.shape)
        return [np.array([[0.9 if np.abs(x).mean() > 0 else 0.1]], dtype=np.float32)]


@pytest.fixture
def engines(monkeypatch):
    from faster_whisper.feature_extractor import FeatureExtractor

    fakes = {"stt": FakeWhisper(), "tts": FakeEMA(),
             "turn": (FakeTurnSession(), FeatureExtractor(chunk_length=voice.TURN_SECONDS))}
    for name, fake in fakes.items():
        part = voice.PARTS[name]
        monkeypatch.setattr(part, "model", fake)
        monkeypatch.setattr(part, "state", "ready")
    return fakes


def speech(seconds=1.0, rate=48000) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def test_stt_resamples_to_16k_and_returns_text(engines):
    out = voice.transcribe(speech(1.0), 48000)
    assert out["text"] == "Merhaba" and out["language"] == "tr" and out["seconds"] == 1.0
    n, kw = engines["stt"].calls[-1]
    assert n == 16000 and kw["language"] == "tr"
    voice.transcribe(speech(0.5), 48000, None)  # the language is left to the model
    assert engines["stt"].calls[-1][1]["language"] is None


def test_stt_drops_silence_and_hallucinations(engines):
    engines["stt"].text = "Altyazı M.K."
    out = voice.transcribe(speech(0.5), 48000)
    assert out["text"] == "" and out["dropped"] == "Altyazı M.K."
    engines["stt"].text, engines["stt"].no_speech = "hmm", 0.9
    assert voice.transcribe(speech(0.5), 48000)["text"] == ""


class FakeSherpa:
    """sherpa-onnx's OnlineRecognizer, as turkish-stt-66m-v2 is run."""

    def __init__(self):
        self.fed = 0

    def create_stream(self):
        fake = self

        class Stream:
            def accept_waveform(self, rate, audio):
                assert rate == voice.STT_RATE
                fake.fed += len(audio)

            def input_finished(self):
                pass
        return Stream()

    def is_ready(self, stream):
        return False

    def get_result(self, stream):
        return " merhaba "


def test_stt_prompt_and_other_models(engines, monkeypatch):
    voice.transcribe(speech(0.5), 48000, prompt="Babanızın adı nedir?")
    assert engines["stt"].calls[-1][1]["initial_prompt"] == "Babanızın adı nedir?"
    sherpa = FakeSherpa()
    monkeypatch.setattr(voice.STT_MIHU, "model", sherpa)
    out = voice.transcribe(speech(1.0), 48000, model="stt-mihu")
    assert out["text"] == "merhaba" and out["model"] == voice.MIHU_MODEL
    assert sherpa.fed == 16000 + 8000  # the utterance and half a second of silence that closes it
    with pytest.raises(voice.VoiceError, match="Unknown"):
        voice.transcribe(speech(0.5), 48000, model="nope")


class FakeBalbal:
    """`balbal serve`'s OpenAI-style endpoint."""

    def __init__(self):
        self.sent = None

    def post(self, path, files, data):
        import io
        import wave

        self.sent = (path, data, wave.open(io.BytesIO(files["file"][1])))

        class R:
            def raise_for_status(self):
                pass

            def json(self):
                return {"text": " 1985 "}
        return R()


def test_balbal_gets_a_16k_wav_over_http(monkeypatch):
    fake = FakeBalbal()
    monkeypatch.setattr(voice.STT_BALBAL, "model", fake)
    out = voice.transcribe(speech(1.0, rate=8000), 8000, model="stt-balbal")  # a call's 8 kHz
    path, data, wav = fake.sent
    assert out["text"] == "1985" and out["model"] == voice.BALBAL_MODEL
    assert path == "/v1/audio/transcriptions" and data["model"] == "balbal-v2-manas"
    assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes()) == (16000, 1, 2, 16000)


def test_balbal_without_its_server_says_how_to_start_it(monkeypatch):
    monkeypatch.setattr(voice, "BALBAL_URL", "http://127.0.0.1:9")  # nothing listens there
    with pytest.raises(voice.VoiceError, match="balbal serve --model manas --port 9"):
        voice._load_balbal()


def test_tts(engines):
    audio, rate, _ = voice.speak("Merhaba")
    assert rate == voice.TTS_RATE and audio.dtype == np.float32 and len(audio) == voice.TTS_RATE // 2
    with pytest.raises(voice.VoiceError):
        voice.speak("  ")


def test_status(engines):
    parts = voice.status()["parts"]
    assert set(parts) == {"stt", "stt-large", "stt-small", "stt-mihu", "stt-bitig", "stt-balbal", "tts", "isolate", "turn"}
    assert parts["stt"]["state"] == "ready"


def test_isolator_is_voxlock_int8_on_one_thread(monkeypatch):
    monkeypatch.setitem(sys.modules, "voxlock", SimpleNamespace(VoxLock=lambda **kw: kw))
    monkeypatch.delenv("VOICE_ISOLATE_THREADS", raising=False)
    assert voice._load_isolator() == {"precision": "int8", "threads": 1}


def test_missing_package_is_reported(monkeypatch):
    part = voice.Part("x", "no_such_voice_package", "m", lambda: None)
    assert part.info()["state"] == "missing"
    with pytest.raises(voice.VoiceError, match="requirements-voice.txt"):
        part.get()


def test_resample_keeps_length_and_tone():
    rate = 48000
    t = np.arange(rate) / rate
    x = np.sin(2 * np.pi * 300 * t).astype(np.float32)
    y = voice.resample(x, rate, 16000)
    assert len(y) == 16000 and 0.6 < np.abs(y[1000:-1000]).max() <= 1.05
    assert len(voice.resample(x, rate, 22050)) == 22050
    assert len(voice.resample(x[:16000], 16000, 48000)) == 48000


def test_turn_reads_the_last_8_seconds_as_80x800(engines):
    out = voice.turn_complete(speech(1.0), 48000)
    assert out["complete"] is True and out["probability"] == 0.9
    voice.turn_complete(speech(12.0, 16000), 16000)
    assert engines["turn"][0].shapes == [(1, 80, 800), (1, 80, 800)]
