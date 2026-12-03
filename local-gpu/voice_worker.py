"""
Asynchronous voice recording, speech-to-text (whisper.cpp / faster-whisper / fal Wizper),
and portrait-generation worker thread so the live webcam loop NEVER freezes.
"""

from __future__ import annotations

import io
import os
import queue
import re
import threading
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import requests

from portrait_gen import PortraitGenerator

TRIGGER_RE = re.compile(
    r"(?:turn me into|transform me into|change me into|make me into|make me|"
    r"switch to|switch me to|become|be)\s+(?:a\s+|an\s+|the\s+)?(.+)",
    re.IGNORECASE,
)

RESET_WORDS = {
    "reset",
    "normal",
    "original",
    "off",
    "none",
    "clear",
    "remove filter",
    "turn off",
}


@dataclass
class VoiceJob:
    kind: str  # "voice" or "text"
    text: str = ""
    duration_sec: float = 3.5
    force_regenerate: bool = False


def parse_command(raw_text: str) -> tuple[Optional[str], bool]:
    """Returns `(character_query, is_reset)` from spoken or typed input."""
    cleaned = raw_text.strip().rstrip(".!?")
    cleaned = re.sub(r"^(?:uh+|um+|like|so|please|hey\s+filter)[,\s]+", "", cleaned, flags=re.IGNORECASE).strip()
    if not cleaned:
        return None, False

    if cleaned.lower() in RESET_WORDS:
        return None, True

    match = TRIGGER_RE.search(cleaned)
    query = (match.group(1) if match else cleaned).strip()
    query = re.sub(r"^(?:a|an|the)\s+", "", query, flags=re.IGNORECASE)
    query = re.sub(r"\s+(?:please|now)$", "", query, flags=re.IGNORECASE).strip()
    if not query:
        return None, False

    if query.lower() in RESET_WORDS:
        return None, True

    return query, False


def pcm16_to_wav_bytes(samples: np.ndarray, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.astype(np.int16).tobytes())
    return buf.getvalue()


class SpeechTranscriber:
    """
    Auto-selects the fastest available transcriber for the current machine:
      1. pywhispercpp (Apple Silicon Metal / CPU whisper.cpp)
      2. faster-whisper (NVIDIA CUDA INT8)
      3. fal-ai/wizper (cloud Whisper v3 Turbo using existing FAL_KEY)
    """

    def __init__(self, backend: str = "auto", whisper_model: str = "base.en") -> None:
        self.backend = backend
        self.whisper_model = whisper_model
        self._local_model = None
        self.active_backend = self._detect_backend()

    def _detect_backend(self) -> str:
        if self.backend != "auto":
            return self.backend

        try:
            import pywhispercpp.model  # noqa: F401

            return "whispercpp"
        except Exception:
            pass

        try:
            import faster_whisper  # noqa: F401

            return "faster-whisper"
        except Exception:
            pass

        return "fal-wizper"

    def transcribe_wav(self, wav_bytes: bytes, sample_rate: int = 16000) -> str:
        if self.active_backend == "whispercpp":
            return self._transcribe_whispercpp(wav_bytes)
        if self.active_backend == "faster-whisper":
            return self._transcribe_faster_whisper(wav_bytes)
        return self._transcribe_fal_wizper(wav_bytes)

    def _transcribe_whispercpp(self, wav_bytes: bytes) -> str:
        from pywhispercpp.model import Model

        if self._local_model is None:
            self._local_model = Model(self.whisper_model, print_realtime=False, print_progress=False)

        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        audio_f32 = pcm.astype(np.float32) / 32768.0
        segments = self._local_model.transcribe(audio_f32)
        return " ".join(seg.text.strip() for seg in segments).strip()

    def _transcribe_faster_whisper(self, wav_bytes: bytes) -> str:
        from faster_whisper import WhisperModel

        if self._local_model is None:
            device = "cuda" if os.getenv("CUDA_VISIBLE_DEVICES") != "" else "auto"
            compute_type = "int8"
            try:
                self._local_model = WhisperModel(
                    self.whisper_model, device=device, compute_type=compute_type
                )
            except Exception:
                self._local_model = WhisperModel(
                    self.whisper_model, device="cpu", compute_type="int8"
                )

        segments, _ = self._local_model.transcribe(io.BytesIO(wav_bytes), language="en")
        return " ".join(seg.text.strip() for seg in segments).strip()

    def _upload_to_fal_cdn(self, wav_bytes: bytes, fal_key: str) -> str:
        """Uploads a short WAV clip to fal.ai CDN storage and returns its file_url."""
        init_resp = requests.post(
            "https://rest.alpha.fal.ai/storage/upload/initiate",
            params={"storage_type": "fal-cdn-v3"},
            headers={
                "Authorization": f"Key {fal_key}",
                "Content-Type": "application/json",
            },
            json={
                "file_name": "voice_command.wav",
                "content_type": "audio/wav",
            },
            timeout=20,
        )
        if not init_resp.ok:
            raise RuntimeError(
                f"fal storage initiate HTTP {init_resp.status_code}: {init_resp.text[:200]}"
            )
        payload = init_resp.json()
        upload_url = payload.get("upload_url")
        file_url = payload.get("file_url")
        if not upload_url or not file_url:
            raise RuntimeError(f"Unexpected fal storage response: {payload}")

        put_resp = requests.put(
            upload_url,
            headers={"Content-Type": "audio/wav"},
            data=wav_bytes,
            timeout=25,
        )
        if not put_resp.ok:
            raise RuntimeError(f"fal storage PUT HTTP {put_resp.status_code}: {put_resp.text[:200]}")
        return str(file_url)

    def _transcribe_fal_wizper(self, wav_bytes: bytes) -> str:
        fal_key = os.getenv("FAL_KEY", "").strip()
        if not fal_key:
            raise RuntimeError(
                "No local Whisper installed and FAL_KEY is empty. "
                "Set FAL_KEY in local-gpu/.env or install pywhispercpp."
            )
        fal_key = re.sub(r"^(?:Key|Bearer)\s+", "", fal_key, flags=re.IGNORECASE)

        audio_url = self._upload_to_fal_cdn(wav_bytes, fal_key)

        last_err: Optional[Exception] = None
        for endpoint in ("https://fal.run/fal-ai/wizper", "https://fal.run/fal-ai/whisper"):
            resp = requests.post(
                endpoint,
                headers={
                    "Authorization": f"Key {fal_key}",
                    "Content-Type": "application/json",
                },
                json={"audio_url": audio_url, "task": "transcribe", "language": "en"},
                timeout=30,
            )
            if resp.ok:
                return str(resp.json().get("text", "")).strip()
            last_err = RuntimeError(f"fal Whisper HTTP {resp.status_code}: {resp.text[:200]}")

        assert last_err is not None
        raise last_err


class AsyncCharacterWorker:
    """Background thread handling mic capture -> Whisper -> FLUX portrait cache."""

    def __init__(
        self,
        generator: PortraitGenerator,
        transcriber: SpeechTranscriber,
        on_status: Callable[[str], None],
        on_portrait_ready: Callable[[str, Path, bool], None],
        on_reset: Callable[[], None],
    ) -> None:
        self.generator = generator
        self.transcriber = transcriber
        self.on_status = on_status
        self.on_portrait_ready = on_portrait_ready
        self.on_reset = on_reset

        self._jobs: queue.Queue[VoiceJob] = queue.Queue()
        self._stop_event = threading.Event()
        self._busy = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    @property
    def is_busy(self) -> bool:
        return self._busy

    def trigger_voice_capture(self, duration_sec: float = 3.5) -> None:
        if self._busy:
            self.on_status("Already listening/generating — please wait...")
            return
        self._jobs.put(VoiceJob(kind="voice", duration_sec=duration_sec))

    def submit_text_command(self, text: str, force_regenerate: bool = False) -> None:
        if not text.strip():
            return
        self._jobs.put(VoiceJob(kind="text", text=text, force_regenerate=force_regenerate))

    def stop(self) -> None:
        self._stop_event.set()

    def _record_audio_wav(self, duration_sec: float, sample_rate: int = 16000) -> bytes:
        import sounddevice as sd

        self.on_status(f"Listening ({duration_sec:.1f}s)... speak a character now!")
        frames = int(duration_sec * sample_rate)
        audio = sd.rec(frames, samplerate=sample_rate, channels=1, dtype="int16")
        sd.wait()
        return pcm16_to_wav_bytes(audio.reshape(-1), sample_rate=sample_rate)

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                job = self._jobs.get(timeout=0.25)
            except queue.Empty:
                continue

            self._busy = True
            try:
                if job.kind == "voice":
                    wav_bytes = self._record_audio_wav(job.duration_sec)
                    self.on_status(f"Transcribing via {self.transcriber.active_backend}...")
                    raw_text = self.transcriber.transcribe_wav(wav_bytes)
                    if not raw_text:
                        self.on_status("Heard silence — press V and speak closer to your mic.")
                        continue
                    self.on_status(f'Heard: "{raw_text}"')
                else:
                    raw_text = job.text

                query, is_reset = parse_command(raw_text)
                if is_reset:
                    self.on_reset()
                    self.on_status("Reset to original webcam feed.")
                    continue

                if not query:
                    self.on_status(f'Could not parse character from "{raw_text}"')
                    continue

                self.on_status(f'Preparing "{query}" portrait...')
                path, from_cache = self.generator.get_or_generate(
                    query, force_regenerate=job.force_regenerate
                )
                display_name = query.title()
                self.on_portrait_ready(display_name, path, from_cache)
            except Exception as exc:
                self.on_status(f"Error: {exc}")
            finally:
                self._busy = False
