#!/usr/bin/env python3
"""
VoiceFace Studio — Local Neural Backend Server (http://127.0.0.1:8765)

Streams real-time photorealistic neural face replacement directly into the
VoiceFace Studio webpage (no separate OpenCV desktop window!).
Works with both http://localhost:5173 and https://<user>.github.io/voice-face-filter/.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional
from urllib.parse import unquote

import cv2
import numpy as np
from dotenv import load_dotenv

from faceswap_engine import FaceSwapEngine
from portrait_gen import PortraitGenerator, slugify_character
from voice_worker import SpeechTranscriber, parse_command

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_FLP_DIR = BASE_DIR / "vendor" / "FasterLivePortrait"
DEFAULT_CHECKPOINTS_DIR = BASE_DIR / "checkpoints"
DEFAULT_CACHE_DIR = BASE_DIR / "character_cache"


def convert_audio_to_wav16k(raw_bytes: bytes, content_type: str = "") -> bytes:
    """Uses ffmpeg to normalize any browser audio clip (webm/mp4/ogg/wav) to 16kHz mono WAV."""
    if raw_bytes[:4] == b"RIFF" and "wav" in content_type.lower():
        return raw_bytes

    suffix = ".webm"
    if "mp4" in content_type or "m4a" in content_type:
        suffix = ".m4a"
    elif "ogg" in content_type:
        suffix = ".ogg"
    elif "wav" in content_type:
        suffix = ".wav"

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as src_f:
        src_f.write(raw_bytes)
        src_f.flush()
        proc = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                src_f.name,
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "wav",
                "pipe:1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            raise RuntimeError(
                f"ffmpeg audio decode failed: {proc.stderr.decode('utf-8', 'ignore')[-200:]}"
            )
        return proc.stdout


class NeuralStreamService:
    """Owns webcam capture, neural rendering loop, latest JPEG frame, and character swaps."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.engine_name = args.engine
        self.generator = PortraitGenerator(
            cache_dir=args.cache_dir, provider=args.provider, style=args.style
        )
        self.transcriber = SpeechTranscriber(backend=args.whisper)

        if self.engine_name == "liveportrait":
            from engine import NeuralPortraitEngine

            self.engine: Any = NeuralPortraitEngine(
                flp_dir=args.flp_dir, is_animal=args.animal
            )
        else:
            self.engine = FaceSwapEngine(checkpoints_dir=args.checkpoints_dir)

        self._state_lock = threading.Lock()
        self._frame_cond = threading.Condition()
        self._latest_jpeg: Optional[bytes] = None
        self._frame_seq = 0

        self.active_character = "Original Camera"
        self.passthrough = True
        self.mirrored = not args.no_mirror
        self.fps = 0.0
        self.last_warning = ""
        self._stop_event = threading.Event()

        # Load initial character if requested or from existing cache
        if args.character:
            try:
                self.set_character_by_query(args.character)
            except Exception as exc:
                print(f"[Server] Initial character failed: {exc}")
        else:
            cached = self.generator.list_cached()
            if cached:
                self.apply_portrait_path(
                    cached[0].stem.replace("_", " ").title(), cached[0]
                )

        self._thread = threading.Thread(target=self._camera_loop, daemon=True)
        self._thread.start()

    def apply_portrait_path(self, display_name: str, img_path: Path) -> None:
        self.engine.request_swap(img_path)
        with self._state_lock:
            self.active_character = display_name
            self.passthrough = False
            self.last_warning = ""

    def reset_to_raw(self) -> None:
        if hasattr(self.engine, "clear_source"):
            self.engine.clear_source()
        with self._state_lock:
            self.active_character = "Original Camera"
            self.passthrough = True
            self.last_warning = ""

    def set_mirrored(self, mirrored: bool) -> None:
        with self._state_lock:
            self.mirrored = mirrored

    def set_character_by_query(
        self,
        query: str,
        force_regenerate: bool = False,
        fal_key_override: Optional[str] = None,
    ) -> dict[str, Any]:
        if fal_key_override:
            os.environ["FAL_KEY"] = fal_key_override.strip()

        parsed_query, is_reset = parse_command(query)
        if is_reset or not parsed_query:
            self.reset_to_raw()
            return {"character": "Original Camera", "fromCache": True, "reset": True}

        path, from_cache = self.generator.get_or_generate(
            parsed_query, force_regenerate=force_regenerate
        )
        display_name = parsed_query.title()
        self.apply_portrait_path(display_name, path)
        return {
            "character": display_name,
            "fileName": path.name,
            "fromCache": from_cache,
            "reset": False,
        }

    def apply_uploaded_data_url(self, name: str, data_url: str) -> dict[str, Any]:
        if "," not in data_url:
            raise ValueError("Invalid image data URL")
        _, b64 = data_url.split(",", 1)
        raw = base64.b64decode(b64)
        slug = slugify_character(name or "custom_portrait")
        out_path = self.generator.cache_dir / f"{slug}.jpg"
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Could not decode uploaded image")
        cv2.imwrite(str(out_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        display_name = (name or "Custom Portrait").strip().title()
        self.apply_portrait_path(display_name, out_path)
        return {"character": display_name, "fileName": out_path.name}

    def handle_voice_audio(
        self,
        raw_audio: bytes,
        content_type: str,
        fal_key_override: Optional[str] = None,
    ) -> dict[str, Any]:
        if fal_key_override:
            os.environ["FAL_KEY"] = fal_key_override.strip()

        wav_bytes = convert_audio_to_wav16k(raw_audio, content_type)
        transcript = self.transcriber.transcribe_wav(wav_bytes).strip()
        if not transcript:
            return {"transcript": "", "character": self.active_character, "applied": False}

        result = self.set_character_by_query(transcript, force_regenerate=False)
        result["transcript"] = transcript
        result["applied"] = True
        return result

    def get_health(self) -> dict[str, Any]:
        with self._state_lock:
            active = self.active_character
            fps = round(self.fps, 1)
            mirrored = self.mirrored
            warning = self.last_warning
            passthrough = self.passthrough

        cached = [
            {
                "key": p.stem,
                "name": p.stem.replace("_", " ").title(),
                "fileName": p.name,
                "imageUrl": f"http://127.0.0.1:{self.args.port}/cache/{p.name}",
            }
            for p in self.generator.list_cached()
        ]
        return {
            "ok": True,
            "engine": self.engine_name,
            "fps": fps,
            "activeCharacter": active,
            "passthrough": passthrough,
            "mirrored": mirrored,
            "warning": warning,
            "transcriber": self.transcriber.active_backend,
            "cached": cached,
        }

    def wait_for_frame(self, last_seq: int, timeout: float = 2.0) -> tuple[Optional[bytes], int]:
        with self._frame_cond:
            self._frame_cond.wait_for(
                lambda: self._frame_seq != last_seq or self._stop_event.is_set(),
                timeout=timeout,
            )
            return self._latest_jpeg, self._frame_seq

    def stop(self) -> None:
        self._stop_event.set()
        with self._frame_cond:
            self._frame_cond.notify_all()

    def _camera_loop(self) -> None:
        cap = cv2.VideoCapture(self.args.camera)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.args.height)
        cap.set(cv2.CAP_PROP_FPS, self.args.fps)

        if not cap.isOpened():
            with self._state_lock:
                self.last_warning = (
                    f"Could not open webcam {self.args.camera}. Allow Terminal camera access in macOS Settings."
                )
            print(f"[Server] ERROR: {self.last_warning}")
            return

        vcam = None
        if self.args.virtual_cam:
            import pyvirtualcam

            vcam_kwargs: dict[str, Any] = {
                "width": self.args.width,
                "height": self.args.height,
                "fps": self.args.fps,
                "fmt": pyvirtualcam.PixelFormat.BGR,
            }
            if self.args.vcam_backend:
                vcam_kwargs["backend"] = self.args.vcam_backend
            vcam = pyvirtualcam.Camera(**vcam_kwargs)
            print(f"[Server] Virtual camera active: {vcam.device}")

        last_t = time.perf_counter()
        fps_smooth = 0.0

        try:
            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    time.sleep(0.01)
                    continue

                with self._state_lock:
                    is_passthrough = self.passthrough
                    is_mirrored = self.mirrored

                if is_passthrough or not self.engine.has_active_source():
                    rendered = frame
                    warn = None
                else:
                    rendered, warn = self.engine.process_frame(frame)

                if vcam is not None:
                    vf = rendered
                    if (vf.shape[1], vf.shape[0]) != (self.args.width, self.args.height):
                        vf = cv2.resize(vf, (self.args.width, self.args.height))
                    vcam.send(vf)

                display = cv2.flip(rendered, 1) if is_mirrored else rendered
                ok_enc, buf = cv2.imencode(
                    ".jpg", display, [int(cv2.IMWRITE_JPEG_QUALITY), 85]
                )

                now = time.perf_counter()
                dt = max(now - last_t, 1e-4)
                last_t = now
                fps_smooth = fps_smooth * 0.85 + (1.0 / dt) * 0.15 if fps_smooth > 0 else (1.0 / dt)

                with self._state_lock:
                    self.fps = fps_smooth
                    if warn:
                        self.last_warning = warn

                if ok_enc:
                    with self._frame_cond:
                        self._latest_jpeg = buf.tobytes()
                        self._frame_seq += 1
                        self._frame_cond.notify_all()
        finally:
            cap.release()
            if vcam is not None:
                vcam.close()


def make_handler(service: NeuralStreamService) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            # Keep terminal output focused on character/voice events
            return

        def _send_cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Fal-Key")

        def _send_json(self, data: dict[str, Any], status: int = 200) -> None:
            body = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self._send_cors()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self._send_cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]

            if path == "/health":
                self._send_json(service.get_health())
                return

            if path.startswith("/cache/"):
                fname = Path(unquote(path[len("/cache/") :])).name
                target = service.generator.cache_dir / fname
                if not target.exists() or not target.is_file():
                    self._send_json({"error": "Not found"}, status=404)
                    return
                data = target.read_bytes()
                self.send_response(200)
                self._send_cors()
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            if path == "/stream":
                self.send_response(200)
                self._send_cors()
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.send_header(
                    "Content-Type", "multipart/x-mixed-replace; boundary=frame"
                )
                self.end_headers()

                seq = -1
                try:
                    while True:
                        jpeg, seq = service.wait_for_frame(seq, timeout=2.0)
                        if jpeg is None:
                            continue
                        header = (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                        )
                        self.wfile.write(header + jpeg + b"\r\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return
                return

            self._send_json({"error": "Not found"}, status=404)

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            content_len = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_len) if content_len > 0 else b""
            fal_key_hdr = self.headers.get("X-Fal-Key", "").strip() or None

            try:
                if path == "/character":
                    payload = json.loads(raw_body.decode("utf-8") or "{}")
                    if payload.get("reset"):
                        service.reset_to_raw()
                        self._send_json({"ok": True, "character": "Original Camera", "reset": True})
                        return
                    query = str(payload.get("query", "")).strip()
                    force = bool(payload.get("forceRegenerate", False))
                    fal_key = str(payload.get("falKey", "")).strip() or fal_key_hdr
                    res = service.set_character_by_query(
                        query, force_regenerate=force, fal_key_override=fal_key
                    )
                    self._send_json({"ok": True, **res})
                    return

                if path == "/upload":
                    payload = json.loads(raw_body.decode("utf-8") or "{}")
                    res = service.apply_uploaded_data_url(
                        str(payload.get("name", "Custom Portrait")),
                        str(payload.get("imageDataUrl", "")),
                    )
                    self._send_json({"ok": True, **res})
                    return

                if path == "/voice":
                    ctype = self.headers.get("Content-Type", "audio/webm")
                    res = service.handle_voice_audio(raw_body, ctype, fal_key_override=fal_key_hdr)
                    self._send_json({"ok": True, **res})
                    return

                if path == "/mirror":
                    payload = json.loads(raw_body.decode("utf-8") or "{}")
                    service.set_mirrored(bool(payload.get("mirrored", True)))
                    self._send_json({"ok": True, "mirrored": service.mirrored})
                    return

                self._send_json({"error": "Not found"}, status=404)
            except Exception as exc:
                print(f"[Server] POST {path} failed: {exc}")
                self._send_json({"ok": False, "error": str(exc)}, status=400)

    return Handler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="VoiceFace Studio Local Neural Web Backend (streams directly into webpage)"
    )
    parser.add_argument("--port", type=int, default=8765, help="Local server port (default: 8765)")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index")
    parser.add_argument(
        "--engine",
        choices=["faceswap", "liveportrait"],
        default="faceswap",
        help="Neural backend: faceswap (fast ~15-25 FPS on Mac) or liveportrait (full-head, best on NVIDIA)",
    )
    parser.add_argument("--character", type=str, default=None, help="Optional starting character")
    parser.add_argument("--flp-dir", type=Path, default=DEFAULT_FLP_DIR)
    parser.add_argument("--checkpoints-dir", type=Path, default=DEFAULT_CHECKPOINTS_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--provider", choices=["fal", "replicate"], default="fal")
    parser.add_argument("--style", choices=["photorealistic", "stylized"], default="photorealistic")
    parser.add_argument(
        "--whisper",
        choices=["auto", "whispercpp", "faster-whisper", "fal-wizper"],
        default="auto",
    )
    parser.add_argument("--animal", action="store_true")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--virtual-cam", action="store_true")
    parser.add_argument("--vcam-backend", type=str, default=None)
    parser.add_argument("--no-mirror", action="store_true")
    return parser.parse_args()


def main() -> None:
    load_dotenv(BASE_DIR / ".env")
    args = parse_args()

    print(f"[Server] Starting VoiceFace Local Neural Server ({args.engine}) on http://127.0.0.1:{args.port} ...")
    service = NeuralStreamService(args)
    httpd = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(service))
    print(f"[Server] Ready! Open your VoiceFace Studio webpage — it will auto-connect to Local Neural mode.")

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[Server] Shutting down...")
    finally:
        service.stop()
        httpd.server_close()


if __name__ == "__main__":
    main()
