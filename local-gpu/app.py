#!/usr/bin/env python3
"""
VoiceFace Studio — Track 2: Local Neural GPU Portrait Animation Engine
Combines FasterLivePortrait (full-head photorealistic neural animation),
async Whisper voice control, FLUX.1 [schnell] portrait generation with local
caching, and optional pyvirtualcam output to Zoom / Discord / OBS.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from dotenv import load_dotenv

from engine import NeuralPortraitEngine
from portrait_gen import PortraitGenerator
from voice_worker import AsyncCharacterWorker, SpeechTranscriber

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_FLP_DIR = BASE_DIR / "vendor" / "FasterLivePortrait"
DEFAULT_CACHE_DIR = BASE_DIR / "character_cache"


def draw_hud(
    frame: np.ndarray,
    active_character: str,
    status_text: str,
    fps: float,
    vcam_active: bool,
    transcriber_name: str,
) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]

    # Top translucent bar
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, 42), (10, 14, 26), -1)
    cv2.rectangle(overlay, (0, h - 34), (w, h), (10, 14, 26), -1)
    cv2.addWeighted(overlay, 0.72, out, 0.28, 0, out)

    vcam_badge = " | VCAM ON" if vcam_active else ""
    header = f"{active_character}   |   {fps:4.1f} FPS   |   STT: {transcriber_name}{vcam_badge}"
    cv2.putText(
        out,
        header,
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (240, 248, 255),
        1,
        cv2.LINE_AA,
    )

    footer = status_text[:95] if status_text else "[V] Voice  [R] Reset Pose  [N] Next Cached  [H] Hide HUD  [0] Raw Cam  [Q] Quit"
    cv2.putText(
        out,
        footer,
        (12, h - 11),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (135, 225, 255),
        1,
        cv2.LINE_AA,
    )
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="VoiceFace Studio Local Neural Engine (FasterLivePortrait + Whisper + FLUX)"
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0)")
    parser.add_argument("--source", type=Path, default=None, help="Initial local portrait image path")
    parser.add_argument("--character", type=str, default=None, help="Initial character name to generate/load")
    parser.add_argument("--flp-dir", type=Path, default=DEFAULT_FLP_DIR, help="Path to FasterLivePortrait repo")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help="Local portrait cache directory")
    parser.add_argument("--provider", choices=["fal", "replicate"], default="fal", help="FLUX.1 [schnell] API provider")
    parser.add_argument("--style", choices=["photorealistic", "stylized"], default="photorealistic")
    parser.add_argument(
        "--whisper",
        choices=["auto", "whispercpp", "faster-whisper", "fal-wizper"],
        default="auto",
        help="Speech recognition backend",
    )
    parser.add_argument("--voice-seconds", type=float, default=3.5, help="Push-to-talk recording duration")
    parser.add_argument("--animal", action="store_true", help="Use Animal v1.1 LivePortrait ONNX models")
    parser.add_argument("--width", type=int, default=640, help="Webcam capture width (default: 640)")
    parser.add_argument("--height", type=int, default=480, help="Webcam capture height (default: 480)")
    parser.add_argument("--fps", type=int, default=30, help="Target FPS for virtual camera")
    parser.add_argument("--virtual-cam", action="store_true", help="Output frames via pyvirtualcam (Zoom/Discord/OBS)")
    parser.add_argument("--vcam-backend", type=str, default=None, help="Optional pyvirtualcam backend (obs, unitycapture, v4l2loopback)")
    parser.add_argument("--no-mirror", action="store_true", help="Disable mirrored preview window")
    return parser.parse_args()


def main() -> None:
    load_dotenv(BASE_DIR / ".env")
    args = parse_args()

    print("[VoiceFace Local] Initializing FasterLivePortrait neural engine...")
    engine = NeuralPortraitEngine(flp_dir=args.flp_dir, is_animal=args.animal)
    generator = PortraitGenerator(
        cache_dir=args.cache_dir, provider=args.provider, style=args.style
    )
    transcriber = SpeechTranscriber(backend=args.whisper)

    state_lock = threading.Lock()
    active_name = "Original Camera"
    passthrough_mode = True
    status_message = ""
    status_expires_at = 0.0
    cached_cycle_idx = 0

    def set_status(msg: str, duration: float = 5.0) -> None:
        nonlocal status_message, status_expires_at
        print(f"[VoiceFace] {msg}")
        with state_lock:
            status_message = msg
            status_expires_at = time.time() + duration

    def on_portrait_ready(display_name: str, img_path: Path, from_cache: bool) -> None:
        nonlocal active_name, passthrough_mode
        engine.request_swap(img_path)
        with state_lock:
            active_name = display_name
            passthrough_mode = False
        tag = "cached $0" if from_cache else "generated via FLUX.1 schnell"
        set_status(f"Switched to {display_name} ({tag})!")

    def on_reset() -> None:
        nonlocal active_name, passthrough_mode
        with state_lock:
            active_name = "Original Camera"
            passthrough_mode = True

    worker = AsyncCharacterWorker(
        generator=generator,
        transcriber=transcriber,
        on_status=lambda m: set_status(m, 5.5),
        on_portrait_ready=on_portrait_ready,
        on_reset=on_reset,
    )

    # Load initial portrait if provided
    if args.source is not None:
        on_portrait_ready(args.source.stem.replace("_", " ").title(), args.source, True)
    elif args.character:
        worker.submit_text_command(args.character)
    else:
        cached = generator.list_cached()
        if cached:
            on_portrait_ready(cached[0].stem.replace("_", " ").title(), cached[0], True)

    # Optional terminal text input thread so user can type character names anytime
    stop_cli = threading.Event()

    def cli_loop() -> None:
        if not sys.stdin.isatty():
            return
        print("\nType any character name here + Enter (or press 'V' in the video window for voice):")
        while not stop_cli.is_set():
            try:
                line = sys.stdin.readline()
                if not line:
                    break
                text = line.strip()
                if text:
                    worker.submit_text_command(text)
            except Exception:
                break

    threading.Thread(target=cli_loop, daemon=True).start()

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam index {args.camera}. Check macOS camera permissions.")

    vcam = None
    vcam_size: Optional[tuple[int, int]] = None
    if args.virtual_cam:
        import pyvirtualcam

        vcam_kwargs = {
            "width": args.width,
            "height": args.height,
            "fps": args.fps,
            "fmt": pyvirtualcam.PixelFormat.BGR,
        }
        if args.vcam_backend:
            vcam_kwargs["backend"] = args.vcam_backend
        vcam = pyvirtualcam.Camera(**vcam_kwargs)
        vcam_size = (args.width, args.height)
        print(f"[VoiceFace] Virtual camera active: {vcam.device} ({args.width}x{args.height} @ {args.fps}fps)")

    show_hud = True
    mirror_preview = not args.no_mirror
    fps_smooth = 0.0
    last_frame_time = time.perf_counter()

    window_title = "VoiceFace Studio — Neural Engine (Track 2)"
    cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.01)
                continue

            with state_lock:
                is_passthrough = passthrough_mode
                cur_name = active_name
                cur_status = status_message if time.time() < status_expires_at else ""

            if is_passthrough or not engine.has_active_source():
                rendered = frame
            else:
                rendered, warn = engine.process_frame(frame)
                if warn:
                    set_status(warn, 4.0)

            # Send clean un-HUD'd BGR frame to Virtual Camera (Zoom / Discord / Meet)
            if vcam is not None and vcam_size is not None:
                vcam_frame = rendered
                if (vcam_frame.shape[1], vcam_frame.shape[0]) != vcam_size:
                    vcam_frame = cv2.resize(vcam_frame, vcam_size)
                vcam.send(vcam_frame)
                vcam.sleep_until_next_frame()

            now = time.perf_counter()
            dt = max(now - last_frame_time, 1e-4)
            last_frame_time = now
            fps_smooth = fps_smooth * 0.85 + (1.0 / dt) * 0.15 if fps_smooth > 0 else (1.0 / dt)

            preview = cv2.flip(rendered, 1) if mirror_preview else rendered
            if show_hud:
                preview = draw_hud(
                    preview,
                    active_character=cur_name,
                    status_text=cur_status,
                    fps=fps_smooth,
                    vcam_active=vcam is not None,
                    transcriber_name=transcriber.active_backend,
                )

            cv2.imshow(window_title, preview)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("v"), ord("V"), 32):  # V or Space
                worker.trigger_voice_capture(duration_sec=args.voice_seconds)
            elif key in (ord("r"), ord("R")):
                engine.reset_neutral_pose()
                set_status("Neutral head pose recalibrated.")
            elif key in (ord("h"), ord("H")):
                show_hud = not show_hud
            elif key in (ord("m"), ord("M")):
                mirror_preview = not mirror_preview
            elif key == ord("0"):
                on_reset()
                set_status("Switched back to original camera.")
            elif key in (ord("n"), ord("N")):
                cached = generator.list_cached()
                if cached:
                    cached_cycle_idx = (cached_cycle_idx + 1) % len(cached)
                    chosen = cached[cached_cycle_idx]
                    on_portrait_ready(chosen.stem.replace("_", " ").title(), chosen, True)
                else:
                    set_status("No cached portraits yet — press V or type a character in terminal.")
    finally:
        stop_cli.set()
        worker.stop()
        cap.release()
        if vcam is not None:
            vcam.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
