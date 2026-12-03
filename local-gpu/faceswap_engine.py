"""
Real-time photorealistic neural face-swapping engine using InsightFace (buffalo_l)
and inswapper_128.onnx — runs natively at high FPS on Apple Silicon (CoreML) and
NVIDIA CUDA GPUs without the 3D-GridSample bottleneck.

License note: InsightFace's buffalo_l and inswapper_128.onnx weights are restricted
to non-commercial research and personal use only.
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

INSWAPPER_MIRRORS = [
    ("ModelsLab/inswapper", "inswapper_128.onnx", "model"),
    ("KhushiMadhav/face-swap-models", "inswapper_128.onnx", "model"),
    ("Gourieff/ReActor", "models/inswapper_128.onnx", "dataset"),
]


def ensure_inswapper_model(checkpoints_dir: Path) -> Path:
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    target = checkpoints_dir / "inswapper_128.onnx"
    if target.exists() and target.stat().st_size > 100_000_000:
        return target

    from huggingface_hub import hf_hub_download

    last_err: Optional[Exception] = None
    for repo_id, filename, repo_type in INSWAPPER_MIRRORS:
        try:
            print(f"[FaceSwap] Downloading inswapper_128.onnx from {repo_id}...")
            downloaded = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type=repo_type,
                local_dir=str(checkpoints_dir),
            )
            dl_path = Path(downloaded)
            if dl_path.resolve() != target.resolve():
                dl_path.replace(target)
            if target.exists() and target.stat().st_size > 100_000_000:
                print(f"[FaceSwap] Saved model -> {target}")
                return target
        except Exception as exc:
            last_err = exc
            print(f"[FaceSwap] Mirror {repo_id} failed: {exc}")

    raise RuntimeError(
        f"Could not download inswapper_128.onnx from Hugging Face mirrors: {last_err}"
    )


def _select_ort_providers() -> list[str]:
    import onnxruntime as ort

    available = ort.get_available_providers()
    preferred: list[str] = []
    if "CUDAExecutionProvider" in available:
        preferred.append("CUDAExecutionProvider")
    if sys.platform == "darwin" and "CoreMLExecutionProvider" in available:
        preferred.append("CoreMLExecutionProvider")
    if "DmlExecutionProvider" in available:
        preferred.append("DmlExecutionProvider")
    preferred.append("CPUExecutionProvider")
    return preferred


class FaceSwapEngine:
    """
    Fast real-time neural face swapper (InsightFace buffalo_l + inswapper_128.onnx)
    with thread-safe atomic character hot-swapping and optional color-matched blending.
    """

    def __init__(self, checkpoints_dir: Path) -> None:
        self.checkpoints_dir = checkpoints_dir.resolve()
        self._lock = threading.Lock()
        self._pending_image_path: Optional[Path] = None
        self._active_source_face = None
        self._active_image_path: Optional[Path] = None

        import insightface
        from insightface.app import FaceAnalysis

        providers = _select_ort_providers()
        print(f"[FaceSwap] ONNX providers: {providers}")

        model_path = ensure_inswapper_model(self.checkpoints_dir)

        # Source portrait analyzer needs detection + 512-d identity embedding (runs ONCE per character)
        self._source_app = FaceAnalysis(
            name="buffalo_l",
            root=str(self.checkpoints_dir / "insightface_root"),
            allowed_modules=["detection", "recognition"],
            providers=providers,
        )
        self._source_app.prepare(ctx_id=0, det_size=(320, 320), det_thresh=0.4)

        # Live webcam analyzer ONLY needs 5-point detection (skips recognition, genderage, 2d/3d landmarks -> ~2.5x faster FPS!)
        self._live_app = FaceAnalysis(
            name="buffalo_l",
            root=str(self.checkpoints_dir / "insightface_root"),
            allowed_modules=["detection"],
            providers=providers,
        )
        self._live_app.prepare(ctx_id=0, det_size=(320, 320), det_thresh=0.45)

        self._swapper = insightface.model_zoo.get_model(
            str(model_path), providers=providers
        )
        print("[FaceSwap] Neural face-swap engine ready!")

    def request_swap(self, image_path: Path) -> None:
        with self._lock:
            self._pending_image_path = image_path.resolve()

    def clear_source(self) -> None:
        with self._lock:
            self._pending_image_path = None
            self._active_source_face = None
            self._active_image_path = None

    def reset_neutral_pose(self) -> None:
        # FaceSwap is frame-independent; no pose drift to recalibrate
        return

    def has_active_source(self) -> bool:
        with self._lock:
            return self._active_source_face is not None or self._pending_image_path is not None

    def _apply_pending_swap(self) -> Optional[str]:
        with self._lock:
            pending = self._pending_image_path
            self._pending_image_path = None

        if pending is None:
            return None

        if not pending.exists():
            return f"Portrait file missing: {pending}"

        img = cv2.imread(str(pending))
        if img is None:
            return f"Could not read portrait image: {pending.name}"

        faces = self._source_app.get(img)
        if not faces:
            return f"No face detected in portrait: {pending.name}"

        # Pick largest face in the source portrait
        source_face = max(
            faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])
        )
        with self._lock:
            self._active_source_face = source_face
            self._active_image_path = pending
        return None

    def process_frame(self, bgr_frame: np.ndarray) -> tuple[np.ndarray, Optional[str]]:
        swap_error = self._apply_pending_swap()

        with self._lock:
            src_face = self._active_source_face

        if src_face is None:
            return bgr_frame, swap_error

        try:
            target_faces = self._live_app.get(bgr_frame)
            if not target_faces:
                return bgr_frame, swap_error

            # Swap primary (largest) face in frame
            target_face = max(
                target_faces,
                key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
            )
            swapped = self._swapper.get(bgr_frame, target_face, src_face, paste_back=True)
            return swapped, swap_error
        except Exception as exc:
            return bgr_frame, f"FaceSwap error: {exc}"
