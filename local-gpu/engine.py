"""
Thread-safe wrapper around warmshao/FasterLivePortrait for real-time
neural portrait animation with atomic hot-swapping and 6-frame cross-fades.
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


class NeuralPortraitEngine:
    """
    Loads FasterLivePortrait (ONNX on macOS/CPU/DirectML or TensorRT on NVIDIA CUDA)
    and animates a single still portrait live from webcam frames.
    """

    def __init__(
        self,
        flp_dir: Path,
        cfg_path: Optional[Path] = None,
        is_animal: bool = False,
        paste_back: bool = True,
    ) -> None:
        self.flp_dir = flp_dir.resolve()
        self.is_animal = is_animal
        self.paste_back = paste_back
        self._lock = threading.Lock()
        self._pipe = None
        self._first_frame = True
        self._pending_image_path: Optional[Path] = None
        self._active_image_path: Optional[Path] = None
        self._prev_frame_for_blend: Optional[np.ndarray] = None
        self._crossfade_remaining = 0
        self._crossfade_total = 6

        if not self.flp_dir.exists():
            raise FileNotFoundError(
                f"FasterLivePortrait repo not found at {self.flp_dir}.\n"
                "Run `python download_models.py` (or `./setup_macos.sh`) first."
            )

        # Ensure FasterLivePortrait is importable and resolves relative checkpoint paths
        if str(self.flp_dir) not in sys.path:
            sys.path.insert(0, str(self.flp_dir))

        self.cfg_path = self._resolve_config(cfg_path)
        self._init_pipeline()

    def _resolve_config(self, cfg_path: Optional[Path]) -> Path:
        if cfg_path is not None:
            return cfg_path.resolve()
        trt_cfg = self.flp_dir / "configs" / "trt_infer.yaml"
        onnx_cfg = self.flp_dir / "configs" / "onnx_infer.yaml"

        # Prefer TensorRT only when explicitly available on CUDA Linux/Windows
        has_trt = False
        if sys.platform != "darwin":
            try:
                import tensorrt  # noqa: F401

                has_trt = trt_cfg.exists()
            except Exception:
                has_trt = False

        return trt_cfg if has_trt else onnx_cfg

    def _install_non_cuda_shims(self) -> None:
        """
        Upstream FasterLivePortrait calls torch.cuda.current_device(),
        torch.cuda.current_stream(), and torch.cuda.nvtx.range_push/pop even
        when running ONNX Runtime on Apple Silicon macOS (CoreML/CPU).
        Provide safe no-op shims when CUDA is unavailable.
        """
        import torch

        if torch.cuda.is_available():
            return

        class _DummyCudaStream:
            cuda_stream = 0

        torch.cuda.current_device = lambda: "cpu"  # type: ignore[assignment]
        torch.cuda.current_stream = lambda *args, **kwargs: _DummyCudaStream()  # type: ignore[assignment]
        if hasattr(torch.cuda, "nvtx"):
            torch.cuda.nvtx.range_push = lambda *args, **kwargs: 0  # type: ignore[assignment]
            torch.cuda.nvtx.range_pop = lambda *args, **kwargs: 0  # type: ignore[assignment]

        # On macOS Apple Silicon, FasterLivePortrait's 3D GridSample ops split
        # warping_spade.onnx into 32 CoreML<->CPU partitions, making CoreML ~2x
        # slower than tuned multi-threaded CPUExecutionProvider.
        if sys.platform == "darwin" and os.getenv("FLP_USE_COREML", "0") != "1":
            import onnxruntime as ort

            orig_session = ort.InferenceSession
            if not getattr(orig_session, "_vff_mac_tuned", False):
                class _MacTunedSession(orig_session):  # type: ignore[misc,valid-type]
                    _vff_mac_tuned = True

                    def __init__(self, path, *args, **kwargs):
                        opts = kwargs.get("sess_options") or ort.SessionOptions()
                        opts.intra_op_num_threads = max(1, (os.cpu_count() or 8) - 1)
                        opts.graph_optimization_level = (
                            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                        )
                        kwargs["sess_options"] = opts
                        kwargs["providers"] = ["CPUExecutionProvider"]
                        super().__init__(path, *args, **kwargs)

                ort.InferenceSession = _MacTunedSession  # type: ignore[misc]

    def _init_pipeline(self) -> None:
        from omegaconf import OmegaConf

        self._install_non_cuda_shims()

        # FasterLivePortrait configs reference ./checkpoints relative to its repo root
        prev_cwd = Path.cwd()
        try:
            os.chdir(self.flp_dir)
            infer_cfg = OmegaConf.load(str(self.cfg_path))
            infer_cfg.infer_params.flag_pasteback = self.paste_back

            # Import pipeline lazily after adding flp_dir to sys.path
            from src.pipelines.faster_live_portrait_pipeline import (
                FasterLivePortraitPipeline,
            )

            self._pipe = FasterLivePortraitPipeline(
                cfg=infer_cfg, is_animal=self.is_animal
            )
        finally:
            os.chdir(prev_cwd)

    def request_swap(self, image_path: Path) -> None:
        """Queues a new source portrait to be swapped atomically on the render loop."""
        with self._lock:
            self._pending_image_path = image_path.resolve()

    def reset_neutral_pose(self) -> None:
        """Recalibrates relative driving motion from the next webcam frame."""
        with self._lock:
            self._first_frame = True

    def _apply_pending_swap(self) -> Optional[str]:
        with self._lock:
            pending = self._pending_image_path
            self._pending_image_path = None

        if pending is None:
            return None

        if not pending.exists():
            return f"Portrait file missing: {pending}"

        prev_cwd = Path.cwd()
        try:
            os.chdir(self.flp_dir)
            ok = self._pipe.prepare_source(str(pending), realtime=True)
        finally:
            os.chdir(prev_cwd)

        if not ok:
            return f"No face detected in portrait: {pending.name}"

        self._active_image_path = pending
        self._first_frame = True
        self._crossfade_remaining = self._crossfade_total
        return None

    def has_active_source(self) -> bool:
        return self._active_image_path is not None

    def process_frame(self, bgr_frame: np.ndarray) -> tuple[np.ndarray, Optional[str]]:
        """
        Animates the active source portrait using `bgr_frame` as the live driver.
        Returns `(rendered_bgr_frame, optional_warning_message)`.
        """
        swap_error = self._apply_pending_swap()

        if self._pipe is None or not self.has_active_source():
            return bgr_frame, swap_error

        prev_cwd = Path.cwd()
        try:
            os.chdir(self.flp_dir)
            result = self._pipe.run(
                bgr_frame,
                self._pipe.src_imgs[0],
                self._pipe.src_infos[0],
                first_frame=self._first_frame,
            )
        except Exception as exc:
            return bgr_frame, f"Inference error: {exc}"
        finally:
            os.chdir(prev_cwd)

        self._first_frame = False

        # FasterLivePortrait returns (dri_crop, out_crop, out_org) or a 4-tuple across versions
        out_frame = None
        if isinstance(result, (tuple, list)):
            # Prefer full pasted-back frame (out_org) if available, otherwise out_crop
            if len(result) >= 3 and result[2] is not None:
                out_frame = result[2]
            elif len(result) >= 2 and result[1] is not None:
                out_frame = result[1]
        elif isinstance(result, np.ndarray):
            out_frame = result

        if out_frame is None:
            return bgr_frame, swap_error

        # FasterLivePortrait outputs RGB uint8 arrays; convert to BGR for OpenCV/pyvirtualcam
        if out_frame.dtype != np.uint8:
            out_frame = np.clip(out_frame, 0, 255).astype(np.uint8)
        rendered_bgr = cv2.cvtColor(out_frame, cv2.COLOR_RGB2BGR)

        # Match output dimensions cleanly to the camera aspect / window
        if self._crossfade_remaining > 0 and self._prev_frame_for_blend is not None:
            prev = self._prev_frame_for_blend
            if prev.shape != rendered_bgr.shape:
                prev = cv2.resize(prev, (rendered_bgr.shape[1], rendered_bgr.shape[0]))
            alpha = 1.0 - (self._crossfade_remaining / float(self._crossfade_total + 1))
            blended = cv2.addWeighted(rendered_bgr, alpha, prev, 1.0 - alpha, 0.0)
            self._crossfade_remaining -= 1
            self._prev_frame_for_blend = blended
            return blended, swap_error

        self._prev_frame_for_blend = rendered_bgr
        return rendered_bgr, swap_error
