#!/usr/bin/env python3
"""
Clones warmshao/FasterLivePortrait into ./vendor/FasterLivePortrait and downloads
ONNX model weights from Hugging Face Hub into ./vendor/FasterLivePortrait/checkpoints.

Model weights are NEVER committed to Git or Git LFS (strictly gitignored).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
FLP_DIR = BASE_DIR / "vendor" / "FasterLivePortrait"
CHECKPOINTS_DIR = FLP_DIR / "checkpoints"
FLP_REPO_URL = "https://github.com/warmshao/FasterLivePortrait.git"
HF_REPO_ID = "warmshao/FasterLivePortrait"


def ensure_flp_repo() -> None:
    if FLP_DIR.exists() and (FLP_DIR / "src").exists():
        print(f"[download_models] FasterLivePortrait already present at {FLP_DIR}")
        return

    FLP_DIR.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download_models] Cloning {FLP_REPO_URL} -> {FLP_DIR}...")
    subprocess.run(
        ["git", "clone", "--depth", "1", FLP_REPO_URL, str(FLP_DIR)],
        check=True,
    )


def download_weights(include_animal: bool = False) -> None:
    from huggingface_hub import snapshot_download

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    allow_patterns = [
        "liveportrait_onnx/*",
        "liveportrait_onnx/**",
        "insightface/*",
        "insightface/**",
    ]
    if include_animal:
        allow_patterns.extend([
            "liveportrait_animal_onnx/*",
            "liveportrait_animal_onnx/**",
        ])

    print(f"[download_models] Downloading weights from Hugging Face Hub ({HF_REPO_ID})...")
    snapshot_download(
        repo_id=HF_REPO_ID,
        local_dir=str(CHECKPOINTS_DIR),
        allow_patterns=allow_patterns,
    )
    print(f"[download_models] Weights ready in {CHECKPOINTS_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download FasterLivePortrait code and ONNX weights")
    parser.add_argument(
        "--include-animal",
        action="store_true",
        help="Also download Animal v1.1 ONNX weights (cats, dogs, wolves, etc.)",
    )
    args = parser.parse_args()

    try:
        ensure_flp_repo()
        download_weights(include_animal=args.include_animal)
    except Exception as exc:
        print(f"[download_models] Failed: {exc}", file=sys.stderr)
        sys.exit(1)

    print("\nAll set! Next step:")
    print("  1. Add your FAL_KEY in local-gpu/.env")
    print('  2. Run: python app.py --character "barack obama"')


if __name__ == "__main__":
    main()
