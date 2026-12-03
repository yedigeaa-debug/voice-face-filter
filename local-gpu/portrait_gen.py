"""
On-demand character portrait generator using FLUX.1 [schnell] (fal.ai or Replicate)
with local disk caching in ./character_cache/ for $0 instant repeat switches.
"""

from __future__ import annotations

import base64
import os
import re
from pathlib import Path
from typing import Optional

import requests


def slugify_character(name: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", name.lower().strip()).strip("_")
    return cleaned[:64] or "character"


def build_portrait_prompt(character_name: str, style: str = "photorealistic") -> str:
    subject = character_name.strip()[:120]
    if style == "stylized":
        return (
            f"front-facing symmetrical studio portrait of {subject}, "
            "cinematic 3D character render, looking directly at camera, "
            "neutral expression, even soft studio lighting, centered head and shoulders, "
            "clean studio background, sharp focus"
        )
    return (
        f"photorealistic studio portrait photograph of {subject}, "
        "front-facing head and shoulders, looking directly into camera, "
        "neutral relaxed expression, natural skin texture, soft even diffused studio lighting, "
        "clean softly blurred background, 85mm DSLR lens, ultra detailed, sharp focus"
    )


class PortraitGenerator:
    def __init__(
        self,
        cache_dir: Path,
        provider: str = "fal",
        style: str = "photorealistic",
        image_size: int = 768,
    ) -> None:
        self.cache_dir = cache_dir.resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.provider = provider.lower().strip()
        self.style = style
        self.image_size = image_size

    def list_cached(self) -> list[Path]:
        exts = {".jpg", ".jpeg", ".png", ".webp"}
        files = [p for p in self.cache_dir.iterdir() if p.suffix.lower() in exts]
        return sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)

    def get_cached_path(self, character_name: str) -> Optional[Path]:
        slug = slugify_character(character_name)
        for ext in (".jpg", ".png", ".jpeg", ".webp"):
            candidate = self.cache_dir / f"{slug}{ext}"
            if candidate.exists():
                return candidate
        return None

    def get_or_generate(
        self, character_name: str, force_regenerate: bool = False
    ) -> tuple[Path, bool]:
        """
        Returns `(image_path, from_cache)`.
        Checks ./character_cache/ first for instant $0 repeat switching.
        """
        if not force_regenerate:
            cached = self.get_cached_path(character_name)
            if cached is not None:
                return cached, True

        prompt = build_portrait_prompt(character_name, style=self.style)
        if self.provider == "replicate":
            img_bytes = self._generate_replicate(prompt)
        else:
            img_bytes = self._generate_fal(prompt)

        out_path = self.cache_dir / f"{slugify_character(character_name)}.jpg"
        out_path.write_bytes(img_bytes)
        return out_path, False

    def _generate_fal(self, prompt: str) -> bytes:
        fal_key = os.getenv("FAL_KEY", "").strip()
        if not fal_key:
            raise RuntimeError(
                "FAL_KEY is not set. Add FAL_KEY=your_key to local-gpu/.env "
                "or export FAL_KEY in your shell."
            )
        fal_key = re.sub(r"^(?:Key|Bearer)\s+", "", fal_key, flags=re.IGNORECASE)

        resp = requests.post(
            "https://fal.run/fal-ai/flux/schnell",
            headers={
                "Authorization": f"Key {fal_key}",
                "Content-Type": "application/json",
            },
            json={
                "prompt": prompt,
                "image_size": {"width": self.image_size, "height": self.image_size},
                "num_inference_steps": 4,
                "num_images": 1,
                "enable_safety_checker": True,
                "output_format": "jpeg",
                "sync_mode": True,
            },
            timeout=45,
        )
        if not resp.ok:
            raise RuntimeError(f"fal.ai HTTP {resp.status_code}: {resp.text[:240]}")

        payload = resp.json()
        images = payload.get("images") or []
        if not images or not images[0].get("url"):
            raise RuntimeError("fal.ai response did not include an image URL.")

        url: str = images[0]["url"]
        if url.startswith("data:image/") and "," in url:
            _, b64 = url.split(",", 1)
            return base64.b64decode(b64)

        img_resp = requests.get(url, timeout=30)
        img_resp.raise_for_status()
        return img_resp.content

    def _generate_replicate(self, prompt: str) -> bytes:
        token = os.getenv("REPLICATE_API_TOKEN", "").strip()
        if not token:
            raise RuntimeError(
                "REPLICATE_API_TOKEN is not set. Add it to local-gpu/.env."
            )

        resp = requests.post(
            "https://api.replicate.com/v1/models/black-forest-labs/flux-schnell/predictions",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "Prefer": "wait",
            },
            json={
                "input": {
                    "prompt": prompt,
                    "aspect_ratio": "1:1",
                    "num_outputs": 1,
                    "output_format": "jpg",
                    "num_inference_steps": 4,
                }
            },
            timeout=60,
        )
        if not resp.ok:
            raise RuntimeError(f"Replicate HTTP {resp.status_code}: {resp.text[:240]}")

        payload = resp.json()
        output = payload.get("output")
        image_url = output[0] if isinstance(output, list) and output else output
        if not image_url or not isinstance(image_url, str):
            raise RuntimeError(f"Unexpected Replicate output: {payload}")

        img_resp = requests.get(image_url, timeout=30)
        img_resp.raise_for_status()
        return img_resp.content
