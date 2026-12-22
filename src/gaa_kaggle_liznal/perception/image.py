"""Image decoding and cheap frame statistics."""

from __future__ import annotations

import base64
import io
from typing import Any

import numpy as np
from PIL import Image


def to_pil(img: Any) -> Image.Image:
    """Accept PIL / JPEG-PNG bytes / numpy / base64 (data URL) and return RGB PIL."""
    if isinstance(img, Image.Image):
        return img if img.mode == "RGB" else img.convert("RGB")
    if isinstance(img, (bytes, bytearray, memoryview)):
        return Image.open(io.BytesIO(bytes(img))).convert("RGB")
    if isinstance(img, np.ndarray):
        arr = img
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        return Image.fromarray(arr[..., :3].astype(np.uint8), "RGB")
    if isinstance(img, str):
        s = img.split(",", 1)[1] if img.startswith("data:") else img
        return Image.open(io.BytesIO(base64.b64decode(s))).convert("RGB")
    raise TypeError(f"unsupported image type {type(img)!r}")


def resize_max_side(img: Image.Image, max_side: int) -> Image.Image:
    w, h = img.size
    s = min(1.0, max_side / max(w, h))
    if s < 1.0:
        img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
    return img


def to_data_url(img: Image.Image, quality: int = 80) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def small_gray(img: Image.Image, size: tuple[int, int] = (64, 40)) -> np.ndarray:
    return np.asarray(img.convert("L").resize(size, Image.BILINEAR), dtype=np.float32)


def motion(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None or a.shape != b.shape:
        return float("inf")
    return float(np.abs(a - b).mean())
