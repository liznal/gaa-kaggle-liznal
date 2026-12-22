"""Labelled coordinate grid overlay.

VLMs are poor at regressing pixel coordinates but good at reading labels, so
every cell is labelled (``A1`` top-left, columns -> letters, rows -> numbers)
and the model answers with a cell name.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont

_CELL_RE = re.compile(r"\s*([A-Za-z]{1,2})\s*(\d{1,3})\s*")


def col_label(i: int) -> str:
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def parse_cell(label: str) -> tuple[int, int]:
    """'C4' -> (col=2, row=3). Raises ValueError."""
    m = _CELL_RE.fullmatch(str(label))
    if not m:
        raise ValueError(f"bad cell label {label!r}")
    col = 0
    for ch in m.group(1).upper():
        col = col * 26 + (ord(ch) - 64)
    return col - 1, int(m.group(2)) - 1


@dataclass(frozen=True)
class Grid:
    cols: int
    rows: int
    width: int
    height: int

    @property
    def cell_w(self) -> float:
        return self.width / self.cols

    @property
    def cell_h(self) -> float:
        return self.height / self.rows

    def cell_center(self, label: str) -> tuple[float, float]:
        c, r = parse_cell(label)
        c = min(max(c, 0), self.cols - 1)
        r = min(max(r, 0), self.rows - 1)
        return (c + 0.5) * self.cell_w, (r + 0.5) * self.cell_h

    def label_at(self, x: float, y: float) -> str:
        c = min(max(int(x // self.cell_w), 0), self.cols - 1)
        r = min(max(int(y // self.cell_h), 0), self.rows - 1)
        return f"{col_label(c)}{r + 1}"


def grid_shape(w: int, h: int, long_side_cells: int) -> tuple[int, int]:
    if w >= h:
        return long_side_cells, max(2, round(long_side_cells * h / w))
    return max(2, round(long_side_cells * w / h)), long_side_cells


@lru_cache(maxsize=16)
def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def draw_grid(
    img: Image.Image, long_side_cells: int = 12, color: tuple[int, int, int] = (255, 230, 0)
) -> tuple[Image.Image, Grid]:
    w, h = img.size
    cols, rows = grid_shape(w, h, long_side_cells)
    grid = Grid(cols, rows, w, h)
    base = img.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    for c in range(1, cols):
        x = round(c * grid.cell_w)
        d.line([(x, 0), (x, h)], fill=color + (110,), width=1)
    for r in range(1, rows):
        y = round(r * grid.cell_h)
        d.line([(0, y), (w, y)], fill=color + (110,), width=1)
    font = _font(max(9, int(min(grid.cell_w, grid.cell_h) * 0.28)))
    for c in range(cols):
        for r in range(rows):
            label = f"{col_label(c)}{r + 1}"
            x, y = c * grid.cell_w + 2, r * grid.cell_h + 1
            d.rectangle(d.textbbox((x, y), label, font=font), fill=(0, 0, 0, 120))
            d.text((x, y), label, fill=color + (230,), font=font)
    return Image.alpha_composite(base, overlay).convert("RGB"), grid


def draw_axis_grid(
    img: Image.Image,
    step: int = 100,
    color: tuple[int, int, int] = (255, 235, 80),
) -> Image.Image:
    """Subtle 0-1000 coordinate ruler grid with edge-only tick labels (no center occlusion)."""
    w, h = img.size
    base = img.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    font = _font(max(9, min(13, int(min(w, h) * 0.022))))
    for v in range(step, 1000, step):
        x = round(v * w / 1000.0)
        y = round(v * h / 1000.0)
        alpha = 95 if v == 500 else 55
        d.line([(x, 0), (x, h)], fill=color + (alpha,), width=1)
        d.line([(0, y), (w, y)], fill=color + (alpha,), width=1)
        lbl = str(v)
        # Top edge X label
        bx = d.textbbox((x + 2, 1), lbl, font=font)
        d.rectangle(bx, fill=(0, 0, 0, 150))
        d.text((x + 2, 1), lbl, fill=color + (235,), font=font)
        # Left edge Y label
        by = d.textbbox((2, y + 1), lbl, font=font)
        d.rectangle(by, fill=(0, 0, 0, 150))
        d.text((2, y + 1), lbl, fill=color + (235,), font=font)
    return Image.alpha_composite(base, overlay).convert("RGB")
