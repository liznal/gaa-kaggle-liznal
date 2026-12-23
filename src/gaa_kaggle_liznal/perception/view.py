"""What the model sees, and how its answers map back to viewport pixels.

frame (harness px) --crop--> cropped --resize--> model image (+grid)
model coords (cell / 0-1000 normalised) --> frame px --scale--> viewport px
"""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image

from .crop import Box, full_box
from .grid import Grid, draw_axis_grid, draw_grid, grid_shape
from .image import resize_max_side, upscale_small


@dataclass
class ModelView:
    image: Image.Image
    crop: Box
    grid: Grid | None
    viewport_scale: tuple[float, float] = (1.0, 1.0)  # frame px -> viewport px

    def img_to_viewport(self, x: float, y: float) -> tuple[int, int]:
        W, H = self.image.size
        x = min(max(x, 0.0), W - 1.0)
        y = min(max(y, 0.0), H - 1.0)
        fx = self.crop.x0 + x * self.crop.w / W
        fy = self.crop.y0 + y * self.crop.h / H
        return round(fx * self.viewport_scale[0]), round(fy * self.viewport_scale[1])

    def norm_to_viewport(self, nx: float, ny: float) -> tuple[int, int]:
        """Qwen-VL style 0..1000 coordinates relative to the model image."""
        W, H = self.image.size
        return self.img_to_viewport(nx / 1000.0 * W, ny / 1000.0 * H)

    def cell_to_viewport(self, label: str) -> tuple[int, int]:
        if self.grid is None:
            raise ValueError("grid disabled; cell coordinates unavailable")
        return self.img_to_viewport(*self.grid.cell_center(label))


def build_model_view(
    frame: Image.Image,
    crop: Box | None,
    max_side: int,
    grid_cells: int | None,
    viewport_scale: tuple[float, float] = (1.0, 1.0),
    grid_mode: str = "cells",
) -> ModelView:
    crop = crop or full_box(*frame.size)
    img = frame if crop == full_box(*frame.size) else frame.crop(crop.as_tuple())
    img = upscale_small(img)
    img = resize_max_side(img, max_side)
    grid = None
    if grid_cells:
        if grid_mode == "axis":
            w, h = img.size
            cols, rows = grid_shape(w, h, grid_cells)
            grid = Grid(cols, rows, w, h)
            img = draw_axis_grid(img)
        else:
            img, grid = draw_grid(img, grid_cells)
    return ModelView(image=img, crop=crop, grid=grid, viewport_scale=viewport_scale)
