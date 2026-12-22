from __future__ import annotations

import numpy as np
from PIL import Image

from gaa_kaggle_liznal.config import PerceptionConfig
from gaa_kaggle_liznal.perception.crop import Box, CropTracker, detect_game_box
from gaa_kaggle_liznal.perception.grid import col_label, draw_grid, parse_cell
from gaa_kaggle_liznal.perception.view import build_model_view


def _canvas_frame(vw=800, vh=600, box=(100, 60, 700, 540), bg=(20, 20, 25)) -> np.ndarray:
    arr = np.full((vh, vw, 3), bg, dtype=np.uint8)
    x0, y0, x1, y1 = box
    arr[y0:y1, x0:x1] = (40, 120, 200)
    return arr


def test_detect_game_box_centered_canvas():
    arr = _canvas_frame(800, 600, (100, 60, 700, 540))
    box = detect_game_box(arr)
    assert box is not None
    assert abs(box.x0 - 100) <= 10
    assert abs(box.y0 - 60) <= 10
    assert abs(box.x1 - 700) <= 10
    assert abs(box.y1 - 540) <= 10


def test_detect_game_box_blank_and_full_noise():
    blank = np.full((400, 600, 3), 30, dtype=np.uint8)
    assert detect_game_box(blank) is None

    rng = np.random.default_rng(0)
    noisy = rng.integers(0, 255, size=(400, 600, 3), dtype=np.uint8)
    box = detect_game_box(noisy)
    assert box == Box(0, 0, 600, 400)


def test_crop_tracker_grows_monotonically_and_resets_on_resize():
    cfg = PerceptionConfig(crop_detect_every_s=0.1)
    tracker = CropTracker(cfg)

    b1 = tracker.update(_canvas_frame(800, 600, (200, 150, 600, 450)), now=1.0)
    b2 = tracker.update(_canvas_frame(800, 600, (100, 100, 650, 500)), now=1.2)
    assert b2.x0 <= b1.x0 and b2.y0 <= b1.y0 and b2.x1 >= b1.x1 and b2.y1 >= b1.y1

    # Shrinking content must NOT shrink the tracked crop within the same game
    b3 = tracker.update(_canvas_frame(800, 600, (250, 200, 550, 400)), now=1.5)
    assert b3 == b2

    # Resolution change restarts tracking
    b4 = tracker.update(_canvas_frame(640, 480, (80, 60, 560, 420)), now=2.0)
    assert b4.x1 <= 640 and b4.y1 <= 480


def test_grid_labels_and_model_view_mapping():
    assert col_label(0) == "A"
    assert col_label(25) == "Z"
    assert col_label(26) == "AA"
    assert parse_cell("C4") == (2, 3)
    assert parse_cell(" aa12 ") == (26, 11)

    frame = Image.fromarray(_canvas_frame(1000, 500, (100, 50, 900, 450)))
    crop = Box(100, 50, 900, 450)  # 800x400
    mv = build_model_view(frame, crop, max_side=400, grid_cells=8, viewport_scale=(2.0, 2.0))
    assert mv.image.size == (400, 200)
    assert mv.grid is not None
    assert mv.grid.cols == 8 and mv.grid.rows == 4

    # Top-left cell A1 center in cropped frame is (50, 50) -> frame (150, 100) -> viewport (300, 200)
    assert mv.cell_to_viewport("A1") == (300, 200)
    # Normalised (500, 500) -> center of crop (500, 250) -> viewport (1000, 500)
    assert mv.norm_to_viewport(500, 500) == (1000, 500)

    # draw_grid returns RGB of same size
    drawn, g = draw_grid(Image.new("RGB", (320, 240)), long_side_cells=8)
    assert drawn.size == (320, 240) and drawn.mode == "RGB"
    assert g.label_at(1, 1) == "A1"
