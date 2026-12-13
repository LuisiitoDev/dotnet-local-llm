import numpy as np
import pytest

from edge.edge_sensor.window import draw_skeleton, draw_status, status_lines


def black() -> np.ndarray:
    return np.zeros((480, 640, 3), dtype=np.uint8)


def kpts_with(joints: dict[int, tuple[float, float, float]]) -> np.ndarray:
    k = np.full((17, 3), np.nan)
    k[:, 2] = 0.0
    for i, (x, y, c) in joints.items():
        k[i] = (x, y, c)
    return k


def test_visible_joint_is_drawn_at_its_position() -> None:
    frame = draw_skeleton(black(), kpts_with({9: (100.0, 100.0, 0.9)}))
    assert frame[98:103, 98:103].any()


def test_low_confidence_and_nan_joints_and_bone_midpoint_unchanged() -> None:
    # Joint 5 visible at (100, 100); joint 7 is low confidence at (200, 200); joint 9 is NaN.
    # Bone (5, 7) is in SKELETON: its midpoint (150, 150) must stay black.
    k = kpts_with({5: (100.0, 100.0, 0.9), 7: (200.0, 200.0, 0.3)})
    k[9] = (np.nan, np.nan, 0.9)
    frame = draw_skeleton(black(), k)
    assert not frame[150, 150].any()
    assert not frame[198:203, 198:203].any()
    # The visible joint 5 is drawn, so the test would catch a missing draw.
    assert frame[98:103, 98:103].any()


def test_nan_only_joint_draws_nothing() -> None:
    k = np.full((17, 3), np.nan)
    frame = draw_skeleton(black(), k)
    assert not frame.any()


def test_none_draws_nothing_and_returns_frame() -> None:
    img = black()
    assert draw_skeleton(img, None) is img
    assert not img.any()


def test_draws_in_place_and_returns_same_frame() -> None:
    img = black()
    out = draw_skeleton(img, kpts_with({0: (50.0, 50.0, 0.9)}))
    assert out is img
    assert img.any()


def test_wrong_shape_raises_value_error() -> None:
    with pytest.raises(ValueError):
        draw_skeleton(black(), np.zeros((17, 2)))


def test_status_lines_idle() -> None:
    lines = status_lines({}, "IDLE", None, 0.0, 29.96, None)
    assert lines == [
        "IDLE",
        "wave 0.00",
        "hand_raised 0.00",
        "arms_crossed 0.00",
        "30.0 FPS",
    ]


def test_status_lines_holding_with_side_and_step() -> None:
    scores = {
        "wave": (0.12, None),
        "hand_raised": (0.86, "right"),
        "arms_crossed": (0.05, None),
    }
    lines = status_lines(scores, "HOLDING", "hand_raised", 0.86, 29.97, 12.34)
    assert lines == [
        "HOLDING hand_raised 0.86",
        "wave 0.12",
        "hand_raised 0.86 right",
        "arms_crossed 0.05",
        "30.0 FPS | step 12.3 ms",
    ]


def test_draw_status_touches_only_top_left() -> None:
    img = black()
    lines = ["IDLE", "wave 0.00", "hand_raised 0.00", "arms_crossed 0.00", "30.0 FPS"]
    out = draw_status(img, lines)
    assert out is img
    ys, xs = np.nonzero(img.any(axis=2))
    assert ys.size > 0
    assert ys.max() < 24 * len(lines) + 5
    assert xs.max() < 320
