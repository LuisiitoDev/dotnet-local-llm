"""Drawing on a numpy image: smoothed skeleton and status text. Never opens a window."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import cv2
import numpy as np

from edge.edge_sensor.gestures import GESTURES
from edge.edge_sensor.perception.pose_yolo import SKELETON

JOINT_RADIUS = 3
JOINT_COLOR = (0, 0, 255)
BONE_COLOR = (255, 160, 0)
BONE_THICKNESS = 2
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.6
TEXT_COLOR = (255, 255, 255)
OUTLINE_COLOR = (0, 0, 0)
TEXT_THICKNESS = 1
OUTLINE_THICKNESS = 3
TEXT_X = 10
TEXT_FIRST_Y = 24
LINE_SPACING = 24
KEYPOINT_FIELDS = 3


def draw_skeleton(
    frame: np.ndarray, kpts: np.ndarray | None, min_conf: float = 0.5
) -> np.ndarray:
    """Draw visible joints and bones between visible joints, in place."""
    if kpts is None:
        return frame
    if kpts.shape != (17, KEYPOINT_FIELDS):
        raise ValueError(f"kpts must have shape (17, 3), got {kpts.shape}")
    visible = ~np.isnan(kpts[:, 0]) & ~np.isnan(kpts[:, 1]) & (kpts[:, 2] >= min_conf)
    for a, b in SKELETON:
        if visible[a] and visible[b]:
            cv2.line(
                frame,
                (int(kpts[a, 0]), int(kpts[a, 1])),
                (int(kpts[b, 0]), int(kpts[b, 1])),
                BONE_COLOR,
                BONE_THICKNESS,
            )
    for i in np.flatnonzero(visible):
        cv2.circle(
            frame, (int(kpts[i, 0]), int(kpts[i, 1])), JOINT_RADIUS, JOINT_COLOR, -1
        )
    return frame


def status_lines(
    scores: Mapping[str, tuple[float, str | None]],
    state: str,
    gesture: str | None,
    score: float,
    fps: float,
    step_ms: float | None,
) -> list[str]:
    """The five status lines: state, one per gesture, then FPS and step time."""
    lines = ["IDLE" if gesture is None else f"{state} {gesture} {score:.2f}"]
    for name in GESTURES:
        value, side = scores.get(name, (0.0, None))
        line = f"{name} {value:.2f}"
        if side is not None:
            line += f" {side}"
        lines.append(line)
    fps_line = f"{fps:.1f} FPS"
    if step_ms is not None:
        fps_line += f" | step {step_ms:.1f} ms"
    lines.append(fps_line)
    return lines


def draw_status(frame: np.ndarray, lines: Sequence[str]) -> np.ndarray:
    """Write lines top-left, one per 24 px: white text on a dark outline, in place."""
    for i, text in enumerate(lines):
        org = (TEXT_X, TEXT_FIRST_Y + i * LINE_SPACING)
        cv2.putText(
            frame, text, org, FONT, FONT_SCALE, OUTLINE_COLOR, OUTLINE_THICKNESS
        )
        cv2.putText(frame, text, org, FONT, FONT_SCALE, TEXT_COLOR, TEXT_THICKNESS)
    return frame
