"""Synthetic 17-keypoint skeleton clips at a fixed frame rate (test-only, numpy only).

Body in shoulder-width units relative to the shoulder midpoint (x right, y down); pixels are
(320, 240) + 200 * scale * unit. Clips follow the timelines in docs/specs/US-04.md.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from typing import Final

import numpy as np

KINDS: Final = ("wave", "raise", "raise_hold", "cross", "stretch", "drink")

_CENTER_ARRAY: Final = np.array((320.0, 240.0), dtype=float)
_PX_PER_SW: Final = 200.0
_CONF: Final = 0.9

_REST_L: Final = (0.6, 1.2)
_REST_R: Final = (-0.6, 1.2)

# Keyframes of (time s, left wrist, right wrist) in shoulder-width units; linear between them.
_KEYFRAMES: Final[
    dict[str, list[tuple[float, tuple[float, float], tuple[float, float]]]]
] = {
    "wave": [
        (0.0, _REST_L, _REST_R),
        (1.0, _REST_L, _REST_R),
        (1.3, _REST_L, (-0.8, -0.3)),
        (
            5.3,
            _REST_L,
            (-0.8, -0.3),
        ),  # waving segment overrides the right wrist, see _wrists
        (5.6, _REST_L, _REST_R),
        (8.1, _REST_L, _REST_R),
    ],
    "raise": [
        (0.0, _REST_L, _REST_R),
        (1.0, _REST_L, _REST_R),
        (1.3, _REST_L, (-0.6, -1.0)),
        (3.3, _REST_L, (-0.6, -1.0)),
        (3.6, _REST_L, _REST_R),
        (6.1, _REST_L, _REST_R),
    ],
    "raise_hold": [
        (0.0, _REST_L, _REST_R),
        (1.0, _REST_L, _REST_R),
        (1.3, _REST_L, (-0.6, -1.0)),
        (6.3, _REST_L, (-0.6, -1.0)),
        (6.6, _REST_L, _REST_R),
        (9.1, _REST_L, _REST_R),
    ],
    "cross": [
        (0.0, _REST_L, _REST_R),
        (1.0, _REST_L, _REST_R),
        (1.5, (-0.7, 0.8), (0.7, 0.8)),
        (4.0, (-0.7, 0.8), (0.7, 0.8)),
        (4.5, _REST_L, _REST_R),
        (7.0, _REST_L, _REST_R),
    ],
    "stretch": [
        (0.0, _REST_L, _REST_R),
        (1.0, _REST_L, _REST_R),
        (2.0, (0.5, -1.2), (-0.5, -1.2)),
        (3.0, _REST_L, _REST_R),
        (4.0, (0.5, -1.2), (-0.5, -1.2)),
        (5.0, _REST_L, _REST_R),
        (6.0, _REST_L, _REST_R),
    ],
    "drink": [
        (0.0, _REST_L, _REST_R),
        (1.0, _REST_L, _REST_R),
        (1.5, _REST_L, (-0.1, -0.45)),
        (3.5, _REST_L, (-0.1, -0.45)),
        (4.0, _REST_L, _REST_R),
        (5.0, _REST_L, _REST_R),
    ],
}

# Joint positions relative to the shoulder midpoint, COCO order 0..16 (x right, y down).
_BODY: Final[dict[int, tuple[float, float]]] = {
    0: (0.0, -0.6),  # nose
    1: (0.1, -0.7),  # left eye
    2: (-0.1, -0.7),  # right eye
    3: (0.2, -0.65),  # left ear
    4: (-0.2, -0.65),  # right ear
    5: (0.5, 0.0),  # left shoulder
    6: (-0.5, 0.0),  # right shoulder
    11: (0.35, 1.5),  # left hip
    12: (-0.35, 1.5),  # right hip
    13: (0.35, 2.3),  # left knee
    14: (-0.35, 2.3),  # right knee
    15: (0.35, 3.1),  # left ankle
    16: (-0.35, 3.1),  # right ankle
}
_L_SHOULDER: Final = 5
_R_SHOULDER: Final = 6
_L_WRIST: Final = 9
_R_WRIST: Final = 10
_L_ELBOW: Final = 7
_R_ELBOW: Final = 8
_WAVE_START: Final = 1.3
_WAVE_END: Final = 5.3
_WAVE_HZ: Final = 1.5
_WAVE_AMP: Final = 0.3


def _lerp_keyframes(
    keys: list[tuple[float, tuple[float, float], tuple[float, float]]], t: float
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Linear interpolation of both wrists between keyframes; clamped outside the timeline."""
    if t <= keys[0][0]:
        return keys[0][1], keys[0][2]
    for (t0, l0, r0), (t1, l1, r1) in pairwise(keys):
        if t <= t1:
            a = (t - t0) / (t1 - t0)
            left = (l0[0] + a * (l1[0] - l0[0]), l0[1] + a * (l1[1] - l0[1]))
            right = (r0[0] + a * (r1[0] - r0[0]), r0[1] + a * (r1[1] - r0[1]))
            return left, right
    return keys[-1][1], keys[-1][2]


def _wrists(kind: str, t: float) -> tuple[tuple[float, float], tuple[float, float]]:
    """Left and right wrist positions (shoulder-width units) at time t seconds."""
    left, right = _lerp_keyframes(_KEYFRAMES[kind], t)
    if kind == "wave" and _WAVE_START <= t < _WAVE_END:
        phase = 2.0 * np.pi * _WAVE_HZ * (t - _WAVE_START)
        right = (-0.8 + _WAVE_AMP * float(np.sin(phase)), -0.3)
    return left, right


def _pose(kind: str, t: float) -> np.ndarray:
    """Noise-free (17, 2) positions in shoulder-width units at time t."""
    pos = np.zeros((17, 2), dtype=float)
    for idx, (x, y) in _BODY.items():
        pos[idx] = (x, y)
    left, right = _wrists(kind, t)
    pos[_L_WRIST] = left
    pos[_R_WRIST] = right
    pos[_L_ELBOW] = (pos[_L_SHOULDER] + pos[_L_WRIST]) / 2.0
    pos[_R_ELBOW] = (pos[_R_SHOULDER] + pos[_R_WRIST]) / 2.0
    return pos


def make_clip(
    kind: str,
    scale: float = 1.0,
    fps: float = 10.0,
    noise_sw: float = 0.005,
    seed: int = 0,
) -> list[tuple[float, np.ndarray]]:
    """Return `round(total_seconds * fps)` frames of `(t, kpts)` with kpts float (17, 3), conf 0.9."""
    if kind not in _KEYFRAMES:
        raise ValueError(f"unknown kind {kind!r}; expected one of {KINDS}")
    total = _KEYFRAMES[kind][-1][0]
    n_frames = round(total * fps)
    sw_px = _PX_PER_SW * scale
    rng = np.random.default_rng(seed)
    clip: list[tuple[float, np.ndarray]] = []
    for i in range(n_frames):
        t = i / fps
        xy = _CENTER_ARRAY + sw_px * _pose(kind, t)
        xy = xy + rng.normal(0.0, noise_sw * sw_px, size=(17, 2))
        kpts = np.empty((17, 3), dtype=float)
        kpts[:, :2] = xy
        kpts[:, 2] = _CONF
        clip.append((t, kpts))
    return clip


def hide(
    clip: Sequence[tuple[float, np.ndarray]], indices: Sequence[int]
) -> list[tuple[float, np.ndarray]]:
    """Copy of the clip with the given joints set to x = y = NaN and confidence 0.0."""
    out: list[tuple[float, np.ndarray]] = []
    for t, kpts in clip:
        k = np.array(kpts, dtype=float, copy=True)
        for idx in indices:
            k[idx, 0] = np.nan
            k[idx, 1] = np.nan
            k[idx, 2] = 0.0
        out.append((t, k))
    return out
