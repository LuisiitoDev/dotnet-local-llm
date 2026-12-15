"""Gesture rules on a window of skeleton frames, measured in shoulder widths (pure functions)."""

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

Frame = tuple[float, np.ndarray]

NOSE = 0
L_SHOULDER = 5
R_SHOULDER = 6
L_WRIST = 9
R_WRIST = 10
L_HIP = 11
R_HIP = 12

GESTURES = ("wave", "hand_raised", "arms_crossed")

_SCORE_SLOPE = 0.8
_TIME_EPS = 1e-9
_MIN_SHOULDER_PX = 1.0


@dataclass(frozen=True)
class GestureParams:
    min_conf: float = 0.5
    raise_above_nose_sw: float = 0.2
    raise_max_speed_sw_s: float = 0.5
    still_window_s: float = 0.3
    cross_min_reach_sw: float = 1.0
    wave_window_s: float = 1.5
    wave_direction_changes: int = 3
    wave_min_swing_sw: float = 0.3


class GestureScore(NamedTuple):
    score: float
    side: str | None


def _check_shape(kpts: np.ndarray) -> None:
    if np.shape(kpts) != (17, 3):
        raise ValueError(f"kpts must have shape (17, 3), got {np.shape(kpts)}")


def _visible(kpts: np.ndarray, idx: int, min_conf: float) -> bool:
    x, y, conf = kpts[idx]
    return not (math.isnan(x) or math.isnan(y)) and conf >= min_conf


def shoulder_width(kpts: np.ndarray, min_conf: float = 0.5) -> float | None:
    """Pixel distance between the shoulders, or None when it is not measurable."""
    _check_shape(kpts)
    if not (
        _visible(kpts, L_SHOULDER, min_conf) and _visible(kpts, R_SHOULDER, min_conf)
    ):
        return None
    width = float(np.hypot(*(kpts[R_SHOULDER, :2] - kpts[L_SHOULDER, :2])))
    return width if width >= _MIN_SHOULDER_PX else None


def _at_least(value: float, threshold: float) -> float:
    return min(1.0, _SCORE_SLOPE * value / threshold) if value > 0 else 0.0


def _at_most(value: float, threshold: float) -> float:
    return 1.0 if value == 0 else min(1.0, _SCORE_SLOPE * threshold / value)


def _wrist_speed(
    window: Sequence[Frame], wrist: int, t_now: float, p: GestureParams
) -> float | None:
    """Wrist path length per second, in shoulder widths, over the still window."""
    recent = [
        (t, k)
        for t, k in window
        if t >= t_now - p.still_window_s - _TIME_EPS and _visible(k, wrist, p.min_conf)
    ]
    if len(recent) < 2:
        return None
    path = 0.0
    for (_, before), (_, after) in itertools.pairwise(recent):
        width = shoulder_width(after, p.min_conf)
        if width is None:
            return None
        path += float(np.linalg.norm(after[wrist, :2] - before[wrist, :2])) / width
    return path / (recent[-1][0] - recent[0][0])


def _wrist_raise(window: Sequence[Frame], wrist: int, p: GestureParams) -> float:
    t_now, cur = window[-1]
    width = shoulder_width(cur, p.min_conf)
    if width is None or not (
        _visible(cur, NOSE, p.min_conf) and _visible(cur, wrist, p.min_conf)
    ):
        return 0.0
    speed = _wrist_speed(window, wrist, t_now, p)
    if speed is None:
        return 0.0
    height = (cur[NOSE, 1] - cur[wrist, 1]) / width
    return min(
        _at_least(height, p.raise_above_nose_sw),
        _at_most(speed, p.raise_max_speed_sw_s),
    )


def score_hand_raised(window: Sequence[Frame], params: GestureParams) -> GestureScore:
    """Higher wrist above the nose and still; side is that wrist ("right" on a tie)."""
    for _, kpts in window:
        _check_shape(kpts)
    if not window:
        return GestureScore(0.0, None)
    best = GestureScore(0.0, None)
    for side, wrist in (("right", R_WRIST), ("left", L_WRIST)):
        score = _wrist_raise(window, wrist, params)
        if score > best.score:
            best = GestureScore(score, side)
    return best


def score_arms_crossed(window: Sequence[Frame], params: GestureParams) -> GestureScore:
    """Both wrists reach across to the opposite shoulder line, between shoulders and hips."""
    for _, kpts in window:
        _check_shape(kpts)
    if not window:
        return GestureScore(0.0, None)
    _, cur = window[-1]
    mc = params.min_conf
    needed = (L_SHOULDER, R_SHOULDER, L_WRIST, R_WRIST, L_HIP, R_HIP)
    width = shoulder_width(cur, mc)
    if width is None or not all(_visible(cur, i, mc) for i in needed):
        return GestureScore(0.0, None)

    ls, rs = cur[L_SHOULDER, :2], cur[R_SHOULDER, :2]
    unit = (rs - ls) / width
    reach_l = float(np.dot(cur[L_WRIST, :2] - ls, unit)) / width
    reach_r = float(np.dot(cur[R_WRIST, :2] - rs, -unit)) / width
    reach = _at_least(min(reach_l, reach_r), params.cross_min_reach_sw)

    top, bottom = sorted(((ls[1] + rs[1]) / 2, (cur[L_HIP, 1] + cur[R_HIP, 1]) / 2))
    in_band = all(top <= cur[w, 1] <= bottom for w in (L_WRIST, R_WRIST))
    score = min(reach, 1.0 if in_band else 0.0)
    return GestureScore(score, "both") if score > 0 else GestureScore(0.0, None)


def _direction_changes(xs: Sequence[float], swing: float) -> int:
    """Zigzag count: direction changes of at least `swing` between running extremes."""
    lo = hi = xs[0]
    direction = 0  # +1 up, -1 down, 0 not set yet
    extreme = xs[0]
    changes = 0
    for x in xs:
        lo, hi = min(lo, x), max(hi, x)
        if direction == 0:
            if x - lo >= swing:
                direction, extreme = 1, hi
            elif hi - x >= swing:
                direction, extreme = -1, lo
            else:
                continue
        if direction == 1:
            if x > extreme:
                extreme = x
            elif extreme - x >= swing:
                changes += 1
                direction, extreme = -1, x
        elif x < extreme:
            extreme = x
        elif x - extreme >= swing:
            changes += 1
            direction, extreme = 1, x
    return changes


def _wrist_wave(
    window: Sequence[Frame], wrist: int, shoulder: int, p: GestureParams
) -> float:
    _, cur = window[-1]
    mc = p.min_conf
    if not all(_visible(cur, i, mc) for i in (L_SHOULDER, R_SHOULDER, wrist)):
        return 0.0
    if not cur[wrist, 1] < cur[shoulder, 1]:
        return 0.0
    xs = []
    for _, kpts in window:
        width = shoulder_width(kpts, mc)
        if width is None or not _visible(kpts, wrist, mc):
            continue
        if not kpts[wrist, 1] < kpts[shoulder, 1]:
            continue
        mid_x = (kpts[L_SHOULDER, 0] + kpts[R_SHOULDER, 0]) / 2
        xs.append((kpts[wrist, 0] - mid_x) / width)
    if not xs:
        return 0.0
    changes = _direction_changes(xs, p.wave_min_swing_sw)
    return _at_least(changes, p.wave_direction_changes)


def score_wave(window: Sequence[Frame], params: GestureParams) -> GestureScore:
    """Hand waved side to side above its shoulder; side is that wrist ("right" on a tie)."""
    for _, kpts in window:
        _check_shape(kpts)
    if not window:
        return GestureScore(0.0, None)
    best = GestureScore(0.0, None)
    for side, wrist, shoulder in (
        ("right", R_WRIST, R_SHOULDER),
        ("left", L_WRIST, L_SHOULDER),
    ):
        score = _wrist_wave(window, wrist, shoulder, params)
        if score > best.score:
            best = GestureScore(score, side)
    return best


def score_all(
    window: Sequence[Frame], params: GestureParams
) -> dict[str, GestureScore]:
    """The three gesture scores, keys in GESTURES order."""
    scorers = {
        "wave": score_wave,
        "hand_raised": score_hand_raised,
        "arms_crossed": score_arms_crossed,
    }
    return {name: scorers[name](window, params) for name in GESTURES}
