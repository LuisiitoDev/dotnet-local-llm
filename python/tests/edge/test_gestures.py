import dataclasses
import math

import numpy as np
import pytest

from edge.edge_sensor.gestures import (
    GESTURES,
    L_HIP,
    L_SHOULDER,
    L_WRIST,
    NOSE,
    R_HIP,
    R_SHOULDER,
    R_WRIST,
    GestureParams,
    GestureScore,
    score_arms_crossed,
    score_hand_raised,
    shoulder_width,
)

P = GestureParams()
NONE = GestureScore(0.0, None)
# Body in shoulder widths from the shoulder midpoint (x right, y down).
BODY = {
    NOSE: (0.0, -0.6),
    L_SHOULDER: (0.5, 0.0),
    R_SHOULDER: (-0.5, 0.0),
    L_HIP: (0.35, 1.5),
    R_HIP: (-0.35, 1.5),
    L_WRIST: (0.6, 1.2),
    R_WRIST: (-0.6, 1.2),
}
RAISED = (-0.6, -1.0)  # right wrist 0.4 sw above the nose
CROSSED = {L_WRIST: (-0.7, 0.8), R_WRIST: (0.7, 0.8)}


def pose(scale=1.0, wrists=None, hidden=(), conf=0.9):
    body = {**BODY, **(wrists or {})}
    kpts = np.zeros((17, 3))
    for idx, (x, y) in body.items():
        kpts[idx] = (320 + 200 * scale * x, 240 + 200 * scale * y, conf)
    for idx in hidden:
        kpts[idx] = (math.nan, math.nan, 0.0)
    return kpts


def still(kpts, n=4):
    return [(i * 0.1, kpts) for i in range(n)]


def test_constants_params_and_score():
    assert GESTURES == ("wave", "hand_raised", "arms_crossed")
    assert (NOSE, L_SHOULDER, R_SHOULDER, L_WRIST, R_WRIST, L_HIP, R_HIP) == (
        0,
        5,
        6,
        9,
        10,
        11,
        12,
    )
    assert GestureParams() == GestureParams(0.5, 0.2, 0.5, 0.3, 1.0, 1.5, 3, 0.3)
    with pytest.raises(dataclasses.FrozenInstanceError):
        P.min_conf = 0.9  # type: ignore[misc]
    assert GestureScore(0.0, None) == NONE


def test_shoulder_width():
    assert shoulder_width(pose()) == pytest.approx(200.0)
    assert shoulder_width(pose(hidden=(L_SHOULDER,))) is None
    assert shoulder_width(pose(conf=0.3)) is None
    assert shoulder_width(pose(scale=0.004)) is None  # under 1 px
    with pytest.raises(ValueError):
        shoulder_width(np.zeros((16, 3)))


def test_hand_raised():
    score, side = score_hand_raised(still(pose(wrists={R_WRIST: RAISED})), P)
    assert score >= 0.8 - 1e-9 and side == "right"
    assert score_hand_raised(still(pose()), P) == NONE  # wrists below the nose
    assert score_hand_raised([(0.0, pose(wrists={R_WRIST: RAISED}))], P) == NONE
    assert score_hand_raised([], P) == NONE
    # Wrist 0.4 sw above the nose, moving 0.2 sw per 0.1 s = 2 sw/s.
    fast = [
        (i * 0.1, pose(wrists={R_WRIST: (-0.6 + 0.2 * i, -1.0)})) for i in range(11)
    ]
    assert score_hand_raised(fast, P).score < 0.6


def test_arms_crossed():
    score, side = score_arms_crossed(still(pose(wrists=CROSSED), 1), P)
    assert score >= 0.8 - 1e-9 and side == "both"
    one = {L_WRIST: CROSSED[L_WRIST]}
    assert score_arms_crossed(still(pose(wrists=one), 1), P).score < 0.6
    above = {L_WRIST: (-0.7, -0.5), R_WRIST: (0.7, -0.5)}
    assert score_arms_crossed(still(pose(wrists=above), 1), P).score < 0.6
    hidden = pose(wrists=CROSSED, hidden=(L_HIP,))
    assert score_arms_crossed(still(hidden, 1), P) == NONE
    assert score_arms_crossed([], P) == NONE


def test_scale_invariance():
    for rule, wrists in (
        (score_hand_raised, {R_WRIST: RAISED}),
        (score_arms_crossed, CROSSED),
    ):
        full = rule(still(pose(wrists=wrists)), P)
        half = rule(still(pose(scale=0.5, wrists=wrists)), P)
        assert full.side == half.side and full.side is not None
        assert half.score == pytest.approx(full.score, abs=0.01)


def test_bad_shape_raises():
    bad = [(0.0, np.zeros((16, 3)))]
    with pytest.raises(ValueError):
        score_hand_raised(bad, P)
    with pytest.raises(ValueError):
        score_arms_crossed(bad, P)
