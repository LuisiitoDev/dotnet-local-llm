import math

import numpy as np
import pytest

from edge.edge_sensor.gestures import (
    GESTURES,
    L_SHOULDER,
    L_WRIST,
    NOSE,
    R_SHOULDER,
    R_WRIST,
    GestureParams,
    GestureScore,
    score_all,
    score_wave,
)

P = GestureParams()
NONE = GestureScore(0.0, None)
EPS = 1e-9
FPS = 10.0
WAVE_HZ = 1.5
# Image centre of the shoulder midpoint; the shoulders sit at +-0.5 sw on this line.
CX, CY = 320.0, 240.0


def frame(t, sw, wrist_x_sw, wrist_y_sw=-0.5, wrist=R_WRIST):
    """One frame. wrist_x_sw is relative to the shoulder midpoint, in shoulder widths."""
    kpts = np.full((17, 3), np.nan)
    kpts[:, 2] = 0.0
    kpts[NOSE] = (CX, CY - 0.6 * sw, 0.9)
    kpts[L_SHOULDER] = (CX + 0.5 * sw, CY, 0.9)
    kpts[R_SHOULDER] = (CX - 0.5 * sw, CY, 0.9)
    kpts[L_WRIST] = (CX + 0.6 * sw, CY + 1.2 * sw, 0.9)
    kpts[R_WRIST] = (CX - 0.6 * sw, CY + 1.2 * sw, 0.9)
    kpts[wrist] = (CX + wrist_x_sw * sw, CY + wrist_y_sw * sw, 0.9)
    return (t, kpts)


def wave_window(sw=200.0, amp=0.3, wrist=R_WRIST, n=16):
    """n frames at 10 FPS (t = 0 .. 1.5 s) of a sine at 1.5 Hz, amplitude amp sw, above the shoulder."""
    out = []
    for i in range(n):
        t = i / FPS
        x = amp * math.sin(2 * math.pi * WAVE_HZ * t)
        out.append(frame(t, sw, x, wrist=wrist))
    return out


def test_wave_1_5_hz_0_3_sw_scores_at_least_0_8_right():
    score = score_wave(wave_window(), P)
    assert score.score >= 0.8 - EPS
    assert score.side == "right"


def test_wave_with_0_1_sw_amplitude_swings_0_2_sw_scores_under_0_6():
    score = score_wave(wave_window(amp=0.1), P)
    assert score.score < 0.6


def test_exactly_two_direction_changes_scores_under_0_8():
    xs = [0.0, 0.4, 0.0, 0.4]  # up, down, up: two changes of 0.4 sw
    window = [frame(i / FPS, 200.0, x) for i, x in enumerate(xs)]
    score = score_wave(window, P)
    assert score.score < 0.8 - EPS
    assert score.score > 0.0


def test_wrist_below_shoulder_in_current_frame_scores_zero():
    window = wave_window()
    t = window[-1][0]
    window[-1] = frame(t, 200.0, 0.0, wrist_y_sw=0.5)
    assert score_wave(window, P) == NONE


def test_empty_window_scores_zero():
    assert score_wave([], P) == NONE


def test_bad_shape_raises():
    with pytest.raises(ValueError):
        score_wave([(0.0, np.zeros((16, 3)))], P)


@pytest.mark.parametrize("sw", [200.0, 100.0])
def test_wave_score_is_scale_invariant(sw):
    ref = score_wave(wave_window(sw=200.0), P)
    got = score_wave(wave_window(sw=sw), P)
    assert got.side == ref.side == "right"
    assert got.score == pytest.approx(ref.score, abs=0.01)


def test_left_wrist_wave_reports_left():
    score = score_wave(wave_window(wrist=L_WRIST), P)
    assert score.score >= 0.8 - EPS
    assert score.side == "left"


def test_tie_between_wrists_reports_right():
    window = []
    for i in range(16):
        t = i / FPS
        x = 0.3 * math.sin(2 * math.pi * WAVE_HZ * t)
        kpts = frame(t, 200.0, x)[1]
        kpts[L_WRIST] = (CX + 0.6 * 200.0 + x * 200.0, CY - 0.5 * 200.0, 0.9)
        window.append((t, kpts))
    score = score_wave(window, P)
    assert score.score >= 0.8 - EPS
    assert score.side == "right"


def test_score_all_returns_gestures_in_order():
    scores = score_all(wave_window(), P)
    assert list(scores) == list(GESTURES)
    assert all(isinstance(s, GestureScore) for s in scores.values())
    assert scores["wave"].side == "right"
