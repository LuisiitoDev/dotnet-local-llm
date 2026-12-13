"""Synthetic clips replayed through score_all and GestureFsm (docs/specs/US-04.md, Behavior 1-8)."""

import numpy as np
import pytest

from edge.edge_sensor.fsm import Confirmation, FsmParams, GestureFsm
from edge.edge_sensor.gestures import R_WRIST, Frame, GestureParams, score_all
from tests.edge.fixtures.skeletons import hide, make_clip

GP = GestureParams()
FP = FsmParams()
HOLD_S = {
    "wave": FP.hold_wave_s,
    "hand_raised": FP.hold_hand_raised_s,
    "arms_crossed": FP.hold_arms_crossed_s,
}
SCALES = (1.0, 0.5)

# (clip kind, pending, expected (name, side) or None for no confirmation)
CASES = [
    ("wave", False, ("wave", "right")),
    ("wave", True, ("wave", "right")),
    ("raise", False, ("hand_raised", "right")),
    ("raise", True, ("hand_raised", "right")),
    ("raise_hold", False, ("hand_raised", "right")),
    ("raise_hold", True, ("hand_raised", "right")),
    ("cross", True, ("arms_crossed", "both")),
    ("cross", False, None),
    ("stretch", False, None),
    ("stretch", True, None),
    ("drink", False, None),
    ("drink", True, None),
]


def replay(clip: list[tuple[float, np.ndarray]], pending: bool) -> list[Confirmation]:
    """Keep a window of wave_window_s, score it and feed the state machine one frame at a time."""
    fsm = GestureFsm(FP)
    window: list[Frame] = []
    confirmations: list[Confirmation] = []
    for t, kpts in clip:
        window.append((t, kpts))
        window = [(wt, wk) for wt, wk in window if wt >= t - GP.wave_window_s]
        confirmation = fsm.update(t, score_all(window, GP), pending)
        if confirmation is not None:
            confirmations.append(confirmation)
    return confirmations


@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize(("kind", "pending", "expected"), CASES)
def test_clip_confirms_expected_gesture_once(
    kind: str, pending: bool, expected: tuple[str, str] | None, scale: float
) -> None:
    confirmations = replay(make_clip(kind, scale=scale), pending)
    if expected is None:
        assert confirmations == []
        return
    assert [(c.name, c.side) for c in confirmations] == [expected]
    confirmation = confirmations[0]
    assert confirmation.t_rule_met < confirmation.t
    assert confirmation.hold_ms >= HOLD_S[confirmation.name] * 1000 - 1


@pytest.mark.parametrize("scale", SCALES)
def test_wave_with_right_wrist_hidden_never_confirms(scale: float) -> None:
    clip = hide(make_clip("wave", scale=scale), [R_WRIST])
    assert replay(clip, pending=False) == []
