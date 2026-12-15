import pytest

from edge.edge_sensor.fsm import Confirmation, FsmParams, GestureFsm, State


def run(fsm, seq, name="hand_raised", side="right", pending=False):
    cs = (fsm.update(t, {name: (s, side)}, pending=pending) for t, s in seq)
    return [c for c in cs if c]


def steps(t0, t1, score):
    return [(i / 10, score) for i in range(round(t0 * 10), round(t1 * 10) + 1)]


def test_hand_raised_one_confirmation():
    fsm = GestureFsm()
    got = run(fsm, steps(0.0, 0.7, 1.0))
    assert len(got) == 1 and fsm.state is State.CONFIRMED
    c = got[0]
    assert isinstance(c, Confirmation)
    assert (c.name, c.side, c.hold_ms, c.t_rule_met) == (
        "hand_raised",
        "right",
        700,
        0.0,
    )
    assert c.t == pytest.approx(0.7) and c.confidence == pytest.approx(1.0)
    assert run(fsm, [(0.8, 1.0)]) == [] and fsm.state is State.COOLDOWN


def test_held_five_seconds_once():
    fsm = GestureFsm()
    assert len(run(fsm, steps(0.0, 5.0, 1.0))) == 1


def test_release_after_cooldown_then_second():
    fsm = GestureFsm()
    seq = steps(0.0, 3.0, 1.0) + steps(3.1, 3.4, 0.0) + steps(3.5, 4.6, 1.0)
    assert len(run(fsm, seq)) == 2


def test_reraise_during_cooldown_no_second():
    fsm = GestureFsm()
    seq = steps(0.0, 1.0, 1.0) + steps(1.1, 1.5, 0.0) + steps(1.6, 5.0, 1.0)
    assert len(run(fsm, seq)) == 1


def test_arms_crossed_needs_pending():
    seq = steps(0.0, 1.5, 1.0)
    assert run(GestureFsm(), seq, "arms_crossed", "both", pending=False) == []
    got = run(GestureFsm(), seq, "arms_crossed", "both", pending=True)
    assert len(got) == 1 and got[0].side == "both"
    assert len(run(GestureFsm(), seq, "hand_raised", pending=False)) == 1


def test_one_lost_frame_still_confirms():
    seq = steps(0.0, 0.2, 1.0) + [(0.3, 0.0)] + steps(0.4, 1.0, 1.0)
    assert len(run(GestureFsm(), seq)) == 1


def test_three_zero_frames_go_idle():
    fsm = GestureFsm()
    run(fsm, steps(0.0, 0.3, 1.0))
    run(fsm, steps(0.4, 0.5, 0.0))
    assert fsm.state is not State.IDLE
    run(fsm, [(0.6, 0.0)])
    assert fsm.state is State.IDLE
    assert fsm.gesture is None


def test_between_leave_and_enter_keeps_state():
    fsm = GestureFsm(FsmParams(hold_hand_raised_s=10.0))
    fsm.update(0.0, {"hand_raised": (1.0, "right")})
    assert fsm.state is State.CANDIDATE
    for i in range(1, 6):
        fsm.update(i / 10, {"hand_raised": (0.7, "right")})
        assert fsm.state is State.CANDIDATE
    assert fsm.gesture == "hand_raised"
    fsm.update(0.6, {"hand_raised": (1.0, "right")})
    assert fsm.state is State.HOLDING
    for i in range(7, 12):
        fsm.update(i / 10, {"hand_raised": (0.7, "right")})
        assert fsm.state is State.HOLDING


def test_threshold_tolerance():
    for s in (0.8, 0.7999999999999999):
        fsm = GestureFsm()
        fsm.update(0.0, {"hand_raised": (s, "right")})
        assert fsm.state is State.CANDIDATE


def test_gesture_change_restarts_hold():
    fsm = GestureFsm()
    for t, _ in steps(0.0, 0.3, 1.0):
        fsm.update(t, {"hand_raised": (1.0, "right")})
    assert fsm.state is State.HOLDING
    fsm.update(0.4, {"hand_raised": (0.7, "right"), "wave": (0.9, "left")})
    assert fsm.state is State.CANDIDATE
    assert fsm.gesture == "wave"
    assert fsm.score == pytest.approx(0.9)
    got = run(fsm, steps(0.5, 2.0, 1.0), "wave", "left")
    assert len(got) == 1
    assert got[0].t_rule_met == pytest.approx(0.4)


def test_bad_name_and_time_raise():
    fsm = GestureFsm()
    with pytest.raises(ValueError):
        fsm.update(0.0, {"jump": (1.0, None)})
    fsm.update(0.1, {})
    with pytest.raises(ValueError):
        fsm.update(0.1, {})
    with pytest.raises(ValueError):
        fsm.update(0.05, {})
