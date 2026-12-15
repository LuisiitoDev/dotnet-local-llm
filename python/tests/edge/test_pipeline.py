"""Pipeline step with a fake backend (docs/specs/US-05.md, Test plan)."""

from typing import ClassVar

import numpy as np
import pytest

from edge.edge_sensor.fsm import Confirmation, State
from edge.edge_sensor.gestures import GESTURES, R_WRIST
from edge.edge_sensor.pipeline import Pipeline, Tick
from tests.edge.fixtures.skeletons import hide, make_clip

FRAME = np.zeros((480, 640, 3), np.uint8)
META = (1.0, 0, 0)


class FakeBackend:
    name = "fake"
    providers: ClassVar[list[str]] = []

    def __init__(self) -> None:
        self.kpts: np.ndarray | None = None
        self.conf = 0.9

    def infer(self, frame: np.ndarray) -> tuple[np.ndarray, tuple[float, int, int]]:
        out = np.zeros((1, 56, 1), np.float32)
        out[0, :5, 0] = (320, 240, 200, 400, self.conf)
        if self.kpts is not None:
            out[0, 5:, 0] = self.kpts.reshape(-1)
        return out, META


def run(
    kind: str, pending: bool, hidden: list[int] | None = None
) -> tuple[list[Tick], Pipeline]:
    clip = make_clip(kind)
    if hidden:
        clip = hide(clip, hidden)
    backend = FakeBackend()
    pipeline = Pipeline(backend)
    ticks = []
    for t, kpts in clip:
        backend.kpts = kpts
        ticks.append(pipeline.step(t, FRAME, pending))
    return ticks, pipeline


def confirmations(ticks: list[Tick]) -> list[Confirmation]:
    return [tick.confirmation for tick in ticks if tick.confirmation is not None]


def test_raise_clip_confirms_hand_raised_once() -> None:
    ticks, _ = run("raise", pending=False)
    assert [c.name for c in confirmations(ticks)] == ["hand_raised"]


def test_cross_clip_without_pending_never_confirms() -> None:
    ticks, _ = run("cross", pending=False)
    assert confirmations(ticks) == []
    assert max(t.scores["arms_crossed"].score for t in ticks) >= 0.8 - 1e-9


def test_hidden_wrist_stays_nan() -> None:
    ticks, _ = run("wave", pending=False, hidden=[R_WRIST])
    assert all(t.kpts is not None and np.isnan(t.kpts[R_WRIST, 0]) for t in ticks)


def test_no_detection_gives_idle_and_survives_gap() -> None:
    backend = FakeBackend()
    pipeline = Pipeline(backend)
    backend.conf = 0.1
    tick = pipeline.step(0.0, FRAME)
    assert tick.kpts is None and tick.box is None
    assert all(tick.scores[name].score == 0.0 for name in GESTURES)
    assert tick.state == State.IDLE and tick.gesture is None
    backend.conf = 0.9
    backend.kpts = make_clip("raise")[0][1]
    assert pipeline.step(0.1, FRAME).kpts is not None
    backend.conf = 0.1
    tick = pipeline.step(1.1, FRAME)
    assert tick.kpts is None and tick.state == State.IDLE


def test_box_and_frame_wh_match() -> None:
    backend = FakeBackend()
    backend.kpts = make_clip("raise")[0][1]
    tick = Pipeline(backend).step(0.0, FRAME)
    assert tick.box == (220.0, 40.0, 420.0, 440.0)
    assert tick.frame_wh == (640, 480)


def test_non_increasing_t_raises() -> None:
    pipeline = Pipeline(FakeBackend())
    pipeline.step(1.0, FRAME)
    with pytest.raises(ValueError):
        pipeline.step(1.0, FRAME)


def test_fsm_property_is_read_only() -> None:
    pipeline = Pipeline(FakeBackend())
    with pytest.raises(AttributeError):
        pipeline.fsm = pipeline.fsm  # type: ignore[misc]
