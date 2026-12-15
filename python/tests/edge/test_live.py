from __future__ import annotations

import numpy as np
import pytest

from edge.edge_sensor.live import LiveParams, run_live


class FakeClock:
    """Returns n / 30 on the n-th call, so every call advances 1/30 s exactly."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self) -> float:
        self.calls += 1
        return self.calls / 30


class Recorder:
    def __init__(
        self, frames: list[np.ndarray | None], keys: dict[int, int] | None = None
    ) -> None:
        self._frames = iter(frames)
        self._keys = keys or {}
        self.submits: list[tuple[float, np.ndarray]] = []
        self.shown: list[np.ndarray] = []
        self.fps: list[float] = []

    def read_frame(self) -> np.ndarray | None:
        return next(self._frames, None)

    def submit(self, t: float, frame: np.ndarray) -> None:
        self.submits.append((t, frame))

    def latest(self) -> str | None:
        return f"result-{len(self.submits)}" if self.submits else None

    def show(self, frame: np.ndarray, result: str | None, fps: float) -> int:
        index = len(self.shown)
        self.shown.append(frame)
        self.fps.append(fps)
        return self._keys.get(index, 0)


def make_frames(n: int) -> list[np.ndarray | None]:
    return [np.full((2, 2, 3), i % 256, dtype=np.uint8) for i in range(n)]


def test_ten_frames_every_second_is_submitted() -> None:
    rec = Recorder(make_frames(10))
    stats = run_live(
        rec.read_frame,
        rec.submit,
        rec.latest,
        rec.show,
        LiveParams(infer_every=2),
        FakeClock(),
    )

    assert [int(f[0, 0, 0]) for _, f in rec.submits] == [0, 2, 4, 6, 8]
    times = [t for t, _ in rec.submits]
    assert times == sorted(times) and len(set(times)) == len(times)
    assert len(rec.shown) == 10
    assert stats.frames == 10
    assert stats.submitted == 5


def test_submitted_array_is_a_copy_not_the_shown_one() -> None:
    rec = Recorder(make_frames(3))
    run_live(
        rec.read_frame,
        rec.submit,
        rec.latest,
        rec.show,
        LiveParams(infer_every=1),
        FakeClock(),
    )

    _, submitted = rec.submits[0]
    shown = rec.shown[0]
    assert submitted is not shown
    assert not np.shares_memory(submitted, shown)


@pytest.mark.parametrize("key", [ord("q"), 27])
def test_quit_keys_stop_at_that_frame(key: int) -> None:
    rec = Recorder(make_frames(10), keys={3: key})
    stats = run_live(
        rec.read_frame, rec.submit, rec.latest, rec.show, LiveParams(), FakeClock()
    )

    assert len(rec.shown) == 4
    assert stats.frames == 4


def test_other_key_does_not_stop() -> None:
    rec = Recorder(make_frames(5), keys={1: ord("x")})
    stats = run_live(
        rec.read_frame, rec.submit, rec.latest, rec.show, LiveParams(), FakeClock()
    )

    assert stats.frames == 5


def test_max_seconds_stops_the_loop() -> None:
    rec = Recorder(make_frames(1000))
    stats = run_live(
        rec.read_frame,
        rec.submit,
        rec.latest,
        rec.show,
        LiveParams(),
        FakeClock(),
        max_seconds=0.45,
    )

    # clock: start = 1/30; frame k gets t = (k+2)/30; stop at the first t - start >= 0.45, i.e. 14/30 (k = 13).
    assert stats.frames == 14
    assert stats.seconds == pytest.approx(0.5)


def test_none_from_read_frame_stops_the_loop() -> None:
    rec = Recorder(make_frames(4))
    stats = run_live(
        rec.read_frame, rec.submit, rec.latest, rec.show, LiveParams(), FakeClock()
    )

    assert stats.frames == 4
    assert stats.submitted == 2


def test_display_fps_is_frames_over_seconds() -> None:
    rec = Recorder(make_frames(10))
    stats = run_live(
        rec.read_frame, rec.submit, rec.latest, rec.show, LiveParams(), FakeClock()
    )

    assert stats.display_fps == pytest.approx(stats.frames / stats.seconds)


def test_first_frame_fps_is_zero_and_later_frames_report_fps_so_far() -> None:
    rec = Recorder(make_frames(4))
    run_live(
        rec.read_frame, rec.submit, rec.latest, rec.show, LiveParams(), FakeClock()
    )

    assert rec.fps[0] == 0.0
    assert rec.fps[1] > 0.0


def test_empty_run_has_zero_display_fps() -> None:
    rec = Recorder([])
    stats = run_live(
        rec.read_frame, rec.submit, rec.latest, rec.show, LiveParams(), FakeClock()
    )

    assert stats.frames == 0
    assert stats.display_fps == 0.0
