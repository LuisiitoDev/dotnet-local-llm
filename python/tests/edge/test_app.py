import csv
import itertools
import json
from typing import ClassVar

import cv2
import numpy as np
import pytest

from edge.edge_sensor import app
from edge.edge_sensor.framelog import FrameLog
from edge.edge_sensor.fsm import Confirmation, FsmParams, GestureFsm, State
from edge.edge_sensor.live import LiveParams, LiveStats, run_live
from edge.edge_sensor.pipeline import Pipeline, Tick
from edge.edge_sensor.publisher import EventWriter, normalize_box
from shared.contract.contract import validate_gesture_confirmed
from tests.edge.fixtures.skeletons import make_clip

FRAME_W, FRAME_H = 640, 480
BOX = normalize_box([200, 100, 440, 460], FRAME_W, FRAME_H)


class ClipBackend:
    """Fake detector: the frame's pixel (0, 0, 0) is its index into `kpts_by_index`."""

    name = "fake"
    providers: ClassVar[list[str]] = []

    def __init__(self, kpts_by_index: list[np.ndarray | None]) -> None:
        self._kpts = kpts_by_index

    def infer(self, frame: np.ndarray) -> tuple[np.ndarray, tuple[float, int, int]]:
        out = np.zeros((1, 56, 1), np.float32)
        kpts = self._kpts[int(frame[0, 0, 0])]
        if kpts is not None:
            out[0, :5, 0] = (320, 240, 200, 400, 0.9)
            out[0, 5:, 0] = kpts.reshape(-1)
        return out, (1.0, 0, 0)


def _indexed_frames(n: int) -> list[np.ndarray]:
    frames = []
    for i in range(n):
        frame = np.zeros((FRAME_H, FRAME_W, 3), np.uint8)
        frame[0, 0, 0] = i
        frames.append(frame)
    return frames


def _run_sync(process, frames: list[np.ndarray]) -> None:
    """run_live with synchronous submit; fake clock advances 0.1 s per call (10 FPS)."""
    results: list[Tick] = []
    pending_frames = iter(frames)
    ticks = itertools.count()

    def submit(t: float, frame: np.ndarray) -> None:
        results.append(process(t, frame))

    run_live(
        lambda: next(pending_frames, None),
        submit,
        lambda: results[-1] if results else None,
        lambda _frame, _tick, _fps: 0,
        LiveParams(infer_every=1),
        clock=lambda: next(ticks) * 0.1,
    )


@pytest.fixture(autouse=True)
def no_camera(monkeypatch):
    def fail(*_a, **_k):
        pytest.fail("camera must not be opened")

    monkeypatch.setattr(cv2, "VideoCapture", fail)


def test_missing_model_returns_2(tmp_path, capsys):
    code = app.main(["--model", str(tmp_path / "nope.mlpackage")])
    assert code == 2
    assert capsys.readouterr().err.count("\n") == 1


def test_unknown_backend_returns_2(monkeypatch, tmp_path, capsys):
    def boom(name, model):
        raise ValueError("Unknown backend")

    monkeypatch.setattr(app, "make_backend", boom)
    assert app.main(["--model", str(tmp_path)]) == 2
    assert "Unknown backend" in capsys.readouterr().err


def test_bad_config_returns_2(tmp_path, capsys):
    bad = tmp_path / "bad.yaml"
    bad.write_text("live:\n  nope: 1\n", encoding="utf-8")
    assert app.main(["--config", str(bad)]) == 2
    assert "live.nope" in capsys.readouterr().err


def test_summarize_values():
    stats = LiveStats(frames=100, submitted=50, seconds=3.34, display_fps=29.94)
    out = app.summarize(
        stats, [10.0, 20.0, 30.0, 40.0, 50.0], 3, "mlpackage-ane", (1280, 720, 29.97)
    )
    assert out == {
        "backend": "mlpackage-ane",
        "camera": {"width": 1280, "height": 720, "fps": 30.0},
        "frames": 100,
        "seconds": 3.3,
        "display_fps": 29.9,
        "inferences": 5,
        "dropped": 3,
        "step_ms_p50": 30.0,
        "step_ms_p95": 48.0,
    }
    json.dumps(out)


def test_summarize_empty():
    out = app.summarize(LiveStats(0, 0, 0.0, 0.0), [], 0, "x", (0, 0, 0.0))
    assert out["step_ms_p50"] == 0.0
    assert out["step_ms_p95"] == 0.0
    assert out["inferences"] == 0


def test_wired_process_writes_one_event_and_one_row_per_step(tmp_path):
    clip = make_clip("raise")
    backend = ClipBackend([kpts for _t, kpts in clip])
    events_path = tmp_path / "events.jsonl"
    frames_path = tmp_path / "frames.csv"
    events = EventWriter(events_path, "mac-mini-m1", "cam0")
    framelog = FrameLog(frames_path)
    try:
        process = app.make_process(Pipeline(backend), events, framelog)
        _run_sync(process, _indexed_frames(len(clip)))
    finally:
        events.close()
        framelog.close()

    lines = [json.loads(line) for line in events_path.read_text("utf-8").splitlines()]
    assert len(lines) == 1
    validate_gesture_confirmed(lines[0])
    assert lines[0]["gesture"]["name"] == "hand_raised"

    with open(frames_path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    header, body = rows[0], rows[1:]
    assert len(body) == len(clip)
    event_col = header.index("event_id")
    confirming = [row for row in body if row[event_col]]
    assert [row[event_col] for row in confirming] == [lines[0]["event_id"]]
    assert confirming[0][header.index("latency_ms")] != ""


class _FixedTickPipeline:
    """Returns scripted ticks; process only calls step() and reads fsm."""

    def __init__(self, ticks: list[Tick]) -> None:
        self._ticks = iter(ticks)
        self.fsm = GestureFsm(FsmParams())

    def step(self, t, frame, pending=False):
        return next(self._ticks)


def _tick(t: float, box, confirmation=None) -> Tick:
    return Tick(
        t=t,
        kpts=None,
        box=box,
        frame_wh=(FRAME_W, FRAME_H),
        scores={},
        state=State.IDLE,
        gesture=None,
        score=0.0,
        confirmation=confirmation,
    )


def test_confirmation_without_box_uses_last_box(tmp_path):
    box = (200.0, 100.0, 440.0, 460.0)
    conf = Confirmation(
        name="hand_raised",
        side="right",
        confidence=0.9,
        hold_ms=500,
        t=0.3,
        t_rule_met=0.1,
    )
    pipeline = _FixedTickPipeline(
        [_tick(0.1, box), _tick(0.2, None), _tick(0.3, None, conf)]
    )
    events = EventWriter(tmp_path / "events.jsonl", "mac-mini-m1", "cam0")
    try:
        process = app.make_process(pipeline, events, None)
        for i in range(3):
            process(0.1 * (i + 1), np.zeros((FRAME_H, FRAME_W, 3), np.uint8))
    finally:
        events.close()
    (line,) = [
        json.loads(s)
        for s in (tmp_path / "events.jsonl").read_text("utf-8").splitlines()
    ]
    bbox = line["person_bbox"]
    assert bbox["x"] == pytest.approx(BOX[0], abs=1e-4)
    assert bbox["y"] == pytest.approx(BOX[1], abs=1e-4)
    assert bbox["w"] == pytest.approx(BOX[2], abs=1e-4)
    assert bbox["h"] == pytest.approx(BOX[3], abs=1e-4)


def test_without_flags_no_writer_is_created_and_run_succeeds(monkeypatch):
    def fake_cap(*_a, **_k):
        return FakeCap(frames=3)

    def no_writer(*_a, **_k):
        pytest.fail("no writer without --events / --framelog")

    monkeypatch.setattr(cv2, "VideoCapture", fake_cap)
    monkeypatch.setattr(app, "EventWriter", no_writer)
    monkeypatch.setattr(app, "FrameLog", no_writer)
    monkeypatch.setattr(app, "make_backend", lambda _n, _m: ClipBackend([None] * 3))
    monkeypatch.setattr(cv2, "imshow", lambda *_a: None)
    monkeypatch.setattr(cv2, "waitKey", lambda *_a: 0)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    assert app.main([]) == 0


def test_unwritable_events_path_returns_2(tmp_path, capsys):
    blocker = tmp_path / "blocker"
    blocker.write_text("a file, not a folder", encoding="utf-8")
    assert app.main(["--events", str(blocker / "events.jsonl")]) == 2
    assert capsys.readouterr().err.count("\n") == 1


class FakeCap:
    def __init__(self, frames: int) -> None:
        self._left = frames

    def isOpened(self) -> bool:
        return True

    def set(self, *_a) -> bool:
        return True

    def get(self, prop) -> float:
        return {
            cv2.CAP_PROP_FRAME_WIDTH: FRAME_W,
            cv2.CAP_PROP_FRAME_HEIGHT: FRAME_H,
            cv2.CAP_PROP_FPS: 30.0,
        }[prop]

    def read(self):
        if self._left <= 0:
            return False, None
        self._left -= 1
        return True, np.zeros((FRAME_H, FRAME_W, 3), np.uint8)

    def release(self) -> None:
        pass


def test_toggle_pending_flips_on_p_only():
    assert app.toggle_pending(False, ord("p")) is True
    assert app.toggle_pending(True, ord("p")) is False
    for key in (ord("q"), 27, -1, 255):
        assert app.toggle_pending(True, key) is True
        assert app.toggle_pending(False, key) is False


class _RecordingPipeline:
    """Records the `pending` argument of each step; returns no-box ticks."""

    def __init__(self) -> None:
        self.fsm = GestureFsm(FsmParams())
        self.seen: list[bool] = []

    def step(self, t, frame, pending=False):
        self.seen.append(pending)
        return _tick(t, None)


def test_process_passes_pending_to_step_and_frame_log(tmp_path):
    pipeline = _RecordingPipeline()
    flag = app.DebugPending()
    frames_path = tmp_path / "frames.csv"
    framelog = FrameLog(frames_path)
    frame = np.zeros((FRAME_H, FRAME_W, 3), np.uint8)
    try:
        process = app.make_process(pipeline, None, framelog, flag)
        process(0.1, frame)
        flag.on = app.toggle_pending(flag.on, ord("p"))
        process(0.2, frame)
    finally:
        framelog.close()

    assert pipeline.seen == [False, True]
    with open(frames_path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [row["pending"] for row in rows] == ["0", "1"]
