"""Replay clips through score_all, GestureFsm, EventWriter and FrameLog (docs/specs/US-06.md, Behavior 1-7)."""

from __future__ import annotations

import csv
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from edge.edge_sensor.framelog import FrameLog
from edge.edge_sensor.fsm import FsmParams, GestureFsm
from edge.edge_sensor.gestures import GestureParams, score_all
from edge.edge_sensor.publisher import EventWriter, normalize_box
from shared.contract.contract import validate_gesture_confirmed
from tests.edge.fixtures.skeletons import make_clip

GP = GestureParams()
FP = FsmParams()
NOW = datetime(2026, 12, 12, 18, 20, 5, 412000, tzinfo=UTC)
BOX = normalize_box([200, 100, 440, 460], 640, 480)
FRAME_CLOCK = 1000.0  # fixed monotonic clock for latency_ms

# (clip kind, pending, expected gesture name or None, expected event lines)
CASES = [
    ("raise", True, "hand_raised", 1),
    ("wave", True, "wave", 1),
    ("cross", True, "arms_crossed", 1),
    ("raise_hold", True, "hand_raised", 1),
    ("stretch", False, None, 0),
    ("stretch", True, None, 0),
    ("drink", False, None, 0),
    ("drink", True, None, 0),
]


def _writer(path: Path) -> EventWriter:
    return EventWriter(
        path, node_id="edge-test", camera_id="cam-test", utc_now=lambda: NOW
    )


def replay_clip(
    clip: list[tuple[float, Any]], pending: bool, writer: EventWriter, frames_path: Path
) -> tuple[list[dict[str, Any]], list[int]]:
    """Run the US-06 call order per frame; return the written events and their frame indices."""
    fsm = GestureFsm(FP)
    log = FrameLog(frames_path, clock=lambda: FRAME_CLOCK)
    window: list[tuple[float, Any]] = []
    events: list[dict[str, Any]] = []
    confirm_frames: list[int] = []
    try:
        for i, (t, kpts) in enumerate(clip):
            window.append((t, kpts))
            window = [(wt, wk) for wt, wk in window if wt >= t - GP.wave_window_s]
            scores = score_all(window, GP)
            c = fsm.update(t, scores, pending)
            event = writer.write(c, BOX) if c is not None else None
            if event is not None:
                events.append(event)
                confirm_frames.append(i)
            log.write(t, scores, fsm, pending, c, event["event_id"] if event else None)
    finally:
        log.close()
    return events, confirm_frames


def _event_lines(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _frame_rows(path: Path) -> list[list[str]]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.reader(f))


@pytest.mark.parametrize(("kind", "pending", "expected_name", "expected_lines"), CASES)
def test_clip_writes_expected_event_lines_and_frame_rows(
    tmp_path: Path,
    kind: str,
    pending: bool,
    expected_name: str | None,
    expected_lines: int,
) -> None:
    events_path = tmp_path / "events.jsonl"
    frames_path = tmp_path / "frames.csv"
    clip = make_clip(kind)
    writer = _writer(events_path)
    try:
        events, confirm_frames = replay_clip(clip, pending, writer, frames_path)
    finally:
        writer.close()

    lines = _event_lines(events_path)
    assert len(lines) == expected_lines
    assert [line["gesture"]["name"] for line in lines] == (
        [expected_name] * expected_lines if expected_name else []
    )
    for line in lines:
        validate_gesture_confirmed(line)
    assert lines == events

    rows = _frame_rows(frames_path)
    header, body = rows[0], rows[1:]
    assert len(body) == len(clip)
    event_id_col = header.index("event_id")
    rows_with_id = [i for i, row in enumerate(body) if row[event_id_col]]
    assert rows_with_id == confirm_frames
    assert len(rows_with_id) == expected_lines
    if lines:
        assert body[rows_with_id[0]][event_id_col] == lines[0]["event_id"]
        assert body[rows_with_id[0]][header.index("latency_ms")] != ""


def test_two_clips_on_one_file_get_seq_1_then_2(tmp_path: Path) -> None:
    events_path = tmp_path / "events.jsonl"
    for index, (kind, expected_name) in enumerate(
        (("raise", "hand_raised"), ("wave", "wave"))
    ):
        writer = _writer(events_path)
        try:
            events, _ = replay_clip(
                make_clip(kind), True, writer, tmp_path / f"frames_{index}.csv"
            )
        finally:
            writer.close()
        assert [e["gesture"]["name"] for e in events] == [expected_name]

    lines = _event_lines(events_path)
    assert [line["source"]["seq"] for line in lines] == [1, 2]
    assert [line["gesture"]["name"] for line in lines] == ["hand_raised", "wave"]
    for line in lines:
        validate_gesture_confirmed(line)
