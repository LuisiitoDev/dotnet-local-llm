import json
import logging
import uuid
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

from edge.edge_sensor.fsm import Confirmation
from edge.edge_sensor.publisher import EventWriter, normalize_box
from shared.contract.contract import validate_gesture_confirmed

NOW = datetime(2026, 12, 12, 18, 20, 5, 412000, tzinfo=UTC)
BBOX = (0.23, 0.14, 0.24, 0.83)
CONF = Confirmation(
    name="wave", side="right", confidence=0.9, hold_ms=1500, t=2.0, t_rule_met=0.5
)


def _fixed_now() -> datetime:
    return NOW


def _ids() -> Callable[[], str]:
    ids = (str(uuid.uuid4()) for _ in range(100))
    return lambda: next(ids)


def _writer(path: Path) -> EventWriter:
    return EventWriter(path, "mac-mini-m1", "cam0", utc_now=_fixed_now, new_id=_ids())


def _lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def test_three_writes_give_seq_1_2_3_and_valid_lines(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    w = _writer(path)
    events = [w.write(CONF, BBOX) for _ in range(3)]
    w.close()

    lines = _lines(path)
    assert len(lines) == 3
    assert [e["source"]["seq"] for e in events] == [1, 2, 3]
    ids = {e["event_id"] for e in events}
    assert len(ids) == 3
    for line in lines:
        validate_gesture_confirmed(json.loads(line))
    assert json.loads(lines[0])["occurred_at"] == "2026-12-12T18:20:05.412Z"


def test_restart_continues_seq_and_warns_once_for_broken_line(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "events.jsonl"
    w = _writer(path)
    for _ in range(7):
        w.write(CONF, BBOX)
    w.close()
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write('{"source": {"seq": 9\n')  # broken last line, newline terminated

    caplog.set_level(logging.WARNING, logger="edge.edge_sensor.publisher")
    w2 = _writer(path)
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 1
    event = w2.write(CONF, BBOX)
    w2.close()

    assert event["source"]["seq"] == 8
    assert len(_lines(path)) == 9
    validate_gesture_confirmed(json.loads(_lines(path)[-1]))


def test_broken_last_line_without_newline_is_not_merged(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    w = _writer(path)
    w.write(CONF, BBOX)
    w.close()
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write('{"broken')  # no trailing newline

    w2 = _writer(path)
    event = w2.write(CONF, BBOX)
    w2.close()

    assert event["source"]["seq"] == 2
    lines = _lines(path)
    assert lines[1] == '{"broken'
    validate_gesture_confirmed(json.loads(lines[2]))


def test_side_none_raises_leaves_file_unchanged_and_keeps_seq(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    w = _writer(path)
    w.write(CONF, BBOX)
    before = path.read_bytes()

    with pytest.raises(ValueError, match="gesture.side"):
        w.write(replace(CONF, side=None), BBOX)
    assert path.read_bytes() == before

    event = w.write(CONF, BBOX)
    w.close()
    assert event["source"]["seq"] == 2


def test_missing_folder_is_created_and_file_has_lf_only(tmp_path: Path) -> None:
    path = tmp_path / "logs" / "nested" / "events.jsonl"
    w = _writer(path)
    w.write(CONF, BBOX)
    w.close()

    assert path.exists()
    data = path.read_bytes()
    assert b"\r" not in data
    assert data.endswith(b"\n")


def test_normalize_box_returns_xywh_and_clamps() -> None:
    assert normalize_box([200, 100, 440, 460], 640, 480) == pytest.approx(
        (200 / 640, 100 / 480, 240 / 640, 360 / 480)
    )
    x, y, w, h = normalize_box([-50, -10, 700, 600], 640, 480)
    assert (x, y, w, h) == (0.0, 0.0, 1.0, 1.0)
    for v in (x, y, w, h):
        assert 0.0 <= v <= 1.0


@pytest.mark.parametrize(
    ("box", "w", "h"),
    [
        ([0, 0, 10, 10], 0, 480),
        ([0, 0, 10, 10], 640, -1),
        ([50, 0, 10, 10], 640, 480),
        ([0, 50, 10, 10], 640, 480),
    ],
)
def test_normalize_box_rejects_bad_frame_or_inverted_box(
    box: list[int], w: int, h: int
) -> None:
    with pytest.raises(ValueError):
        normalize_box(box, w, h)
