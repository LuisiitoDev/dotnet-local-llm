from pathlib import Path

from edge.edge_sensor.framelog import FrameLog
from edge.edge_sensor.fsm import Confirmation, GestureFsm

HEADER = (
    "t,wave,hand_raised,arms_crossed,state,gesture,score,pending,event_id,latency_ms"
)
CLOCK_NOW = 1.7


def _frames(n: int) -> list[float]:
    return [i / 10 for i in range(n)]


def _run(log: FrameLog, n: int, score: float = 0.9) -> list[Confirmation | None]:
    """Replay n frames of a held wave at 10 FPS through a real GestureFsm."""
    fsm = GestureFsm()
    confirmations: list[Confirmation | None] = []
    for t in _frames(n):
        scores = {"wave": (score, "right")}
        c = fsm.update(t, scores, pending=False)
        confirmations.append(c)
        log.write(t, scores, fsm, False, c, "evt-1" if c else None)
    return confirmations


def _rows(path: Path) -> list[list[str]]:
    lines = path.read_text(encoding="utf-8").split("\n")
    assert lines[-1] == ""
    return [line.split(",") for line in lines[:-1]]


def test_header_and_one_row_per_write(tmp_path: Path) -> None:
    path = tmp_path / "frames.csv"
    log = FrameLog(path, clock=lambda: CLOCK_NOW)
    _run(log, 20)
    log.close()
    rows = _rows(path)
    assert ",".join(rows[0]) == HEADER
    assert len(rows) == 1 + 20


def test_confirmation_row_has_event_and_latency(tmp_path: Path) -> None:
    path = tmp_path / "frames.csv"
    log = FrameLog(path, clock=lambda: CLOCK_NOW)
    confirmations = _run(log, 20)
    log.close()
    confirmed = [c for c in confirmations if c is not None]
    assert len(confirmed) == 1
    rows = _rows(path)[1:]
    index = confirmations.index(confirmed[0])
    expected_latency = str(round((CLOCK_NOW - confirmed[0].t_rule_met) * 1000))
    assert rows[index][8] == "evt-1"
    assert rows[index][9] == expected_latency == "1700"
    for i, row in enumerate(rows):
        if i != index:
            assert row[8] == ""
            assert row[9] == ""


def test_row_format_and_fields(tmp_path: Path) -> None:
    path = tmp_path / "frames.csv"
    log = FrameLog(path)
    fsm = GestureFsm()
    scores = {"wave": (0.912345, "left")}
    fsm.update(0.0, scores, pending=True)
    log.write(0.0, scores, fsm, True)
    log.close()
    row = _rows(path)[1]
    assert row[0] == "0.000000"
    assert row[1:4] == ["0.912", "0.000", "0.000"]
    assert row[4] == "CANDIDATE"
    assert row[5] == "wave"
    assert row[6] == "0.912"
    assert row[7] == "1"
    assert row[8] == ""
    assert row[9] == ""


def test_empty_gesture_and_missing_score_logs_zero(tmp_path: Path) -> None:
    path = tmp_path / "frames.csv"
    log = FrameLog(path)
    fsm = GestureFsm()
    scores = {"hand_raised": (0.1, None)}
    fsm.update(0.0, scores, pending=False)
    log.write(0.0, scores, fsm, False)
    log.close()
    row = _rows(path)[1]
    assert row[1:4] == ["0.000", "0.100", "0.000"]
    assert row[4] == "IDLE"
    assert row[5] == ""
    assert row[6] == "0.000"
    assert row[7] == "0"


def test_reopen_does_not_repeat_header(tmp_path: Path) -> None:
    path = tmp_path / "frames.csv"
    log = FrameLog(path)
    _run(log, 3)
    log.close()
    log = FrameLog(path)
    _run(log, 2)
    log.close()
    rows = _rows(path)
    assert sum(1 for r in rows if ",".join(r) == HEADER) == 1
    assert len(rows) == 1 + 5


def test_missing_folder_is_created_and_no_cr(tmp_path: Path) -> None:
    path = tmp_path / "logs" / "nested" / "frames.csv"
    log = FrameLog(path)
    _run(log, 5)
    log.close()
    data = path.read_bytes()
    assert path.exists()
    assert b"\r" not in data
    assert data.startswith(HEADER.encode() + b"\n")
