import csv
import json
from pathlib import Path

import pytest

from bench import gate_report as gr

HEADER = [
    "t",
    "wave",
    "hand_raised",
    "arms_crossed",
    "state",
    "gesture",
    "score",
    "pending",
    "event_id",
    "latency_ms",
]


def row(t, state="IDLE", gesture="", pending=0, eid="", lat="", scores=(0.0, 0.0, 0.0)):
    return [
        f"{t:.6f}",
        *(f"{s:.3f}" for s in scores),
        state,
        gesture,
        "0.000",
        pending,
        eid,
        lat,
    ]


def write(tmp_path, gestures, lats=None, seconds=100.0):
    """Events + frames at 10 FPS; one event per entry of `gestures`."""
    lats = lats or [1550] * len(gestures)
    frames = [row(i / 10) for i in range(int(seconds * 10) + 1)]
    events = []
    for i, (g, lat) in enumerate(zip(gestures, lats, strict=True)):
        eid = f"id-{i}"
        events.append(json.dumps({"event_id": eid, "gesture": {"name": g}}))
        frames[10 + i] = row((10 + i) / 10, "CONFIRMED", g, 0, eid, lat)
    ev = tmp_path / "events.jsonl"
    fr = tmp_path / "frames.csv"
    ev.write_text("\n".join(events) + ("\n" if events else ""), encoding="utf-8")
    with fr.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(HEADER)
        w.writerows(frames)
    return ev, fr


def test_load_happy_path(tmp_path):
    ev, fr = write(tmp_path, ["wave", "hand_raised"], lats=[1550, 1600])

    events = gr.load_jsonl(ev)
    frames = gr.load_frames(fr)

    assert [e["gesture"]["name"] for e in events] == ["wave", "hand_raised"]
    assert len(frames) == 1001
    assert frames[0] == {
        "t": 0.0,
        "wave": 0.0,
        "hand_raised": 0.0,
        "arms_crossed": 0.0,
        "state": "IDLE",
        "gesture": None,
        "score": 0.0,
        "pending": False,
        "event_id": None,
        "latency_ms": None,
    }
    assert frames[10]["event_id"] == "id-0"
    assert frames[10]["gesture"] == "wave"
    assert frames[10]["latency_ms"] == 1550.0
    assert frames[11]["latency_ms"] == 1600.0


def bad(tmp_path, case):
    ev, fr = write(tmp_path, ["wave"] * 2)
    lines = fr.read_text(encoding="utf-8").splitlines()
    if case == "json":
        ev.write_text(ev.read_text(encoding="utf-8") + "{oops\n", encoding="utf-8")
        return ev, fr, "events.jsonl", 3
    if case == "no_gesture":
        ev.write_text('{"event_id": "x"}\n', encoding="utf-8")
        return ev, fr, "events.jsonl", 1
    if case == "no_event_id":
        ev.write_text('{"gesture": {"name": "wave"}}\n', encoding="utf-8")
        return ev, fr, "events.jsonl", 1
    if case == "missing_t":
        lines[0] = lines[0].replace("t,", "x,", 1)
        fr.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return ev, fr, "frames.csv", 1
    if case == "score":
        lines[2] = lines[2].replace("0.000", "abc", 1)
        fr.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return ev, fr, "frames.csv", 3
    if case == "pending":
        lines[3] = lines[3].replace(",0,,", ",2,,")
        fr.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return ev, fr, "frames.csv", 4
    if case == "latency":
        lines[11] = lines[11].rsplit(",", 1)[0] + ","
        fr.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return ev, fr, "frames.csv", 12
    if case == "no_rows":
        fr.write_text(lines[0] + "\n", encoding="utf-8")
        return ev, fr, "frames.csv", 1
    return ev, tmp_path / "gone.csv", "gone.csv", 0


@pytest.mark.parametrize(
    "case",
    [
        "json",
        "no_gesture",
        "no_event_id",
        "missing_t",
        "score",
        "pending",
        "latency",
        "no_rows",
    ],
)
def test_input_errors_raise_with_file_and_line(tmp_path, case):
    ev, fr, name, line = bad(tmp_path, case)
    loader = gr.load_jsonl if name.endswith(".jsonl") else gr.load_frames
    path = ev if name.endswith(".jsonl") else fr

    with pytest.raises(gr.ReportInputError) as info:
        loader(path)

    assert info.value.line == line
    assert info.value.path.name == name
    assert str(info.value).startswith(f"{path}:{line}: ")


@pytest.mark.parametrize("loader_name", ["load_jsonl", "load_frames"])
def test_missing_file_raises_line_zero(tmp_path, loader_name):
    loader = getattr(gr, loader_name)
    missing = Path(tmp_path / "none.file")

    with pytest.raises(gr.ReportInputError) as info:
        loader(missing)

    assert info.value.line == 0
    assert info.value.path.name == "none.file"
