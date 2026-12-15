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


def write(tmp_path, gestures, lats=None, seconds=100.0, rows=None):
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
        w.writerows(rows if rows is not None else frames)
    return ev, fr


def run(session, ev, fr, *extra):
    return gr.main(
        ["--session", session, "--events", str(ev), "--frames", str(fr), *extra]
    )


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


def result(session, ev, fr, gesture=None, attempts=20):
    return gr.evaluate(
        session,
        gesture,
        gr.load_jsonl(ev),
        gr.load_frames(fr),
        attempts,
        19,
        600.0,
        1700.0,
    )


def test_wave_pass(tmp_path):
    ev, fr = write(tmp_path, ["wave"] * 20)
    r = result("wave", ev, fr)
    assert r.verdict == "PASS" and r.events["wave"] == 20 and r.p95_ms == 1550
    assert abs(r.fps - 10.0) < 0.01 and r.duration_s == pytest.approx(100.0)


@pytest.mark.parametrize(
    ("gestures", "reason"),
    [
        (["wave"] * 18, "18 events"),
        (["wave"] * 21, "double events"),
        (["wave"] * 19 + ["hand_raised"], "other gestures"),
    ],
)
def test_wave_count_fail(tmp_path, gestures, reason):
    ev, fr = write(tmp_path, gestures)
    r = result("wave", ev, fr)
    assert r.verdict == "FAIL" and any(reason in x for x in r.reasons)


def test_idle_pass_and_fail_cases(tmp_path):
    ev, fr = write(tmp_path, [], seconds=601)
    assert result("idle", ev, fr).verdict == "PASS"
    ev, fr = write(tmp_path, ["wave"], seconds=601)
    assert result("idle", ev, fr).verdict == "FAIL"
    ev, fr = write(tmp_path, [], seconds=601)
    lines = fr.read_text(encoding="utf-8").splitlines()
    lines[5] = lines[5].replace(",0,,", ",1,,")
    fr.write_text("\n".join(lines) + "\n", encoding="utf-8")
    r = result("idle", ev, fr)
    assert r.verdict == "FAIL" and r.reasons[0].startswith("invalid:")
    ev, fr = write(tmp_path, [], seconds=599)
    r = result("idle", ev, fr)
    assert r.verdict == "FAIL" and r.reasons[0].startswith("invalid:")


@pytest.mark.parametrize(("n", "verdict"), [(5, "PASS"), (6, "FAIL"), (4, "FAIL")])
def test_hold(tmp_path, n, verdict):
    ev, fr = write(tmp_path, ["hand_raised"] * n)
    assert result("hold", ev, fr, "hand_raised", attempts=5).verdict == verdict


@pytest.mark.parametrize(
    ("slow", "p95", "verdict"), [(1, 1500, "PASS"), (2, 2500, "FAIL")]
)
def test_p95_nearest_rank(tmp_path, slow, p95, verdict):
    lats = [1500] * (20 - slow) + [2500] * slow
    ev, fr = write(tmp_path, ["wave"] * 20, lats=lats)
    r = result("wave", ev, fr)
    assert r.p95_ms == p95 and r.p50_ms == 1500 and r.verdict == verdict


def test_no_latency_is_fail(tmp_path):
    ev, fr = write(tmp_path, [])
    r = result("wave", ev, fr)
    assert r.p95_ms is None and r.verdict == "FAIL" and "no latency" in r.reasons


def test_files_disagree(tmp_path):
    ev, fr = write(tmp_path, ["wave"] * 20)
    with ev.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"event_id": "extra", "gesture": {"name": "wave"}}) + "\n")
    assert "files disagree: extra" in result("wave", ev, fr).reasons
    ev, fr = write(tmp_path, ["wave"] * 20)
    ev.write_text("\n".join(ev.read_text(encoding="utf-8").splitlines()[1:]) + "\n")
    assert "files disagree: id-0" in result("wave", ev, fr).reasons


def test_aborted_and_max_score(tmp_path):
    rows = [
        row(0.0),
        row(0.1, "CANDIDATE", "wave", scores=(0.9, 0.2, 0.0)),
        row(0.2, "IDLE", scores=(0.3, 0.0, 0.5)),
        row(0.3, "HOLDING", "arms_crossed", scores=(0.0, 0.0, 0.7)),
        row(0.4),
    ]
    ev, fr = write(tmp_path, [], rows=rows)
    r = result("wave", ev, fr)
    assert r.aborted == {"wave": 1, "hand_raised": 0, "arms_crossed": 1}
    assert r.max_score == {"wave": 0.9, "hand_raised": 0.2, "arms_crossed": 0.7}


def test_cli_wave_pass_output(tmp_path, capsys):
    ev, fr = write(tmp_path, ["wave"] * 20)
    assert run("wave", ev, fr) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("criterion 1: PASS")
    assert out[1].startswith("criterion 4: PASS")
    assert out[2].startswith("max_score ") and out[3].startswith("aborted ")
    assert out[4].startswith("fps ")
    data = json.loads(out[-1])
    assert data["verdict"] == "PASS" and data["events"]["wave"] == 20
    assert data["p95_ms"] == 1550 and abs(data["fps"] - 10.0) < 0.01


def test_cli_fail_exits_1(tmp_path, capsys):
    ev, fr = write(tmp_path, ["wave"] * 18)
    assert run("wave", ev, fr) == 1
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("criterion 1: FAIL")
    assert json.loads(out[-1])["verdict"] == "FAIL"


def test_cli_hold_requires_gesture_and_default_attempts(tmp_path, capsys):
    ev, fr = write(tmp_path, ["wave"] * 5)
    assert run("hold", ev, fr) == 2
    assert len(capsys.readouterr().err.splitlines()) == 1
    assert run("hold", ev, fr, "--gesture", "wave") == 0
    assert "criterion 3: PASS" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("case", "where"),
    [
        ("json", "events.jsonl:3"),
        ("no_gesture", "events.jsonl:1"),
        ("no_event_id", "events.jsonl:1"),
        ("missing_t", "frames.csv:1"),
        ("score", "frames.csv:3"),
        ("pending", "frames.csv:4"),
        ("latency", "frames.csv:12"),
        ("no_rows", "frames.csv:1"),
        ("missing", "gone.csv:0"),
    ],
)
def test_cli_input_errors_exit_2(tmp_path, capsys, case, where):
    ev, fr, _, _ = bad(tmp_path, case)
    assert run("wave", ev, fr) == 2
    captured = capsys.readouterr()
    assert where in captured.err and len(captured.err.splitlines()) == 1
    assert captured.out == ""


def test_cli_missing_events_file(tmp_path, capsys):
    _, fr = write(tmp_path, [])
    assert run("wave", tmp_path / "none.jsonl", fr) == 2
    assert "none.jsonl:0" in capsys.readouterr().err
