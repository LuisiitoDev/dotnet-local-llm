"""Phase-1 gate report: reads one session's event file (JSON Lines) and frame log (CSV).

Holds the shared names, the two input loaders, `evaluate` and the CLI.
Standard library only; reads the two files and writes nothing.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import itertools
import json
import math
import sys
from pathlib import Path
from typing import Any

GESTURES = ("wave", "hand_raised", "arms_crossed")
SESSIONS = (*GESTURES, "hold", "idle")
_COLUMNS = (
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
)


class ReportInputError(Exception):
    def __init__(self, path: Path, line: int, reason: str) -> None:
        super().__init__(f"{path}:{line}: {reason}")
        self.path = path
        self.line = line
        self.reason = reason


@dataclasses.dataclass(frozen=True)
class SessionResult:
    session: str
    gesture: str | None
    verdict: str
    reasons: list[str]
    events: dict[str, int]
    duration_s: float
    fps: float
    latency_ms: list[float]
    p50_ms: float | None
    p95_ms: float | None
    max_score: dict[str, float]
    aborted: dict[str, int]


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ReportInputError(
            path, 0, f"cannot read file ({exc.__class__.__name__})"
        ) from exc


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for number, line in enumerate(_read_text(path).splitlines(), start=1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ReportInputError(path, number, f"invalid JSON ({exc.msg})") from exc
        if not isinstance(event, dict) or not event.get("event_id"):
            raise ReportInputError(path, number, "event without event_id")
        gesture = event.get("gesture")
        if not isinstance(gesture, dict) or not gesture.get("name"):
            raise ReportInputError(path, number, "event without gesture.name")
        events.append(event)
    return events


def _number(path: Path, line: int, column: str, raw: str | None) -> float:
    try:
        value = float(raw) if raw is not None else math.nan
    except ValueError:
        value = math.nan
    if not math.isfinite(value):
        raise ReportInputError(path, line, f"{column} is not a number: {raw!r}")
    return value


def load_frames(path: Path) -> list[dict[str, Any]]:
    reader = csv.DictReader(_read_text(path).splitlines())
    missing = [c for c in _COLUMNS if c not in (reader.fieldnames or [])]
    if missing:
        raise ReportInputError(path, 1, f"missing column {missing[0]}")
    frames: list[dict[str, Any]] = []
    for row in reader:
        line = reader.line_num
        frame: dict[str, Any] = {"state": row["state"]}
        for column in ("t", *GESTURES, "score"):
            frame[column] = _number(path, line, column, row[column])
        if row["pending"] not in ("0", "1"):
            raise ReportInputError(
                path, line, f"pending must be 0 or 1: {row['pending']!r}"
            )
        frame["pending"] = row["pending"] == "1"
        frame["gesture"] = row["gesture"] or None
        frame["event_id"] = row["event_id"] or None
        frame["latency_ms"] = None
        if frame["event_id"]:
            frame["latency_ms"] = _number(
                path, line, "latency_ms", row["latency_ms"] or None
            )
        frames.append(frame)
    if not frames:
        raise ReportInputError(path, 1, "frame log has no rows")
    return frames


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return sorted(values)[math.ceil(q * len(values)) - 1]


def evaluate(
    session: str,
    gesture: str | None,
    events: list[dict],
    frames: list[dict],
    attempts: int,
    min_confirmed: int,
    min_idle_s: float,
    max_p95_ms: float,
) -> SessionResult:
    counts = dict.fromkeys(GESTURES, 0)
    for event in events:
        name = event["gesture"]["name"]
        if name in counts:
            counts[name] += 1
    max_score = {g: max(f[g] for f in frames) for g in GESTURES}
    aborted = dict.fromkeys(GESTURES, 0)
    for prev, row in itertools.pairwise(frames):
        if (
            prev["state"] in ("CANDIDATE", "HOLDING")
            and prev["gesture"] in aborted
            and row["state"] == "IDLE"
            and not row["event_id"]
        ):
            aborted[prev["gesture"]] += 1
    duration = frames[-1]["t"] - frames[0]["t"]
    fps = (len(frames) - 1) / duration if duration > 0 else 0.0
    latencies = [f["latency_ms"] for f in frames if f["event_id"]]
    p50, p95 = _percentile(latencies, 0.50), _percentile(latencies, 0.95)

    target = gesture if session == "hold" else session
    reasons: list[str] = []
    if session == "idle":
        if any(f["pending"] for f in frames):
            reasons.append("invalid: pending was on")
        if duration < min_idle_s:
            reasons.append(f"invalid: duration {duration:.1f} s < {min_idle_s:g} s")
        if sum(counts.values()):
            reasons.append(f"events during idle: {sum(counts.values())}")
    else:
        if target not in counts:
            raise ValueError("hold session needs a gesture")
        others = sum(n for g, n in counts.items() if g != target)
        if others:
            reasons.append(f"other gestures fired: {others}")
        if session == "hold":
            if counts[target] != attempts:
                reasons.append(f"{counts[target]} events, expected {attempts}")
        else:
            if counts[target] > attempts:
                reasons.append("double events")
            elif counts[target] < min_confirmed:
                reasons.append(f"{counts[target]} events < {min_confirmed}")
            if p95 is None:
                reasons.append("no latency")
            elif p95 > max_p95_ms:
                reasons.append(f"p95 {p95:g} ms > {max_p95_ms:g} ms")
    ids = {e["event_id"] for e in events}
    frame_ids = {f["event_id"] for f in frames if f["event_id"]}
    reasons.extend(f"files disagree: {i}" for i in sorted(ids ^ frame_ids))
    return SessionResult(
        session=session,
        gesture=gesture if session == "hold" else None,
        verdict="FAIL" if reasons else "PASS",
        reasons=reasons,
        events=counts,
        duration_s=duration,
        fps=fps,
        latency_ms=latencies,
        p50_ms=p50,
        p95_ms=p95,
        max_score=max_score,
        aborted=aborted,
    )


def _line(number: int, ok: bool, text: str) -> str:
    return f"criterion {number}: {'PASS' if ok else 'FAIL'} {text}"


def _criterion_lines(
    r: SessionResult, attempts: int, min_confirmed: int, max_p95: float
) -> list[str]:
    if r.session == "idle":
        return [
            _line(
                2,
                r.verdict == "PASS",
                f"events={sum(r.events.values())} duration_s={r.duration_s:.1f}",
            )
        ]
    target = r.gesture if r.session == "hold" else r.session
    n = r.events[target or ""]
    others = sum(v for g, v in r.events.items() if g != target)
    if r.session == "hold":
        return [
            _line(
                3,
                n == attempts and not others,
                f"events={n} expected={attempts} others={others}",
            )
        ]
    ok1 = min_confirmed <= n <= attempts and not others
    ok4 = r.p95_ms is not None and r.p95_ms <= max_p95
    return [
        _line(1, ok1, f"events={n} min={min_confirmed} max={attempts} others={others}"),
        _line(4, ok4, f"p50_ms={r.p50_ms} p95_ms={r.p95_ms} max={max_p95:g}"),
    ]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m bench.gate_report", description=__doc__)
    p.add_argument("--session", required=True, choices=SESSIONS)
    p.add_argument("--gesture", choices=GESTURES)
    p.add_argument("--events", required=True, type=Path)
    p.add_argument("--frames", required=True, type=Path)
    p.add_argument("--attempts", type=int)
    p.add_argument("--min-confirmed", type=int, default=19)
    p.add_argument("--min-idle-s", type=float, default=600.0)
    p.add_argument("--max-p95-ms", type=float, default=1700.0)
    args = p.parse_args(argv)
    if args.session == "hold" and args.gesture is None:
        print("error: --gesture is required for --session hold", file=sys.stderr)
        return 2
    attempts = (
        args.attempts
        if args.attempts is not None
        else (5 if args.session == "hold" else 20)
    )
    try:
        events = load_jsonl(args.events)
        frames = load_frames(args.frames)
    except ReportInputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    r = evaluate(
        args.session, args.gesture, events, frames, attempts,
        args.min_confirmed, args.min_idle_s, args.max_p95_ms,
    )  # fmt: skip
    for line in _criterion_lines(r, attempts, args.min_confirmed, args.max_p95_ms):
        print(line)
    print("max_score " + " ".join(f"{g}={r.max_score[g]:.3f}" for g in GESTURES))
    print("aborted " + " ".join(f"{g}={r.aborted[g]}" for g in GESTURES))
    print(f"fps {r.fps:.1f} duration_s {r.duration_s:.1f}")
    for reason in r.reasons:
        print(f"reason: {reason}")
    print(json.dumps(dataclasses.asdict(r)))
    return 0 if r.verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
