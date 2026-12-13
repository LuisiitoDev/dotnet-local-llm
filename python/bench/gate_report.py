"""Phase-1 gate report: reads one session's event file (JSON Lines) and frame log (CSV).

This slice holds the shared names, the two input loaders and `evaluate`. The CLI is
added in a later slice. Standard library only; reads files and writes nothing.
"""

from __future__ import annotations

import csv
import dataclasses
import itertools
import json
import math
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
