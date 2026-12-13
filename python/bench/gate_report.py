"""Phase-1 gate report: reads one session's event file (JSON Lines) and frame log (CSV).

This slice holds the shared names and the two input loaders. The evaluation and the
CLI are added in later slices. Standard library only; reads files and writes nothing.
"""

from __future__ import annotations

import csv
import dataclasses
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
