"""Event publisher (docs/specs/US-06.md). Phase 1 appends gesture.confirmed lines to a local file."""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

from edge.edge_sensor.fsm import Confirmation
from shared.contract.contract import make_gesture_confirmed

log = logging.getLogger(__name__)


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _new_id() -> str:
    return str(uuid.uuid4())


def _scan(path: Path) -> tuple[int, int, bool]:
    """Return (next seq, skipped line count, file ends with a newline or is empty)."""
    highest = 0
    skipped = 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                seq = json.loads(line)["source"]["seq"]
            except (ValueError, KeyError, TypeError):
                skipped += 1
                continue
            if type(seq) is not int:
                skipped += 1
            else:
                highest = max(highest, seq)
    with open(path, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        if size == 0:
            ends_clean = True
        else:
            f.seek(-1, 2)
            ends_clean = f.read(1) == b"\n"
    return highest + 1, skipped, ends_clean


class EventWriter:
    def __init__(
        self,
        path: Path,
        node_id: str,
        camera_id: str,
        utc_now: Callable[[], datetime] = _utc_now,
        new_id: Callable[[], str] = _new_id,
    ) -> None:
        self._node_id = node_id
        self._camera_id = camera_id
        self._utc_now = utc_now
        self._new_id = new_id
        path.parent.mkdir(parents=True, exist_ok=True)
        self._seq = 1
        self._needs_newline = False
        if path.exists():
            self._seq, skipped, ends_clean = _scan(path)
            self._needs_newline = not ends_clean
            if skipped:
                log.warning(
                    "skipped %d unparseable line(s) in %s while reading seq",
                    skipped,
                    path,
                )
        # Held open for the writer's lifetime; released in close().
        self._file: TextIO = open(path, "a", encoding="utf-8", newline="\n")  # noqa: SIM115

    def write(
        self, confirmation: Confirmation, bbox: tuple[float, float, float, float]
    ) -> dict[str, Any]:
        event = make_gesture_confirmed(
            event_id=self._new_id(),
            occurred_at=self._utc_now(),
            node_id=self._node_id,
            camera_id=self._camera_id,
            seq=self._seq,
            name=confirmation.name,
            side=confirmation.side,
            confidence=confirmation.confidence,
            hold_ms=confirmation.hold_ms,
            bbox=bbox,
        )
        prefix = "\n" if self._needs_newline else ""
        self._file.write(
            prefix + json.dumps(event, separators=(",", ":"), ensure_ascii=False) + "\n"
        )
        self._file.flush()
        self._needs_newline = False
        self._seq += 1
        return event

    def close(self) -> None:
        self._file.close()


def normalize_box(
    box: Sequence[float], frame_w: int, frame_h: int
) -> tuple[float, float, float, float]:
    """Turn a pixel box [x1, y1, x2, y2] into normalized (x, y, w, h), each clamped to [0, 1]."""
    if frame_w <= 0 or frame_h <= 0:
        raise ValueError("frame size must be > 0")
    x1, y1, x2, y2 = (float(v) for v in box)
    if x2 < x1 or y2 < y1:
        raise ValueError("box is inverted (x2 < x1 or y2 < y1)")

    def clamp(v: float) -> float:
        return min(1.0, max(0.0, v))

    return (
        clamp(x1 / frame_w),
        clamp(y1 / frame_h),
        clamp((x2 - x1) / frame_w),
        clamp((y2 - y1) / frame_h),
    )
