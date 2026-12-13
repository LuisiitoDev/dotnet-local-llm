"""Per-frame score and state log as CSV (docs/specs/US-06.md, Interfaces)."""

from __future__ import annotations

import csv
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import IO

from edge.edge_sensor.fsm import Confirmation, GestureFsm

_HEADER = (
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
_SCORE_NAMES = ("wave", "hand_raised", "arms_crossed")


class FrameLog:
    def __init__(self, path: Path, clock: Callable[[], float] = time.monotonic) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._clock = clock
        # Held open for the log lifetime; released in close().
        self._file: IO[str] = open(  # noqa: SIM115
            path, "a", encoding="utf-8", newline=""
        )
        self._writer = csv.writer(self._file, lineterminator="\n")
        if path.stat().st_size == 0:
            self._writer.writerow(_HEADER)
            self._file.flush()

    def write(
        self,
        t: float,
        scores: Mapping[str, tuple[float, str | None]],
        fsm: GestureFsm,
        pending: bool,
        confirmation: Confirmation | None = None,
        event_id: str | None = None,
    ) -> None:
        values = [f"{scores[n][0] if n in scores else 0.0:.3f}" for n in _SCORE_NAMES]
        latency = ""
        if confirmation is not None:
            latency = str(round((self._clock() - confirmation.t_rule_met) * 1000))
        self._writer.writerow(
            [
                f"{t:.6f}",
                *values,
                str(fsm.state.value),
                fsm.gesture or "",
                f"{fsm.score:.3f}",
                "1" if pending else "0",
                event_id or "",
                latency,
            ]
        )
        self._file.flush()

    def close(self) -> None:
        self._file.close()
