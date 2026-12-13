"""Main-thread live loop: read a frame, submit every Nth copy, show every frame with the newest result.

All I/O is injected (camera, inference submit, result lookup, window), so the loop is testable without
hardware. The camera paces the loop (`read_frame` blocks); this module never sleeps.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

import numpy as np

R = TypeVar("R")

QUIT_KEYS = (ord("q"), 27)


@dataclass(frozen=True)
class LiveParams:
    width: int = 1280
    height: int = 720
    fps: int = 30
    infer_every: int = 2


@dataclass(frozen=True)
class LiveStats:
    frames: int
    submitted: int
    seconds: float
    display_fps: float


def run_live(
    read_frame: Callable[[], np.ndarray | None],
    submit: Callable[[float, np.ndarray], None],
    latest: Callable[[], R | None],
    show: Callable[[np.ndarray, R | None, float], int],
    params: LiveParams = LiveParams(),
    clock: Callable[[], float] = time.monotonic,
    max_seconds: float | None = None,
) -> LiveStats:
    start = clock()
    frames = 0
    submitted = 0
    while True:
        frame = read_frame()
        if frame is None:
            break
        t = clock()
        elapsed = t - start
        if frames % params.infer_every == 0:
            submit(t, frame.copy())
            submitted += 1
        fps_so_far = frames / elapsed if frames > 0 and elapsed > 0 else 0.0
        key = show(frame, latest(), fps_so_far)
        frames += 1
        if key in QUIT_KEYS:
            break
        if max_seconds is not None and t - start >= max_seconds:
            break
    seconds = clock() - start
    display_fps = frames / seconds if seconds > 0 else 0.0
    return LiveStats(
        frames=frames, submitted=submitted, seconds=seconds, display_fps=display_fps
    )
