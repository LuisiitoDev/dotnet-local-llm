"""Benchmark a pose backend with an injected frame source."""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

from bench.report import summarize
from edge.edge_sensor.perception.backends import PoseBackend
from edge.edge_sensor.perception.pose_yolo import postprocess


class _NoFramesError(RuntimeError):
    """Raised when a camera stream ends before producing measured frames."""


def _rounded_summary(values_ms: list[float]) -> dict[str, int | float]:
    summary = summarize(values_ms)
    return {
        key: value if key == "n" else round(value, 1) for key, value in summary.items()
    }


def run_bench(
    backend: PoseBackend,
    read_frame: Callable[[], np.ndarray | None],
    *,
    fps: float,
    seconds: float,
    warmup: int,
    clock: Callable[[], float] = time.perf_counter,
) -> dict:
    """Measure backend latency while sampling a camera stream at the target FPS."""
    if fps <= 0 or seconds <= 0 or warmup < 0:
        raise ValueError("fps and seconds must be positive; warmup cannot be negative")

    started = clock()
    interval = 1 / fps
    last_processed: float | None = None
    processed_frames = 0
    total_values: list[float] = []
    infer_values: list[float] = []
    frames_with_person = 0
    stopped_early = False

    while clock() - started < seconds:
        frame = read_frame()
        frame_time = clock()
        if frame_time - started >= seconds:
            break
        if frame is None:
            stopped_early = True
            break
        if (
            last_processed is not None
            and frame_time - last_processed + 1e-12 < interval
        ):
            continue

        last_processed = frame_time
        processed_frames += 1
        total_started = clock()
        output, meta = backend.infer(frame)
        infer_finished = clock()
        persons = postprocess(output, meta, frame.shape)
        total_finished = clock()

        if processed_frames <= warmup:
            continue
        infer_values.append((infer_finished - total_started) * 1000)
        total_values.append((total_finished - total_started) * 1000)
        frames_with_person += bool(persons)

    elapsed = clock() - started
    if processed_frames <= warmup or not total_values:
        raise _NoFramesError("camera ended before warm-up and measurement completed")

    total_summary = _rounded_summary(total_values)
    infer_summary = _rounded_summary(infer_values)
    return {
        "fps_actual": round(len(total_values) / elapsed, 1) if elapsed else 0.0,
        "frames": len(total_values),
        "frames_with_person": frames_with_person,
        "stopped_early": stopped_early,
        "total_ms": total_summary,
        "infer_ms": infer_summary,
    }
