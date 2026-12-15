"""Run a pose backend against a live camera and save its measurements."""

from __future__ import annotations

import argparse
import json
import platform
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from bench.report import summarize
from edge.edge_sensor.perception.backends import BACKENDS, PoseBackend, make_backend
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


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=BACKENDS, required=True)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--fps", type=float, default=15)
    parser.add_argument("--seconds", type=float, default=120)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--onnx", default="models/yolov8n-pose.onnx")
    parser.add_argument("--mlpackage", default="models/yolov8n-pose.mlpackage")
    parser.add_argument("--target-ms", type=float, default=30)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--profile-compute-plan", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    import cv2

    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        capture.release()
        print(f"camera {args.camera} not available")
        return 2

    model_path = Path(args.mlpackage if args.backend == "mlpackage-ane" else args.onnx)
    try:
        backend = make_backend(
            args.backend,
            model_path,
            profile_compute_plan=args.profile_compute_plan,
        )
        started_utc = (
            datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
        )

        def read_frame() -> np.ndarray | None:
            ok, frame = capture.read()
            return frame if ok else None

        try:
            measurements = run_bench(
                backend,
                read_frame,
                fps=args.fps,
                seconds=args.seconds,
                warmup=args.warmup,
                clock=time.perf_counter,
            )
        except _NoFramesError:
            print(f"camera {args.camera} not available")
            return 2
    finally:
        capture.release()

    total_summary = measurements["total_ms"]
    target_ms = round(args.target_ms, 1)
    result = {
        "backend": args.backend,
        "providers": list(backend.providers),
        "model": model_path.as_posix(),
        "started_utc": started_utc,
        "platform": platform.platform(),
        "seconds": round(args.seconds, 1),
        "fps_target": round(args.fps, 1),
        **measurements,
        "warmup_frames": args.warmup,
        "target_ms": target_ms,
        "pass": float(total_summary["p95"]) < target_ms,
    }
    out_path = args.out or Path("bench/results") / f"{args.backend}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        f"{args.backend}: frames={result['frames']} "
        f"FPS={result['fps_actual']:.1f} "
        f"p50={total_summary['p50']:.1f}ms "
        f"p95={total_summary['p95']:.1f}ms pass={result['pass']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
