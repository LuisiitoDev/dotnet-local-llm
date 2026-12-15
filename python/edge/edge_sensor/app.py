"""Live app: webcam, skeleton window, gesture state (docs/specs/US-05.md)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from edge.edge_sensor.config import load_edge_config
from edge.edge_sensor.framelog import FrameLog
from edge.edge_sensor.live import LiveStats, run_live
from edge.edge_sensor.perception.backends import BACKENDS, make_backend
from edge.edge_sensor.pipeline import Pipeline, Tick
from edge.edge_sensor.publisher import EventWriter, normalize_box
from edge.edge_sensor.window import draw_skeleton, draw_status, status_lines
from edge.edge_sensor.worker import InferenceWorker

_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_MODEL = "models/yolov8n-pose.mlpackage"
_DEFAULT_NODE_ID = "mac-mini-m1"
_DEFAULT_CAMERA_ID = "cam0"
DEBUG_PENDING_KEY = "p"


def toggle_pending(pending: bool, key: int) -> bool:
    """Flip the debug flag on `DEBUG_PENDING_KEY`; any other key (255 = no key) leaves it."""
    return not pending if key == ord(DEBUG_PENDING_KEY) else pending


@dataclass
class DebugPending:
    """The debug `pending` flag: written by show (main thread), read by process (inference thread)."""

    on: bool = False


def summarize(
    stats: LiveStats,
    step_ms: Sequence[float],
    dropped: int,
    backend: str,
    camera: tuple[int, int, float],
) -> dict[str, object]:
    """The one JSON summary line printed on exit."""
    if len(step_ms) > 0:
        p50 = float(np.percentile(step_ms, 50))
        p95 = float(np.percentile(step_ms, 95))
    else:
        p50 = p95 = 0.0
    return {
        "backend": backend,
        "camera": {
            "width": camera[0],
            "height": camera[1],
            "fps": round(camera[2], 1),
        },
        "frames": stats.frames,
        "seconds": round(stats.seconds, 1),
        "display_fps": round(stats.display_fps, 1),
        "inferences": len(step_ms),
        "dropped": dropped,
        "step_ms_p50": round(p50, 1),
        "step_ms_p95": round(p95, 1),
    }


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m edge.edge_sensor.app")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--backend", choices=BACKENDS, default="mlpackage-ane")
    parser.add_argument("--model", default=_DEFAULT_MODEL)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--seconds", type=float, default=None)
    parser.add_argument("--events", default=None)
    parser.add_argument("--framelog", default=None)
    parser.add_argument("--node-id", default=_DEFAULT_NODE_ID)
    parser.add_argument("--camera-id", default=_DEFAULT_CAMERA_ID)
    return parser.parse_args(argv)


def _repo_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else _ROOT / path


def make_process(
    pipeline: Pipeline,
    events: EventWriter | None,
    framelog: FrameLog | None,
    debug: DebugPending | None = None,
) -> Callable[[float, np.ndarray], Tick]:
    """Inference-thread step: pipeline, then event file, then frame log (docs/specs/US-05.md)."""
    last_box: tuple[float, float, float, float] | None = None

    def process(t: float, frame: np.ndarray) -> Tick:
        nonlocal last_box
        pending = debug.on if debug is not None else False
        tick = pipeline.step(t, frame, pending=pending)
        if tick.box is not None:
            last_box = tick.box
        event = None
        if (
            events is not None
            and tick.confirmation is not None
            and last_box is not None
        ):
            bbox = normalize_box(last_box, *tick.frame_wh)
            event = events.write(tick.confirmation, bbox)
        if framelog is not None:
            scores = {k: (v.score, v.side) for k, v in tick.scores.items()}
            framelog.write(
                t,
                scores,
                pipeline.fsm,
                pending,
                tick.confirmation,
                event["event_id"] if event else None,
            )
        return tick

    return process


def _close_all(*closables: EventWriter | FrameLog | None) -> None:
    for closable in closables:
        if closable is not None:
            closable.close()


def main(argv: list[str] | None = None) -> int:
    args = _parse(argv)
    model = _repo_path(args.model)
    try:
        cfg = load_edge_config(args.config)
        backend = make_backend(args.backend, model)
        pipeline = Pipeline(backend, cfg.gestures, cfg.fsm, cfg.perception)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    events: EventWriter | None = None
    framelog: FrameLog | None = None
    try:
        if args.events is not None:
            events = EventWriter(_repo_path(args.events), args.node_id, args.camera_id)
        if args.framelog is not None:
            framelog = FrameLog(_repo_path(args.framelog))
    except OSError as exc:
        _close_all(events)
        print(f"error: {exc}", file=sys.stderr)
        return 2

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        cap.release()
        _close_all(events, framelog)
        print(f"error: camera {args.camera} did not open", file=sys.stderr)
        return 2
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.live.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.live.height)
    cap.set(cv2.CAP_PROP_FPS, cfg.live.fps)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    print(f"camera {width}x{height} @ {fps:.1f}")

    pending_flag = DebugPending()
    worker = InferenceWorker(make_process(pipeline, events, framelog, pending_flag))
    min_conf = cfg.gestures.min_conf

    def read_frame() -> np.ndarray | None:
        ok, frame = cap.read()
        return frame if ok else None

    def show(frame: np.ndarray, tick: Tick | None, fps_now: float) -> int:
        steps = worker.step_ms
        step = steps[-1] if steps else None
        if tick is None:
            lines = status_lines({}, "IDLE", None, 0.0, fps_now, step)
        else:
            draw_skeleton(frame, tick.kpts, min_conf)
            scores = {k: (v.score, v.side) for k, v in tick.scores.items()}
            lines = status_lines(
                scores, str(tick.state), tick.gesture, tick.score, fps_now, step
            )
        if pending_flag.on:
            lines = [lines[0], "PENDING (debug)", *lines[1:]]
        draw_status(frame, lines)
        cv2.imshow("edge-ai", frame)
        key = cv2.waitKey(1) & 0xFF
        pending_flag.on = toggle_pending(pending_flag.on, key)
        return key

    worker.start()
    try:
        stats = run_live(
            read_frame,
            worker.submit,
            worker.latest,
            show,
            cfg.live,
            max_seconds=args.seconds,
        )
    except RuntimeError as exc:
        print(f"error: {exc}: {exc.__cause__}", file=sys.stderr)
        return 1
    finally:
        worker.stop()
        cap.release()
        cv2.destroyAllWindows()
        _close_all(events, framelog)

    summary = summarize(
        stats, worker.step_ms, worker.dropped, args.backend, (width, height, fps)
    )
    print(json.dumps(summary))
    return 0 if stats.frames > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
