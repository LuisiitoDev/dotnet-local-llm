import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest

from bench import bench_backend


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeBackend:
    name = "ort-coreml-ane"
    providers: ClassVar[list[str]] = [
        "CoreMLExecutionProvider",
        "CPUExecutionProvider",
    ]

    def __init__(self, clock: FakeClock, inference_seconds: float = 0.0) -> None:
        self.clock = clock
        self.inference_seconds = inference_seconds
        self.calls = 0

    def infer(self, frame: np.ndarray) -> tuple[np.ndarray, tuple[float, int, int]]:
        self.calls += 1
        self.clock.advance(self.inference_seconds)
        return np.zeros((1, 56, 1), dtype=np.float32), (1.0, 0, 0)


class FakeCapture:
    def __init__(
        self, clock: FakeClock, limit: int | None = None, opened: bool = True
    ) -> None:
        self.clock = clock
        self.limit = limit
        self.opened = opened
        self.reads = 0
        self.released = False

    def isOpened(self) -> bool:
        return self.opened

    def read(self) -> tuple[bool, np.ndarray | None]:
        self.clock.advance(1 / 30)
        self.reads += 1
        return (self.reads <= self.limit if self.limit is not None else True, image())

    def release(self) -> None:
        self.released = True


def image() -> np.ndarray:
    return np.zeros((4, 4, 3), dtype=np.uint8)


def configure_main(monkeypatch, clock, capture, backend) -> list:
    calls = []
    monkeypatch.setitem(
        sys.modules, "cv2", SimpleNamespace(VideoCapture=lambda camera: capture)
    )
    monkeypatch.setattr(bench_backend, "time", SimpleNamespace(perf_counter=clock))
    monkeypatch.setattr(
        bench_backend,
        "make_backend",
        lambda *args, **kwargs: calls.append((args, kwargs)) or backend,
    )
    monkeypatch.setattr(bench_backend, "postprocess", lambda *args: [{"score": 1.0}])
    return calls


def test_run_bench_skips_every_other_frame_and_discards_warmup(monkeypatch) -> None:
    clock = FakeClock()
    backend = FakeBackend(clock)
    monkeypatch.setattr(bench_backend, "postprocess", lambda *args: [{"score": 1.0}])

    def read_frame() -> np.ndarray:
        clock.advance(1 / 30)
        return image()

    result = bench_backend.run_bench(
        backend,
        read_frame,
        fps=15,
        seconds=1,
        warmup=2,
        clock=clock,
    )

    assert backend.calls == 15
    assert result["frames"] == result["total_ms"]["n"] == 13
    assert result["infer_ms"]["n"] == 13
    assert result["frames_with_person"] == 13
    assert result["stopped_early"] is False


@pytest.mark.parametrize(
    ("name", "target", "model", "passed"),
    [
        (
            "ort-coreml-ane",
            41,
            "models/yolov8n-pose.onnx",
            True,
        ),
        (
            "ort-coreml-ane",
            39,
            "models/yolov8n-pose.onnx",
            False,
        ),
        (
            "mlpackage-ane",
            41,
            "models/yolov8n-pose.mlpackage",
            True,
        ),
    ],
)
def test_main_writes_result_contract_and_pass_flag(
    tmp_path, monkeypatch, name, target, model, passed
) -> None:
    clock = FakeClock()
    capture = FakeCapture(clock)
    backend = FakeBackend(clock, inference_seconds=0.04)
    calls = configure_main(monkeypatch, clock, capture, backend)
    out = tmp_path / "nested" / "result.json"
    args = [
        "--backend",
        name,
        "--seconds",
        "0.5",
        "--warmup",
        "0",
        "--target-ms",
        str(target),
        "--out",
        str(out),
        "--profile-compute-plan",
    ]

    assert bench_backend.main(args) == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    assert set(result) == {
        "backend",
        "providers",
        "model",
        "started_utc",
        "platform",
        "seconds",
        "fps_target",
        "fps_actual",
        "warmup_frames",
        "frames",
        "frames_with_person",
        "stopped_early",
        "target_ms",
        "pass",
        "total_ms",
        "infer_ms",
    }
    assert result["model"] == model
    assert result["pass"] is passed
    assert result["frames_with_person"] == result["frames"]
    assert calls[0][0][1] == Path(model)
    assert calls[0][1]["profile_compute_plan"] is True
    assert capture.released


@pytest.mark.parametrize(
    ("opened", "limit", "warmup"), [(False, None, 30), (True, 0, 1)]
)
def test_main_fails_without_camera_or_warmup_frames(
    tmp_path, monkeypatch, capsys, opened, limit, warmup
) -> None:
    clock = FakeClock()
    capture = FakeCapture(clock, limit=limit, opened=opened)
    configure_main(monkeypatch, clock, capture, FakeBackend(clock))
    out = tmp_path / "result.json"

    assert (
        bench_backend.main(
            [
                "--backend",
                "ort-coreml-ane",
                "--warmup",
                str(warmup),
                "--out",
                str(out),
            ]
        )
        == 2
    )
    assert "camera 0 not available" in capsys.readouterr().out
    assert not out.exists()
    assert capture.released


def test_main_marks_stream_stopping_after_warmup(tmp_path, monkeypatch) -> None:
    clock = FakeClock()
    capture = FakeCapture(clock, limit=3)
    configure_main(monkeypatch, clock, capture, FakeBackend(clock))
    out = tmp_path / "result.json"

    assert (
        bench_backend.main(
            [
                "--backend",
                "ort-coreml-ane",
                "--seconds",
                "2",
                "--warmup",
                "1",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    assert json.loads(out.read_text(encoding="utf-8"))["stopped_early"] is True
