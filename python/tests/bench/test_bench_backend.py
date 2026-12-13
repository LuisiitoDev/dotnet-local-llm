from typing import ClassVar

import numpy as np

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


def image() -> np.ndarray:
    return np.zeros((4, 4, 3), dtype=np.uint8)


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
