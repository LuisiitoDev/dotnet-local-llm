"""One inference thread over a one-slot buffer: the newest submitted frame wins."""

import threading
import time
from collections.abc import Callable
from typing import Generic, TypeVar

import numpy as np

R = TypeVar("R")


class InferenceWorker(Generic[R]):
    def __init__(self, process: Callable[[float, np.ndarray], R]) -> None:
        self._process = process
        self._cond = threading.Condition()
        self._slot: tuple[float, np.ndarray] | None = None
        self._result: R | None = None
        self._error: Exception | None = None
        self._step_ms: list[float] = []
        self._dropped = 0
        self._stopping = False
        self._thread = threading.Thread(target=self._run, daemon=True)

    @property
    def step_ms(self) -> list[float]:
        with self._cond:
            return list(self._step_ms)

    @property
    def dropped(self) -> int:
        with self._cond:
            return self._dropped

    def start(self) -> None:
        self._thread.start()

    def submit(self, t: float, frame: np.ndarray) -> None:
        with self._cond:
            if self._slot is not None:
                self._dropped += 1
            self._slot = (t, frame)
            self._cond.notify()

    def latest(self) -> R | None:
        with self._cond:
            if self._error is not None:
                raise RuntimeError("inference step failed") from self._error
            return self._result

    def stop(self, timeout: float = 2.0) -> None:
        with self._cond:
            self._stopping = True
            self._cond.notify()
        if self._thread.is_alive():
            self._thread.join(timeout)

    def _run(self) -> None:
        while True:
            with self._cond:
                while self._slot is None and not self._stopping:
                    self._cond.wait()
                if self._stopping:
                    return
                t, frame = self._slot  # type: ignore[misc]
                self._slot = None
            t0 = time.perf_counter()
            try:
                result = self._process(t, frame)
            except Exception as exc:  # noqa: BLE001 - re-raised by latest()
                with self._cond:
                    self._error = exc
                return
            ms = (time.perf_counter() - t0) * 1000.0
            with self._cond:
                self._result = result
                self._step_ms.append(ms)
