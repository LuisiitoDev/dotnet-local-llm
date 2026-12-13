import threading
import time

import numpy as np
import pytest

from edge.edge_sensor.worker import InferenceWorker

FRAME = np.zeros((2, 2, 3), dtype=np.uint8)


def wait_for(cond, timeout=2.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.005)
    return False


def test_result_appears():
    w = InferenceWorker(lambda t, f: t * 2)
    w.start()
    try:
        assert w.latest() is None
        w.submit(1.5, FRAME)
        assert wait_for(lambda: w.latest() == 3.0)
    finally:
        w.stop()


def test_newest_frame_wins_and_counts_dropped():
    seen = []
    entered = threading.Event()
    release = threading.Event()

    def process(t, f):
        seen.append(t)
        entered.set()
        assert release.wait(2.0)
        return t

    w = InferenceWorker(process)
    w.start()
    try:
        w.submit(1.0, FRAME)
        assert entered.wait(2.0)
        for t in (2.0, 3.0, 4.0):
            w.submit(t, FRAME)
        assert w.dropped == 2
        release.set()
        assert wait_for(lambda: w.latest() == 4.0)
        assert seen == [1.0, 4.0]
        assert len(w.step_ms) == 2
    finally:
        release.set()
        w.stop()


def test_step_ms_one_entry_per_frame_and_is_a_copy():
    w = InferenceWorker(lambda t, f: t)
    w.start()
    try:
        w.submit(1.0, FRAME)
        assert wait_for(lambda: len(w.step_ms) == 1)
        w.step_ms.append(99.0)
        assert len(w.step_ms) == 1
        assert w.step_ms[0] >= 0.0
    finally:
        w.stop()


def test_raising_process_makes_latest_raise():
    def process(t, f):
        raise ValueError("boom")

    w = InferenceWorker(process)
    w.start()
    try:
        w.submit(1.0, FRAME)

        def failed():
            try:
                w.latest()
            except RuntimeError:
                return True
            return False

        assert wait_for(failed)
        with pytest.raises(RuntimeError, match="inference step failed") as info:
            w.latest()
        assert isinstance(info.value.__cause__, ValueError)
    finally:
        w.stop()


def test_stop_twice_and_before_start():
    InferenceWorker(lambda t, f: t).stop()
    w = InferenceWorker(lambda t, f: t)
    w.start()
    w.stop()
    w.stop()
    assert not w._thread.is_alive()
