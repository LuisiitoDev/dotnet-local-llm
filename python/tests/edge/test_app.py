import json

import cv2
import pytest

from edge.edge_sensor import app
from edge.edge_sensor.live import LiveStats


@pytest.fixture(autouse=True)
def no_camera(monkeypatch):
    def fail(*_a, **_k):
        pytest.fail("camera must not be opened")

    monkeypatch.setattr(cv2, "VideoCapture", fail)


def test_missing_model_returns_2(tmp_path, capsys):
    code = app.main(["--model", str(tmp_path / "nope.mlpackage")])
    assert code == 2
    assert capsys.readouterr().err.count("\n") == 1


def test_unknown_backend_returns_2(monkeypatch, tmp_path, capsys):
    def boom(name, model):
        raise ValueError("Unknown backend")

    monkeypatch.setattr(app, "make_backend", boom)
    assert app.main(["--model", str(tmp_path)]) == 2
    assert "Unknown backend" in capsys.readouterr().err


def test_bad_config_returns_2(tmp_path, capsys):
    bad = tmp_path / "bad.yaml"
    bad.write_text("live:\n  nope: 1\n", encoding="utf-8")
    assert app.main(["--config", str(bad)]) == 2
    assert "live.nope" in capsys.readouterr().err


def test_summarize_values():
    stats = LiveStats(frames=100, submitted=50, seconds=3.34, display_fps=29.94)
    out = app.summarize(
        stats, [10.0, 20.0, 30.0, 40.0, 50.0], 3, "mlpackage-ane", (1280, 720, 29.97)
    )
    assert out == {
        "backend": "mlpackage-ane",
        "camera": {"width": 1280, "height": 720, "fps": 30.0},
        "frames": 100,
        "seconds": 3.3,
        "display_fps": 29.9,
        "inferences": 5,
        "dropped": 3,
        "step_ms_p50": 30.0,
        "step_ms_p95": 48.0,
    }
    json.dumps(out)


def test_summarize_empty():
    out = app.summarize(LiveStats(0, 0, 0.0, 0.0), [], 0, "x", (0, 0, 0.0))
    assert out["step_ms_p50"] == 0.0
    assert out["step_ms_p95"] == 0.0
    assert out["inferences"] == 0
