from pathlib import Path

import pytest

from edge.edge_sensor.config import EdgeConfig, load_edge_config
from edge.edge_sensor.fsm import FsmParams
from edge.edge_sensor.gestures import GestureParams
from edge.edge_sensor.live import LiveParams
from edge.edge_sensor.pipeline import PerceptionParams


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "edge.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_shipped_file_equals_defaults() -> None:
    assert load_edge_config() == EdgeConfig(
        GestureParams(), FsmParams(), PerceptionParams(), LiveParams()
    )


def test_partial_file_keeps_defaults_and_ignores_other_sections(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "camera:\n  index: 1\nfsm:\n  cooldown_s: 3.0\ngestures:\n  wave_direction_changes: 4\n",
    )
    cfg = load_edge_config(path)
    assert cfg.fsm == FsmParams(cooldown_s=3.0)
    assert cfg.gestures == GestureParams(wave_direction_changes=4)


def test_unknown_key_raises(tmp_path: Path) -> None:
    path = _write(tmp_path, "gestures:\n  bogus: 1.0\n")
    with pytest.raises(ValueError, match="gestures.bogus"):
        load_edge_config(path)


def test_non_number_raises(tmp_path: Path) -> None:
    path = _write(tmp_path, "gestures:\n  raise_above_nose_sw: high\n")
    with pytest.raises(ValueError, match="gestures.raise_above_nose_sw"):
        load_edge_config(path)


def test_non_positive_value_raises(tmp_path: Path) -> None:
    path = _write(tmp_path, "fsm:\n  grace_s: 0\n")
    with pytest.raises(ValueError, match="fsm.grace_s"):
        load_edge_config(path)


def test_enter_not_above_leave_raises(tmp_path: Path) -> None:
    path = _write(tmp_path, "fsm:\n  enter: 0.5\n  leave: 0.6\n")
    with pytest.raises(ValueError, match="fsm.enter"):
        load_edge_config(path)


def test_min_hold_ratio_above_one_raises(tmp_path: Path) -> None:
    path = _write(tmp_path, "fsm:\n  min_hold_ratio: 1.5\n")
    with pytest.raises(ValueError, match="fsm.min_hold_ratio"):
        load_edge_config(path)


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_edge_config(tmp_path / "missing.yaml")


def test_partial_live_keeps_other_defaults(tmp_path: Path) -> None:
    path = _write(tmp_path, "live:\n  fps: 15\n")
    cfg = load_edge_config(path)
    assert cfg.live == LiveParams(fps=15)
    assert cfg.perception == PerceptionParams()
    assert cfg.gestures == GestureParams()


def test_unknown_key_in_perception_raises(tmp_path: Path) -> None:
    path = _write(tmp_path, "perception:\n  bogus: 1.0\n")
    with pytest.raises(ValueError, match="perception.bogus"):
        load_edge_config(path)


def test_unknown_key_in_live_raises(tmp_path: Path) -> None:
    path = _write(tmp_path, "live:\n  bogus: 1\n")
    with pytest.raises(ValueError, match="live.bogus"):
        load_edge_config(path)


def test_live_int_field_rejects_float(tmp_path: Path) -> None:
    path = _write(tmp_path, "live:\n  infer_every: 1.5\n")
    with pytest.raises(ValueError, match="live.infer_every"):
        load_edge_config(path)
