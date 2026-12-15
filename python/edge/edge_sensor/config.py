"""Load config/edge.yaml into the gesture and state-machine parameters (once, at startup)."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml

from edge.edge_sensor.fsm import FsmParams
from edge.edge_sensor.gestures import GestureParams
from edge.edge_sensor.live import LiveParams
from edge.edge_sensor.pipeline import PerceptionParams


@dataclass(frozen=True)
class EdgeConfig:
    gestures: GestureParams
    fsm: FsmParams
    perception: PerceptionParams = PerceptionParams()  # noqa: RUF009 (frozen, spec US-05)
    live: LiveParams = LiveParams()  # noqa: RUF009 (frozen, spec US-05)


def _build(section: str, raw: dict[str, Any], cls: type[Any]) -> Any:
    values = raw.get(section) or {}
    if not isinstance(values, dict):
        raise ValueError(f"{section}: must be a mapping")  # noqa: TRY004
    known = {f.name: f.default for f in fields(cls)}
    kwargs: dict[str, Any] = {}
    for key, value in values.items():
        name = f"{section}.{key}"
        if key not in known:
            raise ValueError(f"{name}: unknown key")
        default = known[key]
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(f"{name}: must be a number")  # noqa: TRY004
        if type(default) is int and not isinstance(value, int):
            raise ValueError(f"{name}: must be an integer")
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name}: must be greater than 0")
        kwargs[key] = value
    return cls(**kwargs)


def load_edge_config(path: Path | None = None) -> EdgeConfig:
    """Read the YAML file (default: <repo root>/config/edge.yaml) and check it."""
    if path is None:
        path = Path(__file__).resolve().parents[2] / "config" / "edge.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top level must be a mapping")  # noqa: TRY004

    gestures = _build("gestures", raw, GestureParams)
    fsm = _build("fsm", raw, FsmParams)
    perception = _build("perception", raw, PerceptionParams)
    live = _build("live", raw, LiveParams)
    if fsm.enter <= fsm.leave:
        raise ValueError("fsm.enter must be greater than fsm.leave")
    if fsm.min_hold_ratio > 1:
        raise ValueError("fsm.min_hold_ratio must be at most 1")
    return EdgeConfig(gestures=gestures, fsm=fsm, perception=perception, live=live)
