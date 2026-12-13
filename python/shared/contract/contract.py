"""gesture.confirmed event contract (spec US-06). Standard library only."""

import re
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

SCHEMA_VERSION = "1.2"
GESTURE_CONFIRMED = "gesture.confirmed"
GESTURE_NAMES = ("wave", "hand_raised", "arms_crossed")
SIDES = ("left", "right", "both")

_OCCURRED_AT = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$")
_TOP = (
    "schema_version",
    "event_id",
    "event_type",
    "occurred_at",
    "source",
    "gesture",
    "person_bbox",
)
_SOURCE = ("node_id", "camera_id", "seq")
_GESTURE = ("name", "side", "confidence", "hold_ms")
_BBOX = ("x", "y", "w", "h", "normalized")


def utc_iso(dt: datetime) -> str:
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError("occurred_at: datetime must be timezone-aware")
    return dt.astimezone(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def make_gesture_confirmed(
    *,
    event_id: str,
    occurred_at: datetime,
    node_id: str,
    camera_id: str,
    seq: int,
    name: str,
    side: str,
    confidence: float,
    hold_ms: int,
    bbox: tuple[float, float, float, float],
) -> dict[str, Any]:
    event: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "event_id": event_id,
        "event_type": GESTURE_CONFIRMED,
        "occurred_at": utc_iso(occurred_at),
        "source": {"node_id": node_id, "camera_id": camera_id, "seq": seq},
        "gesture": {
            "name": name,
            "side": side,
            "confidence": round(confidence, 3),
            "hold_ms": hold_ms,
        },
        "person_bbox": {
            **{k: round(v, 4) for k, v in zip("xywh", bbox, strict=True)},
            "normalized": True,
        },
    }
    validate_gesture_confirmed(event)
    return event


def _keys(obj: Any, expected: tuple[str, ...], path: str) -> None:
    if not isinstance(obj, Mapping):
        raise ValueError(f"{path or 'event'}: must be an object")  # noqa: TRY004 (spec: ValueError)
    prefix = f"{path}." if path else ""
    for key in expected:
        if key not in obj:
            raise ValueError(f"{prefix}{key}: missing")
    for key in obj:
        if key not in expected:
            raise ValueError(f"{prefix}{key}: unexpected key")


def _is_uuid4(value: Any) -> bool:
    try:
        return (
            isinstance(value, str)
            and uuid.UUID(value).version == 4
            and str(uuid.UUID(value)) == value
        )
    except ValueError:
        return False


def _unit(value: Any, path: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not 0 <= value <= 1
    ):
        raise ValueError(f"{path}: must be a number in [0, 1]")


def validate_gesture_confirmed(event: Mapping[str, Any]) -> None:
    """Raise ValueError (message starts with the dotted field path) if event breaks the contract."""
    _keys(event, _TOP, "")
    if event["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"schema_version: must be {SCHEMA_VERSION!r}")
    if not _is_uuid4(event["event_id"]):
        raise ValueError("event_id: must be a canonical lowercase UUID version 4")
    if event["event_type"] != GESTURE_CONFIRMED:
        raise ValueError(f"event_type: must be {GESTURE_CONFIRMED!r}")
    occurred_at = event["occurred_at"]
    if not isinstance(occurred_at, str) or not _OCCURRED_AT.match(occurred_at):
        raise ValueError("occurred_at: must match YYYY-MM-DDTHH:MM:SS.mmmZ")

    source = event["source"]
    _keys(source, _SOURCE, "source")
    for key in ("node_id", "camera_id"):
        if not isinstance(source[key], str) or not 1 <= len(source[key]) <= 64:
            raise ValueError(f"source.{key}: must be a string of 1 to 64 characters")
    if type(source["seq"]) is not int or source["seq"] < 1:
        raise ValueError("source.seq: must be an integer >= 1")

    gesture = event["gesture"]
    _keys(gesture, _GESTURE, "gesture")
    if gesture["name"] not in GESTURE_NAMES:
        raise ValueError(f"gesture.name: must be one of {GESTURE_NAMES}")
    if gesture["side"] not in SIDES:
        raise ValueError(f"gesture.side: must be one of {SIDES}")
    _unit(gesture["confidence"], "gesture.confidence")
    if type(gesture["hold_ms"]) is not int or gesture["hold_ms"] < 0:
        raise ValueError("gesture.hold_ms: must be an integer >= 0")

    bbox = event["person_bbox"]
    _keys(bbox, _BBOX, "person_bbox")
    for key in ("x", "y", "w", "h"):
        _unit(bbox[key], f"person_bbox.{key}")
    if bbox["normalized"] is not True:
        raise ValueError("person_bbox.normalized: must be true")
