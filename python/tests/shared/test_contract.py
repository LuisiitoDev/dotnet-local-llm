import json
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pytest

from shared.contract.contract import (
    GESTURE_CONFIRMED,
    GESTURE_NAMES,
    SCHEMA_VERSION,
    SIDES,
    make_gesture_confirmed,
    utc_iso,
    validate_gesture_confirmed,
)

SCHEMA = Path(__file__).parents[2] / "shared/contract/events.schema.json"
WHEN = datetime(2026, 12, 12, 18, 20, 5, 412000, tzinfo=UTC)


def example() -> dict:
    return {
        "schema_version": "1.2",
        "event_id": str(uuid.uuid4()),
        "event_type": "gesture.confirmed",
        "occurred_at": "2026-12-12T18:20:05.412Z",
        "source": {"node_id": "mac-mini-m1", "camera_id": "cam0", "seq": 42},
        "gesture": {
            "name": "wave",
            "side": "right",
            "confidence": 0.93,
            "hold_ms": 1500,
        },
        "person_bbox": {"x": 0.23, "y": 0.14, "w": 0.24, "h": 0.83, "normalized": True},
    }


def test_example_validates() -> None:
    validate_gesture_confirmed(example())


_DEL = object()
BAD = [
    ("gesture.name", "jump"),
    ("gesture.side", "up"),
    ("gesture.side", None),
    ("gesture.confidence", 1.2),
    ("gesture.confidence", _DEL),
    ("gesture.hold_ms", -1),
    ("source.seq", 0),
    ("source.seq", True),
    ("occurred_at", "2026-12-12 18:20:05"),
    ("event_id", "not-a-uuid"),
    ("event_id", str(uuid.uuid1())),
    ("extra", 1),
    ("person_bbox", _DEL),
    ("person_bbox.normalized", False),
    ("person_bbox.w", 1.5),
]


@pytest.mark.parametrize(("path", "value"), BAD)
def test_bad_field_names_its_path(path: str, value: object) -> None:
    event = example()
    *parents, last = path.split(".")
    node = event
    for p in parents:
        node = node[p]
    if value is _DEL:
        del node[last]
    else:
        node[last] = value
    with pytest.raises(ValueError) as err:
        validate_gesture_confirmed(event)
    assert str(err.value).startswith(path)


def test_utc_iso() -> None:
    assert utc_iso(WHEN) == "2026-12-12T18:20:05.412Z"
    with pytest.raises(ValueError):
        utc_iso(datetime(2026, 12, 12, 18, 20, 5))


def test_make_keeps_order_and_rounding() -> None:
    ev = make_gesture_confirmed(
        event_id=str(uuid.uuid4()),
        occurred_at=WHEN,
        node_id="mac-mini-m1",
        camera_id="cam0",
        seq=42,
        name="wave",
        side="right",
        confidence=0.93456,
        hold_ms=1500,
        bbox=(0.123456, 0.14, 0.24, 0.83),
    )
    assert list(ev) == list(example())
    assert ev["gesture"]["confidence"] == 0.935
    assert ev["person_bbox"]["x"] == 0.1235
    assert ev["occurred_at"] == "2026-12-12T18:20:05.412Z"


def test_schema_matches_constants() -> None:
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    ev = example()
    props = schema["properties"]
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert schema["additionalProperties"] is False
    assert schema["required"] == list(ev)
    assert props["schema_version"]["const"] == SCHEMA_VERSION
    assert props["event_type"]["const"] == GESTURE_CONFIRMED
    assert props["gesture"]["properties"]["name"]["enum"] == list(GESTURE_NAMES)
    assert props["gesture"]["properties"]["side"]["enum"] == list(SIDES)
    assert props["person_bbox"]["properties"]["normalized"]["const"] is True
    for key in ("source", "gesture", "person_bbox"):
        assert props[key]["additionalProperties"] is False
        assert props[key]["required"] == list(ev[key])
        assert list(props[key]["properties"]) == list(ev[key])
