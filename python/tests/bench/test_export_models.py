from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import ClassVar

import pytest

from bench import export_models as em


class FakeYOLO:
    calls: ClassVar[list[tuple[str, dict[str, object]]]] = []
    weights_seen: ClassVar[list[str]] = []

    def __init__(self, weights: str) -> None:
        FakeYOLO.weights_seen.append(weights)

    def export(self, **kwargs: object) -> str:
        FakeYOLO.calls.append((str(kwargs["format"]), kwargs))
        export_dir = Path(FakeYOLO.weights_seen[-1]).parent
        export_dir.mkdir(parents=True, exist_ok=True)
        if kwargs["format"] == "onnx":
            path = export_dir / "yolov8n-pose.onnx"
            path.write_bytes(b"onnx")
        else:
            path = export_dir / "yolov8n-pose.mlpackage"
            path.mkdir()
            (path / "Manifest.json").write_text("{}")
        return str(path)


@pytest.fixture
def fake_ultralytics(monkeypatch: pytest.MonkeyPatch) -> type[FakeYOLO]:
    FakeYOLO.calls = []
    FakeYOLO.weights_seen = []
    module = types.ModuleType("ultralytics")
    module.YOLO = FakeYOLO  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ultralytics", module)
    return FakeYOLO


def test_export_models_calls_ultralytics_and_moves_outputs(
    tmp_path: Path, fake_ultralytics: type[FakeYOLO]
) -> None:
    weights = tmp_path / "w" / "yolov8n-pose.pt"
    out_dir = tmp_path / "out" / "models"

    onnx_path, coreml_path = em.export_models(weights, out_dir)

    assert fake_ultralytics.weights_seen == [str(weights)]
    assert fake_ultralytics.calls[0] == (
        "onnx",
        {"format": "onnx", "imgsz": 640, "nms": False},
    )
    assert fake_ultralytics.calls[1] == (
        "coreml",
        {"format": "coreml", "imgsz": 640, "half": True, "nms": False},
    )
    assert onnx_path == out_dir / "yolov8n-pose.onnx"
    assert coreml_path == out_dir / "yolov8n-pose.mlpackage"
    assert onnx_path.read_bytes() == b"onnx"
    assert (coreml_path / "Manifest.json").is_file()
    assert not (tmp_path / "w" / "yolov8n-pose.onnx").exists()


def test_main_existing_target_exits_2_without_export(
    tmp_path: Path, fake_ultralytics: type[FakeYOLO], capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "yolov8n-pose.onnx").write_bytes(b"old")

    code = em.main(["--weights", "w.pt", "--out-dir", str(tmp_path)])

    assert code == 2
    assert fake_ultralytics.calls == []
    assert str(tmp_path / "yolov8n-pose.onnx") in capsys.readouterr().err
    assert (tmp_path / "yolov8n-pose.onnx").read_bytes() == b"old"


def test_main_missing_ultralytics_exits_2_with_pip_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(sys.modules, "ultralytics", None)

    code = em.main(["--out-dir", str(tmp_path / "models")])

    assert code == 2
    assert "pip install ultralytics" in capsys.readouterr().err


def test_main_exports_with_defaults_and_creates_out_dir(
    tmp_path: Path, fake_ultralytics: type[FakeYOLO], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    code = em.main([])

    assert code == 0
    assert fake_ultralytics.weights_seen == ["yolov8n-pose.pt"]
    assert (tmp_path / "models" / "yolov8n-pose.onnx").is_file()
    assert (tmp_path / "models" / "yolov8n-pose.mlpackage").is_dir()
