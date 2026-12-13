from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from edge.edge_sensor.perception import backends


class FakeModel:
    def __init__(self, input_type: str = "imageType") -> None:
        self.input_type = input_type
        self.output = np.zeros((1, 56, 7), dtype=np.float16)
        self.inputs: dict[str, object] | None = None

    def get_spec(self) -> SimpleNamespace:
        input_desc = SimpleNamespace(
            name="image",
            type=SimpleNamespace(WhichOneof=lambda _kind: self.input_type),
        )
        return SimpleNamespace(
            description=SimpleNamespace(
                input=[input_desc], output=[SimpleNamespace(name="poses")]
            )
        )

    def predict(self, inputs: dict[str, object]) -> dict[str, np.ndarray]:
        self.inputs = inputs
        return {"poses": self.output}


def install_fakes(
    monkeypatch: pytest.MonkeyPatch, model: FakeModel
) -> list[dict[str, object]]:
    calls: list[dict[str, object]] = []

    def make_model(path: str, *, compute_units: str) -> FakeModel:
        calls.append({"path": path, "compute_units": compute_units})
        return model

    coreml = ModuleType("coremltools")
    coreml.ComputeUnit = SimpleNamespace(CPU_AND_NE="CPU_AND_NE")
    coreml.models = SimpleNamespace(MLModel=make_model)
    monkeypatch.setitem(sys.modules, "coremltools", coreml)

    pil = ModuleType("PIL")
    image_module = ModuleType("PIL.Image")
    image_module.fromarray = lambda image: ("PIL.Image", image)
    pil.Image = image_module
    monkeypatch.setitem(sys.modules, "PIL", pil)
    monkeypatch.setitem(sys.modules, "PIL.Image", image_module)
    return calls


@pytest.mark.parametrize("input_type", ["imageType", "multiArrayType"])
def test_mlpackage_backend_infers_with_expected_input(
    tmp_path, monkeypatch: pytest.MonkeyPatch, input_type: str
) -> None:
    model_path = tmp_path / "pose.mlpackage"
    model_path.touch()
    model = FakeModel(input_type)
    calls = install_fakes(monkeypatch, model)

    backend = backends.make_backend("mlpackage-ane", model_path)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    output, meta = backend.infer(frame)

    assert calls == [{"path": str(model_path), "compute_units": "CPU_AND_NE"}]
    assert backend.name == "mlpackage-ane"
    assert backend.providers == ["CoreML:CPU_AND_NE"]
    assert output.dtype == np.float32
    assert output.shape == (1, 56, 7)
    if input_type == "imageType":
        value = model.inputs["image"]
        assert value[0] == "PIL.Image"
        assert value[1].shape == (640, 640, 3)
    else:
        assert model.inputs["image"].shape == (1, 3, 640, 640)
    assert meta == (1.0, 0, 80)


def test_wrong_output_shape_raises_value_error(tmp_path, monkeypatch) -> None:
    model_path = tmp_path / "pose.mlpackage"
    model_path.touch()
    model = FakeModel("multiArrayType")
    model.output = np.zeros((56, 7), dtype=np.float16)
    install_fakes(monkeypatch, model)

    backend = backends.make_backend("mlpackage-ane", model_path)

    with pytest.raises(ValueError, match=r"expected \(1, 56, N\)"):
        backend.infer(np.zeros((480, 640, 3), dtype=np.uint8))
