from __future__ import annotations

import re
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from edge.edge_sensor.perception import backends
from edge.edge_sensor.perception.pose_yolo import NUM_KPTS, postprocess


class FakeSession:
    def __init__(self, active: list[str] | None = None) -> None:
        self.active = active or ["CoreMLExecutionProvider", "CPUExecutionProvider"]
        self.input = SimpleNamespace(name="images")
        self.output = np.zeros((1, 56, 4), dtype=np.float16)

    def get_providers(self) -> list[str]:
        return self.active

    def get_inputs(self) -> list[SimpleNamespace]:
        return [self.input]

    def run(self, _outputs: object, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
        assert inputs["images"].shape == (1, 3, 640, 640)
        return [self.output]


def install_ort(monkeypatch: pytest.MonkeyPatch, session: FakeSession) -> list[dict]:
    captured: list[dict] = []

    class SessionOptions:
        log_severity_level = 2

    def create_session(path: str, **kwargs: object) -> FakeSession:
        captured.append({"path": path, **kwargs})
        return session

    fake = ModuleType("onnxruntime")
    fake.get_available_providers = lambda: [
        "CoreMLExecutionProvider",
        "CPUExecutionProvider",
    ]
    fake.SessionOptions = SessionOptions
    fake.InferenceSession = create_session
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)
    return captured


@pytest.mark.parametrize(
    ("name", "units"),
    [
        ("ort-coreml-all", "ALL"),
        ("ort-coreml-ane", "CPUAndNeuralEngine"),
        ("ort-coreml-gpu", "CPUAndGPU"),
        ("ort-coreml-cpu", "CPUOnly"),
    ],
)
def test_make_ort_backend_uses_requested_coreml_options(
    tmp_path, monkeypatch: pytest.MonkeyPatch, name: str, units: str
) -> None:
    model = tmp_path / "pose.onnx"
    model.touch()
    session = FakeSession()
    captured = install_ort(monkeypatch, session)

    backend = backends.make_backend(name, model)

    assert backend.name == name
    assert captured[0]["providers"] == [
        (
            "CoreMLExecutionProvider",
            {
                "ModelFormat": "MLProgram",
                "RequireStaticInputShapes": "1",
                "MLComputeUnits": units,
                "ProfileComputePlan": "0",
            },
        ),
        "CPUExecutionProvider",
    ]
    assert captured[0]["sess_options"].log_severity_level == 2


def test_profile_compute_plan_sets_ep_and_session_options(
    tmp_path, monkeypatch
) -> None:
    model = tmp_path / "pose.onnx"
    model.touch()
    captured = install_ort(monkeypatch, FakeSession())

    backends.make_backend("ort-coreml-ane", model, profile_compute_plan=True)

    assert captured[0]["providers"][0][1]["ProfileComputePlan"] == "1"
    assert captured[0]["sess_options"].log_severity_level == 1


@pytest.mark.parametrize(
    "available,active",
    [([], None), (["CoreMLExecutionProvider"], ["CPUExecutionProvider"])],
)
def test_coreml_provider_must_be_available_and_active(
    tmp_path, monkeypatch, available: list[str], active: list[str] | None
) -> None:
    model = tmp_path / "pose.onnx"
    model.touch()
    session = FakeSession(active or ["CoreMLExecutionProvider"])
    install_ort(monkeypatch, session)
    fake = sys.modules["onnxruntime"]
    fake.get_available_providers = lambda: available

    with pytest.raises(RuntimeError):
        backends.make_backend("ort-coreml-all", model)


def test_errors_name_valid_backends_and_missing_path(tmp_path) -> None:
    with pytest.raises(ValueError, match="ort-coreml-all.*mlpackage-ane"):
        backends.make_backend("unknown", tmp_path / "model")
    missing = tmp_path / "missing.onnx"
    with pytest.raises(FileNotFoundError, match=re.escape(str(missing))):
        backends.make_backend("ort-coreml-all", missing)


def test_infer_output_round_trips_through_postprocess(tmp_path, monkeypatch) -> None:
    model = tmp_path / "pose.onnx"
    model.touch()
    session = FakeSession()
    install_ort(monkeypatch, session)
    backend = backends.make_backend("ort-coreml-all", model)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    _, meta = backend.infer(frame)
    scale, pad_x, pad_y = meta
    row = np.zeros((56, 1), dtype=np.float32)
    row[0, 0], row[1, 0], row[2, 0], row[3, 0], row[4, 0] = 320, 320, 100, 100, 0.9
    points = np.column_stack(
        [
            np.linspace(200, 400, NUM_KPTS),
            np.linspace(150, 300, NUM_KPTS),
            np.full(NUM_KPTS, 0.9),
        ]
    )
    points[:, 0] = points[:, 0] * scale + pad_x
    points[:, 1] = points[:, 1] * scale + pad_y
    row[5:, 0] = points.reshape(-1)
    session.output = row[np.newaxis]

    output, meta = backend.infer(frame)
    assert output.dtype == np.float32
    assert output.shape == (1, 56, 1)
    persons = postprocess(output, meta, frame.shape)
    np.testing.assert_allclose(
        persons[0]["keypoints"][:, :2],
        np.column_stack(
            [np.linspace(200, 400, NUM_KPTS), np.linspace(150, 300, NUM_KPTS)]
        ),
        atol=1,
    )


def test_infer_rejects_wrong_output_shape(tmp_path, monkeypatch) -> None:
    model = tmp_path / "pose.onnx"
    model.touch()
    session = FakeSession()
    session.output = np.zeros((1, 10, 3), dtype=np.float32)
    install_ort(monkeypatch, session)
    backend = backends.make_backend("ort-coreml-all", model)

    with pytest.raises(ValueError, match="(1, 56, N)"):
        backend.infer(np.zeros((480, 640, 3), dtype=np.uint8))


def test_mlpackage_checks_path_then_imports_backend(tmp_path, monkeypatch) -> None:
    path = tmp_path / "model.mlpackage"
    path.touch()
    sentinel = object()
    module = ModuleType("coreml_backend")
    module.CoreMLBackend = lambda model_path: (sentinel, model_path)
    monkeypatch.setitem(
        sys.modules, "edge.edge_sensor.perception.coreml_backend", module
    )

    assert backends.make_backend("mlpackage-ane", path) == (sentinel, path)
    with pytest.raises(FileNotFoundError):
        backends.make_backend("mlpackage-ane", tmp_path / "missing.mlpackage")
