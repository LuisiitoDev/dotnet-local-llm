"""Pose inference backends used by the phase-zero comparison bench."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

BACKENDS: tuple[str, ...] = (
    "ort-coreml-all",
    "ort-coreml-ane",
    "ort-coreml-gpu",
    "ort-coreml-cpu",
    "mlpackage-ane",
)

_COMPUTE_UNITS = {
    "ort-coreml-all": "ALL",
    "ort-coreml-ane": "CPUAndNeuralEngine",
    "ort-coreml-gpu": "CPUAndGPU",
    "ort-coreml-cpu": "CPUOnly",
}


class PoseBackend(Protocol):
    name: str
    providers: list[str]

    def infer(
        self, frame_bgr: np.ndarray
    ) -> tuple[np.ndarray, tuple[float, int, int]]: ...


class _OrtBackend:
    def __init__(self, name: str, session: object) -> None:
        self.name = name
        self._session = session
        self.providers = session.get_providers()
        self._input_name = session.get_inputs()[0].name

    def infer(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, tuple[float, int, int]]:
        from .pose_yolo import preprocess

        tensor, meta = preprocess(frame_bgr)
        output = np.asarray(
            self._session.run(None, {self._input_name: tensor})[0], dtype=np.float32
        )
        if output.ndim != 3 or output.shape[0] != 1 or output.shape[1] != 56:
            raise ValueError(
                f"Unexpected ORT output shape {output.shape}; expected (1, 56, N)"
            )
        return output, meta


def make_backend(
    name: str, model_path: Path, profile_compute_plan: bool = False
) -> PoseBackend:
    """Create a backend, failing clearly instead of silently changing placement."""
    if name not in BACKENDS:
        raise ValueError(
            f"Unknown backend {name!r}; valid names: {', '.join(BACKENDS)}"
        )
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(model_path)

    if name == "mlpackage-ane":
        from .coreml_backend import CoreMLBackend

        return CoreMLBackend(model_path)

    import onnxruntime as ort

    if "CoreMLExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("CoreMLExecutionProvider is not available")
    options = {
        "ModelFormat": "MLProgram",
        "RequireStaticInputShapes": "1",
        "MLComputeUnits": _COMPUTE_UNITS[name],
        "ProfileComputePlan": "1" if profile_compute_plan else "0",
    }
    session_options = ort.SessionOptions()
    if profile_compute_plan:
        session_options.log_severity_level = 1
    session = ort.InferenceSession(
        str(model_path),
        sess_options=session_options,
        providers=[("CoreMLExecutionProvider", options), "CPUExecutionProvider"],
    )
    if "CoreMLExecutionProvider" not in session.get_providers():
        raise RuntimeError(
            "CoreMLExecutionProvider is not active in the ONNX Runtime session"
        )
    return _OrtBackend(name, session)
