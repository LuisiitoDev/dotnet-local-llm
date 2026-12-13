"""Core ML backend for the exported pose mlpackage."""

from __future__ import annotations

from pathlib import Path

import numpy as np


class CoreMLBackend:
    """Run a Core ML model using the CPU and Neural Engine."""

    def __init__(self, model_path: Path) -> None:
        import coremltools as ct

        self.name = "mlpackage-ane"
        self.providers = ["CoreML:CPU_AND_NE"]
        self._model = ct.models.MLModel(
            str(model_path), compute_units=ct.ComputeUnit.CPU_AND_NE
        )
        spec = self._model.get_spec()
        self._input = spec.description.input[0]
        self._output_name = spec.description.output[0].name
        self._input_name = self._input.name
        self._image_input = self._input.type.WhichOneof("Type") == "imageType"

    def infer(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, tuple[float, int, int]]:
        from .pose_yolo import letterbox, preprocess

        if self._image_input:
            import PIL.Image

            image, meta = letterbox(frame_bgr)
            image = image[:, :, ::-1]
            value = PIL.Image.fromarray(np.ascontiguousarray(image))
        else:
            value, meta = preprocess(frame_bgr)

        prediction = self._model.predict({self._input_name: value})[self._output_name]
        output = np.asarray(prediction, dtype=np.float32)
        if output.ndim != 3 or output.shape[0] != 1 or output.shape[1] != 56:
            raise ValueError(
                f"Unexpected Core ML output shape {output.shape}; expected (1, 56, N)"
            )
        return output, meta
