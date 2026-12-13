import sys
import weakref
from types import ModuleType, SimpleNamespace

import pytest

from edge.edge_sensor.perception import compute_plan
from edge.edge_sensor.perception.compute_plan import main, op_devices


class NeuralEngineComputeDevice: ...


class GPUComputeDevice: ...


class CPUComputeDevice: ...


class Op:
    def __init__(self, device=None, blocks=None, has_usage=True):
        self.blocks = blocks or []
        self.device = device
        self.has_usage = has_usage


class FakePlan:
    def __init__(self, operations):
        self.model_structure = SimpleNamespace(
            program=SimpleNamespace(
                functions={
                    "main": SimpleNamespace(
                        block=SimpleNamespace(operations=operations)
                    )
                }
            )
        )

    def get_compute_device_usage_for_mlprogram_operation(self, op):
        if not op.has_usage:
            return None
        return SimpleNamespace(preferred_compute_device=op.device)


def _fake_coremltools(monkeypatch, operations, calls):
    class FakeMLModel:
        def __init__(self, path, compute_units):
            calls["model"] = (path, compute_units)
            calls["model_ref"] = weakref.ref(self)

        def get_compiled_model_path(self):
            return "/compiled/model.mlmodelc"

    class FakeMLComputePlan:
        @staticmethod
        def load_from_path(path, compute_units):
            # Real coremltools deletes the temporary .mlmodelc when its MLModel is freed.
            assert calls["model_ref"]() is not None, "MLModel freed before load"
            calls["plan"] = (path, compute_units)
            return FakePlan(operations)

    units = {
        name: f"unit:{name}"
        for name in ("CPU_AND_NE", "ALL", "CPU_AND_GPU", "CPU_ONLY")
    }
    coremltools = ModuleType("coremltools")
    coremltools.ComputeUnit = SimpleNamespace(**units)
    models = ModuleType("coremltools.models")
    models.MLModel = FakeMLModel
    plan_mod = ModuleType("coremltools.models.compute_plan")
    plan_mod.MLComputePlan = FakeMLComputePlan
    monkeypatch.setitem(sys.modules, "coremltools", coremltools)
    monkeypatch.setitem(sys.modules, "coremltools.models", models)
    monkeypatch.setitem(sys.modules, "coremltools.models.compute_plan", plan_mod)


def test_op_devices_counts_every_op_including_nested_and_constants(
    monkeypatch, tmp_path
):
    nested = Op(
        blocks=[
            SimpleNamespace(
                operations=[
                    Op(device=NeuralEngineComputeDevice()),
                    Op(device=GPUComputeDevice()),
                ]
            )
        ]
    )
    operations = [
        Op(has_usage=False),  # const without usage info
        Op(device=NeuralEngineComputeDevice(), blocks=nested.blocks),
        Op(device=CPUComputeDevice()),
        Op(has_usage=False),
    ]
    calls: dict = {}
    _fake_coremltools(monkeypatch, operations, calls)
    path = tmp_path / "m.mlpackage"

    counts = op_devices(path, compute_units="CPU_AND_NE")

    assert counts == {"ane": 2, "gpu": 1, "cpu": 1, "none": 2}
    assert calls["model"] == (str(path), "unit:CPU_AND_NE")
    assert calls["plan"] == ("/compiled/model.mlmodelc", "unit:CPU_AND_NE")


@pytest.mark.parametrize("bad", ["GPU", "cpu_only", "", "CPU_AND_NE "])
def test_invalid_compute_units_raise_before_coremltools_is_touched(
    monkeypatch, tmp_path, bad
):
    monkeypatch.setitem(
        sys.modules, "coremltools", None
    )  # import would raise ImportError
    with pytest.raises(ValueError):
        op_devices(tmp_path / "m.mlpackage", compute_units=bad)


def test_cli_prints_counts_and_exits_zero(monkeypatch, tmp_path, capsys):
    model = tmp_path / "m.mlpackage"
    model.mkdir()
    seen = {}

    def fake_op_devices(path, compute_units):
        seen["args"] = (path, compute_units)
        return {"ane": 3, "gpu": 0, "cpu": 4, "none": 5}

    monkeypatch.setattr(compute_plan, "op_devices", fake_op_devices)

    assert main([str(model)]) == 0
    assert capsys.readouterr().out == "ane=3 gpu=0 cpu=4 none=5\n"
    assert seen["args"] == (model, "CPU_AND_NE")


def test_cli_missing_path_exits_two_with_one_line_message(tmp_path, capsys):
    missing = tmp_path / "nope.mlpackage"

    assert main([str(missing)]) == 2
    err = capsys.readouterr().err
    assert err.count("\n") == 1
    assert "not found" in err
