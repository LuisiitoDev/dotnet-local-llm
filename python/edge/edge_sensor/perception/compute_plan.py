"""Count where Core ML would run each op of an .mlpackage (MLComputePlan, macOS only).

Usage:
    python -m edge.edge_sensor.perception.compute_plan models/yolov8n-pose.mlpackage

coremltools is imported inside the functions, so this module imports on any OS.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

COMPUTE_UNITS = ("CPU_AND_NE", "ALL", "CPU_AND_GPU", "CPU_ONLY")
DEVICE_KEYS = ("ane", "gpu", "cpu", "none")


def _iter_ops(operations: Any) -> Iterator[Any]:
    """Yields every op, descending into nested blocks (e.g. inside control flow)."""
    for op in operations:
        yield op
        for block in getattr(op, "blocks", None) or []:
            yield from _iter_ops(block.operations)


def _device_key(usage: Any) -> str:
    name = type(usage.preferred_compute_device).__name__
    if "NeuralEngine" in name:
        return "ane"
    if "GPU" in name:
        return "gpu"
    if "CPU" in name:
        return "cpu"
    raise RuntimeError(f"unknown compute device in compute plan: {name}")


def op_devices(
    mlpackage_path: Path, compute_units: str = "CPU_AND_NE"
) -> dict[str, int]:
    """Returns how many ops Core ML prefers on ane, gpu and cpu; none = no usage info."""
    if compute_units not in COMPUTE_UNITS:
        raise ValueError(
            f"compute_units must be one of {COMPUTE_UNITS}, got {compute_units!r}"
        )

    import coremltools
    from coremltools.models import MLModel
    from coremltools.models.compute_plan import MLComputePlan

    cu = getattr(coremltools.ComputeUnit, compute_units)
    # Keep the MLModel referenced: freeing it deletes the temporary .mlmodelc before the load.
    model = MLModel(str(mlpackage_path), compute_units=cu)
    compiled = model.get_compiled_model_path()
    plan = MLComputePlan.load_from_path(path=compiled, compute_units=cu)
    main = plan.model_structure.program.functions["main"]

    counts = dict.fromkeys(DEVICE_KEYS, 0)
    for op in _iter_ops(main.block.operations):
        usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
        counts["none" if usage is None else _device_key(usage)] += 1
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Count ops per Core ML compute device."
    )
    parser.add_argument("path", type=Path, help="path to the .mlpackage")
    parser.add_argument("--compute-units", default="CPU_AND_NE", choices=COMPUTE_UNITS)
    args = parser.parse_args(argv)

    if not args.path.exists():
        print(f"path not found: {args.path}", file=sys.stderr)
        return 2

    d = op_devices(args.path, args.compute_units)
    print(f"ane={d['ane']} gpu={d['gpu']} cpu={d['cpu']} none={d['none']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
