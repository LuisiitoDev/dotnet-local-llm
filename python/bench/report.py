"""Summarize benchmark results and accompanying power/swap captures."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections.abc import Sequence
from pathlib import Path

_POWER_PATTERNS = {
    "ane": re.compile(r"^ANE Power:\s*(\d+(?:\.\d+)?)\s*mW\b", re.MULTILINE),
    "gpu": re.compile(r"^GPU Power:\s*(\d+(?:\.\d+)?)\s*mW\b", re.MULTILINE),
}
_SAMPLE_HEADER = re.compile(r"^\*\*\* Sampled system activity", re.MULTILINE)
_SWAP_PATTERN = re.compile(
    r"^vm\.swapusage:.*?\bused\s*=\s*(\d+(?:\.\d+)?)\s*([MG])\b",
    re.MULTILINE,
)


def summarize(values_ms: Sequence[float]) -> dict[str, float]:
    """Return count, latency percentiles, maximum, and mean for measurements."""
    if not values_ms:
        raise ValueError("cannot summarize an empty sequence")

    import numpy as np

    p50, p95 = np.percentile(values_ms, [50, 95], method="linear")
    return {
        "n": len(values_ms),
        "p50": float(p50),
        "p95": float(p95),
        "max": float(max(values_ms)),
        "mean": float(statistics.fmean(values_ms)),
    }


def parse_powermetrics(text: str) -> dict[str, float | int | None]:
    """Parse ANE and GPU power samples from powermetrics output.

    With sample headers, each header starts a sample and only the first ANE and
    first GPU line of that sample count. Without headers, every matching line counts.
    """
    headers = [match.start() for match in _SAMPLE_HEADER.finditer(text)]
    values: dict[str, list[float]] = {device: [] for device in _POWER_PATTERNS}
    if headers:
        ends = headers[1:] + [len(text)]
        samples = 0
        for start, end in zip(headers, ends):
            block = text[start:end]
            found = False
            for device, pattern in _POWER_PATTERNS.items():
                match = pattern.search(block)
                if match:
                    values[device].append(float(match.group(1)))
                    found = True
            samples += found
    else:
        for device, pattern in _POWER_PATTERNS.items():
            values[device] = [float(value) for value in pattern.findall(text)]
        samples = len(values["ane"])

    parsed: dict[str, float | int | None] = {"samples": samples}
    for device, device_values in values.items():
        parsed[f"{device}_mw_mean"] = (
            statistics.fmean(device_values) if device_values else None
        )
        parsed[f"{device}_mw_max"] = max(device_values) if device_values else None
    return parsed


def parse_swapusage(text: str) -> list[float]:
    """Return swap used in MB from each sysctl vm.swapusage output line."""
    return [
        float(value) * (1024 if unit == "G" else 1)
        for value, unit in _SWAP_PATTERN.findall(text)
    ]


def _number(value: object) -> str:
    if isinstance(value, bool):
        return "—"
    if isinstance(value, int):
        return str(value)
    return f"{value:.1f}" if isinstance(value, float) else "—"


def _power_mean(path: Path | None, device: str) -> str:
    if path is None:
        return "—"
    return _number(
        parse_powermetrics(path.read_text(encoding="utf-8"))[f"{device}_mw_mean"]
    )


def _swap_range(path: Path | None) -> str:
    if path is None:
        return "—"
    values = parse_swapusage(path.read_text(encoding="utf-8"))
    if not values:
        return "—"
    end = _number(values[-1]) if len(values) > 1 else "—"
    return f"{_number(values[0])}→{end}"


def _run_row(result_path: Path, results_dir: Path) -> list[str]:
    result = json.loads(result_path.read_text(encoding="utf-8"))
    total = result.get("total_ms", {})
    power_path = results_dir / f"{result_path.stem}.power.txt"
    swap_path = results_dir / f"{result_path.stem}.swap.txt"
    return [
        result_path.stem,
        _number(result.get("frames")),
        _number(result.get("fps_actual")),
        _number(total.get("p50")),
        _number(total.get("p95")),
        _number(total.get("max")),
        _power_mean(power_path if power_path.is_file() else None, "ane"),
        _power_mean(power_path if power_path.is_file() else None, "gpu"),
        _swap_range(swap_path if swap_path.is_file() else None),
        ("pass" if result.get("pass") else "fail") if "pass" in result else "—",
    ]


def markdown_table(results_dir: Path) -> str:
    """Build the markdown report for the direct result files in a directory."""
    result_paths = sorted(results_dir.glob("*.json"), key=lambda path: path.name)
    rest_path = results_dir / "rest.power.txt"
    if not result_paths and not rest_path.is_file():
        raise ValueError(f"no result JSON files or rest.power.txt in {results_dir}")

    headers = [
        "run",
        "frames",
        "FPS",
        "p50 ms",
        "p95 ms",
        "max ms",
        "ANE mW",
        "GPU mW",
        "swap MB start→end",
        "pass",
    ]
    rows: list[list[str]] = []
    if rest_path.is_file():
        rows.append(
            [
                "rest",
                "—",
                "—",
                "—",
                "—",
                "—",
                _power_mean(rest_path, "ane"),
                _power_mean(rest_path, "gpu"),
                "—",
                "—",
            ]
        )
    rows.extend(_run_row(path, results_dir) for path in result_paths)
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
            *("| " + " | ".join(row) + " |" for row in rows),
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Report benchmark results.")
    parser.add_argument(
        "results_dir", nargs="?", type=Path, default=Path("bench/results")
    )
    args = parser.parse_args(argv)
    if not args.results_dir.is_dir():
        print(f"results directory not found: {args.results_dir}", file=sys.stderr)
        return 2
    if (
        not list(args.results_dir.glob("*.json"))
        and not (args.results_dir / "rest.power.txt").is_file()
    ):
        print(
            f"no result JSON files or rest.power.txt in {args.results_dir}",
            file=sys.stderr,
        )
        return 2
    print(markdown_table(args.results_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
