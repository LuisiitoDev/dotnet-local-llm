import json

import numpy as np
import pytest

from bench.report import (
    main,
    markdown_table,
    parse_powermetrics,
    parse_swapusage,
    summarize,
)


def test_summarize_uses_linear_percentiles() -> None:
    values = [10, 20, 30, 40]

    result = summarize(values)

    assert result["n"] == 4
    assert result["mean"] == 25
    assert result["p50"] == np.percentile(values, 50, method="linear")
    assert result["p95"] == np.percentile(values, 95, method="linear")
    assert result["max"] == 40


def test_summarize_rejects_empty_values() -> None:
    with pytest.raises(ValueError):
        summarize([])


def test_parse_powermetrics_reads_power_not_residency() -> None:
    text = (
        "ANE Power: 12 mW\nGPU Power: 4 mW\nGPU HW active residency: 20%\n"
        "ANE Power: 18 mW\nGPU Power: 8 mW\nANE Power: 30 mW\nGPU Power: 10 mW"
    )

    assert parse_powermetrics(text) == {
        "samples": 3,
        "ane_mw_mean": 20.0,
        "ane_mw_max": 30.0,
        "gpu_mw_mean": pytest.approx(22 / 3),
        "gpu_mw_max": 10.0,
    }
    empty = parse_powermetrics("CPU Power: 100 mW\nGPU HW active residency: 20%")
    assert empty == {
        "samples": 0,
        **dict.fromkeys(("ane_mw_mean", "ane_mw_max", "gpu_mw_mean", "gpu_mw_max")),
    }


def test_parse_powermetrics_counts_first_gpu_line_per_sample() -> None:
    text = """Some preamble before the first sample
*** Sampled system activity (Fri Dec 12 10:00:00 2026 +0100) (1003.21ms elapsed) ***

**** Processor usage ****
CPU Power: 150 mW
GPU Power: 1000 mW
ANE Power: 200 mW
Combined Power (CPU + GPU + ANE): 1350 mW

**** GPU usage ****
GPU HW active residency:  45.20% (900 MHz: 45%)
GPU Power: 1500 mW
*** Sampled system activity (Fri Dec 12 10:00:01 2026 +0100) (1000.87ms elapsed) ***

**** Processor usage ****
CPU Power: 170 mW
GPU Power: 3000 mW
ANE Power: 400 mW
Combined Power (CPU + GPU + ANE): 3570 mW

**** GPU usage ****
GPU HW active residency:  80.10% (900 MHz: 80%)
GPU Power: 2000 mW
"""

    parsed = parse_powermetrics(text)

    assert parsed["samples"] == 2
    assert parsed["ane_mw_mean"] == 300.0
    assert parsed["ane_mw_max"] == 400.0
    assert parsed["gpu_mw_mean"] == 2000.0
    assert parsed["gpu_mw_max"] == 3000.0


def test_parse_swapusage_converts_gigabytes_to_megabytes() -> None:
    text = """vm.swapusage: total = 2048.00M  used = 12.50M  free = 2035.50M (encrypted)
vm.swapusage: total = 2.00G  used = 1.50G  free = 0.50G (encrypted)
"""

    assert parse_swapusage(text) == [12.5, 1536.0]


def test_markdown_table_orders_rest_and_runs_and_ignores_subfolders(tmp_path) -> None:
    (tmp_path / "rest.power.txt").write_text("ANE Power: 10 mW\nGPU Power: 3 mW\n")
    for name, frames in (("z-run", 20), ("a-run", 10)):
        result = {
            "frames": frames,
            "fps_actual": 15.0,
            "total_ms": {"p50": 10.0, "p95": 20.0, "max": 30.0},
            "pass": name == "a-run",
        }
        (tmp_path / f"{name}.json").write_text(json.dumps(result), encoding="utf-8")
    (tmp_path / "a-run.power.txt").write_text("ANE Power: 12 mW\nGPU Power: 4 mW\n")
    (tmp_path / "a-run.swap.txt").write_text(
        "vm.swapusage: total = 20M used = 2M free = 18M\n"
        "vm.swapusage: total = 20M used = 3M free = 17M\n",
        encoding="utf-8",
    )
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "ignored.json").write_text("{}", encoding="utf-8")
    table = markdown_table(tmp_path)

    assert table.startswith("| run | frames | FPS |")
    assert table.splitlines()[2:] == [
        "| rest | — | — | — | — | — | 10.0 | 3.0 | — | — |",
        "| a-run | 10 | 15.0 | 10.0 | 20.0 | 30.0 | 12.0 | 4.0 | 2.0→3.0 | pass |",
        "| z-run | 20 | 15.0 | 10.0 | 20.0 | 30.0 | — | — | — | fail |",
    ]


def test_main_handles_missing_empty_and_valid_directories(tmp_path, capsys) -> None:
    missing, empty = tmp_path / "missing", tmp_path / "empty"
    empty.mkdir()
    for path in (missing, empty):
        assert main([str(path)]) == 2
        assert capsys.readouterr().err.count("\n") == 1

    (empty / "rest.power.txt").write_text("ANE Power: 5 mW\n", encoding="utf-8")
    assert main([str(empty)]) == 0
    assert "| rest |" in capsys.readouterr().out
