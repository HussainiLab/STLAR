import os
import sys
import subprocess
from pathlib import Path


def run_cmd(args):
    proc = subprocess.run([sys.executable, "-m"] + args, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return proc.returncode, proc.stdout.decode(errors="ignore"), proc.stderr.decode(errors="ignore")


def test_stlar_help_runs():
    code, out, err = run_cmd(["stlar"])
    assert code == 0 or (code == 1 and "usage" in out.lower() + err.lower()), f"Unexpected exit code: {code}\n{out}\n{err}"


def test_hilbert_help_runs():
    code, out, err = run_cmd(["stlar", "hilbert-batch", "--help"])
    # argparse prints help and exits 0
    assert code == 0, f"hilbert-batch --help failed: {code}\n{out}\n{err}"


def test_cli_module_imports():
    # Basic import smoke test to catch obvious import errors
    import importlib
    m = importlib.import_module("hfoGUI.cli")
    assert hasattr(m, "build_parser")


# --- metrics-batch actually processes a file ------------------------------
# Regression: `preset` was once read before it was assigned. Presets that
# request behavior gating now fail closed if no speed data are supplied.

SCORES = (
    "ID#:\tStart Time(ms):\tStop Time(ms):\tSettings File:\n"
    "HIL1\t1000.0\t1050.0\tnone\n"
    "HIL2\t2000.0\t2075.0\tnone\n"
    "HIL3\t3000.0\t3030.0\tnone\n"
)


def _run_metrics(tmp_path, extra):
    scores = tmp_path / "SESSION_HIL.txt"
    scores.write_text(SCORES, encoding="utf-8")
    out = tmp_path / "metrics"
    out.mkdir()
    code, stdout, stderr = run_cmd(
        ["stlar", "metrics-batch", "-f", str(scores), "-o", str(out)] + extra)
    return code, stdout + stderr, out


import pytest  # noqa: E402


@pytest.mark.parametrize("extra,needs_speed", [
    ([], False),
    (["--preset", "LEC"], True),
    (["--behavior-gating"], True),
    (["--preset", "LEC", "--behavior-gating"], True),
])
def test_metrics_batch_handles_missing_speed_safely(tmp_path, extra, needs_speed):
    code, output, out_dir = _run_metrics(tmp_path, extra)
    assert "not associated with a value" not in output
    if needs_speed:
        assert code != 0
        assert "no speed data available" in output
        assert not list(out_dir.glob("*.csv"))
    else:
        assert code == 0, output
        assert list(out_dir.glob("*.csv"))


def test_metrics_batch_warns_on_unknown_preset(tmp_path):
    _, output, _ = _run_metrics(tmp_path, ["--preset", "NOSUCH"])
    assert "not found" in output, f"unknown preset should warn, got:\n{output}"
