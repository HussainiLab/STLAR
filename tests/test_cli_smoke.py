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
# run_metrics_batch() catches per-file exceptions, prints "Error processing ..."
# and carries on, so a totally broken run still EXITS 0. These tests therefore
# assert on stdout and on the output file, never on the return code alone.
#
# Regression: `preset` was read ~20 lines before it was assigned, so every
# invocation without --behavior-gating died with UnboundLocalError. A truthy
# --behavior-gating short-circuited the `or` and hid it, which is why the
# failure looked preset-specific when it was not.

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


@pytest.mark.parametrize("extra,label", [
    ([], "default"),
    (["--preset", "LEC"], "--preset LEC"),
    (["--behavior-gating"], "--behavior-gating"),
    (["--preset", "LEC", "--behavior-gating"], "both"),
])
def test_metrics_batch_processes_without_error(tmp_path, extra, label):
    code, output, out_dir = _run_metrics(tmp_path, extra)

    assert "Error processing" not in output, (
        f"metrics-batch ({label}) failed internally while still exiting {code}:\n{output}")
    assert "not associated with a value" not in output, (
        f"UnboundLocalError regression in metrics-batch ({label}):\n{output}")
    assert list(out_dir.iterdir()), f"metrics-batch ({label}) wrote no output"


def test_metrics_batch_warns_on_unknown_preset(tmp_path):
    _, output, _ = _run_metrics(tmp_path, ["--preset", "NOSUCH"])
    assert "not found" in output, f"unknown preset should warn, got:\n{output}"
