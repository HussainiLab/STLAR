"""Folder batches must not report success when files fail or are skipped (PI, 2026-12).

Before: a folder batch with failed files printed 'Failed: N' and exited 0, an empty folder exited 0, recordings
without a .set were skipped silently (only --verbose said so) and never counted, and dl-batch without PyTorch
printed a hint and exited 0. Now every folder batch prints a final summary to stderr, writes the failures to
<output>/batch_errors.csv, and exits with the codes defined once in hfoGUI/batch_status.py:
0 all processed, 1 fatal error, 2 usage (argparse), 3 partial failure, 4 nothing processed, 5 missing PyTorch.
"""
import csv
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from _no_torch import NO_TORCH_PRELUDE
from hfoGUI import batch_status as bs

ROOT = Path(__file__).resolve().parents[1]
FS = 4800


def _env():
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    env.update(QT_QPA_PLATFORM="offscreen", MPLBACKEND="Agg")
    return env


def _stlar(*args, pre=""):
    """Run `python -m stlar <args>` in a child process (optionally with `pre` Python executed first)."""
    if pre:
        code = (pre + "\nimport sys\nfrom stlar.__main__ import main_cli\n"
                "sys.argv = ['stlar'] + sys.argv[1:]\nsys.exit(main_cli())")
        cmd = [sys.executable, "-c", code, *map(str, args)]
    else:
        cmd = [sys.executable, "-m", "stlar", *map(str, args)]
    return subprocess.run(cmd, cwd=str(ROOT), env=_env(), capture_output=True, text=True, timeout=600)


def _write_egf(path, seconds=4.0, seed=0):
    rng = np.random.default_rng(seed)
    sig = 2000 * rng.standard_normal(int(FS * seconds))
    hdr = b"trial_date Wednesday, 31 Aug 2016\r\nsample_rate 4800 hz\r\nbytes_per_sample 2\r\ndata_start"
    Path(path).write_bytes(hdr + np.clip(sig, -32000, 32000).astype("<i2").tobytes() + b"\r\ndata_end\r\n")


def _write_set(path):
    Path(path).write_text("ADC_fullscale_mv 1500\r\ngain_ch_16 4000\r\nEEG_ch_1 17\r\nsaveEEG_ch_1 1\r\n",
                          encoding="cp1252")


def _good(d, name, with_set=True, seed=0):
    d.mkdir(parents=True, exist_ok=True)
    _write_egf(d / f"{name}.egf", seed=seed)
    if with_set:
        _write_set(d / f"{name}.set")


def _corrupt(d, name):
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.egf").write_bytes(b"this is not an Axona file")
    _write_set(d / f"{name}.set")


def _errors_csv(out):
    p = Path(out) / "batch_errors.csv"
    assert p.exists(), f"missing {p}"
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ------------------------------------------------------------------------- the scheme itself
def test_exit_code_scheme_is_distinct_and_documented():
    codes = [bs.EXIT_OK, bs.EXIT_ERROR, bs.EXIT_USAGE, bs.EXIT_PARTIAL, bs.EXIT_NOTHING_PROCESSED,
             bs.EXIT_MISSING_DEPENDENCY]
    assert codes == [0, 1, 2, 3, 4, 5]
    assert set(bs.EXIT_CODE_MEANINGS) == set(codes)
    for doc in (ROOT / "README.md", ROOT / "docs" / "CLI_ADVANCED.md"):
        text = doc.read_text(encoding="utf-8")
        assert "batch_errors.csv" in text, doc
        for code in codes:
            assert f"| `{code}` |" in text, f"{doc.name} does not document exit code {code}"


@pytest.mark.parametrize("ok,failed,skipped,expected", [
    (3, 0, 0, 0), (2, 1, 0, 3), (2, 0, 1, 3), (0, 2, 0, 4), (0, 0, 2, 4), (0, 1, 1, 4), (0, 0, 0, 4)])
def test_batch_exit_code(ok, failed, skipped, expected):
    assert bs.batch_exit_code(ok, failed, skipped) == expected


# ------------------------------------------------------------------------- detection batches
def test_all_good_exits_0_and_prints_summary_to_stderr(tmp_path):
    d, out = tmp_path / "in", tmp_path / "out"
    _good(d, "a", seed=1)
    _good(d, "b", seed=2)
    r = _stlar("hilbert-batch", "-f", d, "-o", out)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "Processed: 2" in r.stderr and "Failed: 0" in r.stderr and "Skipped: 0" in r.stderr
    assert len(list(out.rglob("*_HIL.txt"))) == 2
    assert not (out / "batch_errors.csv").exists()


@pytest.mark.parametrize("command,tag", [("hilbert-batch", "HIL"), ("ste-batch", "STE"), ("mni-batch", "MNI"),
                                         ("consensus-batch", "CON")])
def test_one_corrupt_file_exits_partial_and_keeps_other_outputs(tmp_path, command, tag):
    d, out = tmp_path / "in", tmp_path / "out"
    _good(d, "a", seed=1)
    _corrupt(d, "bad")
    _good(d, "c", seed=3)
    r = _stlar(command, "-f", d, "-o", out)
    assert r.returncode == bs.EXIT_PARTIAL == 3, r.stdout[-2000:] + r.stderr[-2000:]
    assert sorted(p.name for p in out.rglob(f"*_{tag}.txt")) == [f"a_{tag}.txt", f"c_{tag}.txt"]
    assert "Processed: 2" in r.stderr and "Failed: 1" in r.stderr and "bad.egf" in r.stderr
    rows = _errors_csv(out)
    assert [(Path(x["file"]).name, x["status"]) for x in rows] == [("bad.egf", "failed")]
    assert rows[0]["reason"]


def test_empty_folder_exits_nothing_processed(tmp_path):
    d = tmp_path / "empty"
    d.mkdir()
    r = _stlar("hilbert-batch", "-f", d)
    assert r.returncode == bs.EXIT_NOTHING_PROCESSED == 4, r.stdout[-2000:] + r.stderr[-2000:]
    assert "Processed: 0" in r.stderr and "no .eeg/.egf recordings" in r.stderr.lower()


def test_missing_set_is_reported_and_non_zero_without_verbose(tmp_path):
    d, out = tmp_path / "in", tmp_path / "out"
    _good(d, "a", seed=1)
    _good(d, "noset", with_set=False, seed=2)
    r = _stlar("hilbert-batch", "-f", d, "-o", out)
    assert r.returncode == bs.EXIT_PARTIAL, r.stdout[-2000:] + r.stderr[-2000:]
    assert "Skipped: 1" in r.stderr and "noset.egf" in r.stderr and ".set" in r.stderr
    rows = _errors_csv(out)
    assert [(Path(x["file"]).name, x["status"]) for x in rows] == [("noset.egf", "skipped")]
    assert ".set" in rows[0]["reason"]


def test_only_skipped_files_exit_nothing_processed(tmp_path):
    d = tmp_path / "in"
    _good(d, "noset", with_set=False)
    r = _stlar("hilbert-batch", "-f", d)
    assert r.returncode == bs.EXIT_NOTHING_PROCESSED, r.stdout[-2000:] + r.stderr[-2000:]
    assert "Skipped: 1" in r.stderr
    assert (d / "batch_errors.csv").exists()          # no -o: written into the scanned folder


def test_dl_batch_without_torch_exits_missing_dependency(tmp_path):
    d = tmp_path / "in"
    _good(d, "a")
    r = _stlar("dl-batch", "-f", d, "--model-path", "model.pt", pre=NO_TORCH_PRELUDE)
    assert r.returncode == bs.EXIT_MISSING_DEPENDENCY == 5, r.stdout[-2000:] + r.stderr[-2000:]
    assert "requires PyTorch" in r.stdout + r.stderr


def test_single_file_failure_still_fatal(tmp_path):
    _corrupt(tmp_path, "bad")
    r = _stlar("hilbert-batch", "-f", tmp_path / "bad.egf")
    assert r.returncode == bs.EXIT_ERROR == 1


def test_argparse_usage_error_is_2():
    r = _stlar("hilbert-batch", "--no-such-flag")
    assert r.returncode == bs.EXIT_USAGE == 2


# ------------------------------------------------------------------------- metrics-batch
SCORES = "ID#:\tStart Time(ms):\tStop Time(ms):\tSettings File:\nHIL1\t1000.0\t1050.0\tnone\n"


def test_metrics_batch_partial_and_empty(tmp_path):
    d, out = tmp_path / "scores", tmp_path / "metrics"
    d.mkdir()
    (d / "a_HIL.txt").write_text(SCORES, encoding="utf-8")
    (d / "bad_HIL.txt").write_text("nothing useful here\n1\t2\n", encoding="utf-8")
    r = _stlar("metrics-batch", "-f", d, "-o", out, "--duration-min", "1")
    assert r.returncode == bs.EXIT_PARTIAL, r.stdout[-2000:] + r.stderr[-2000:]
    assert (out / "a_HIL_hfo_metrics.csv").exists()
    assert [Path(x["file"]).name for x in _errors_csv(out)] == ["bad_HIL.txt"]

    empty = tmp_path / "none"
    empty.mkdir()
    r = _stlar("metrics-batch", "-f", empty, "-o", tmp_path / "m2")
    assert r.returncode == bs.EXIT_NOTHING_PROCESSED, r.stdout[-2000:] + r.stderr[-2000:]


# ------------------------------------------------------------------------- batch-ssm
def test_batch_ssm_folder_skips_and_empty(tmp_path):
    from test_position import _trajectory, _write_pos
    d, out = tmp_path / "ssm", tmp_path / "out"
    _good(d, "nopos")                                   # .egf + .set but no .pos -> skipped
    r = _stlar("batch-ssm", d, "--chunk-size", "10", "-o", out)
    assert r.returncode == bs.EXIT_NOTHING_PROCESSED, r.stdout[-2000:] + r.stderr[-2000:]
    assert "nopos.egf" in r.stderr and ".pos" in r.stderr

    x, y = _trajectory(n_move=1000, n_rest=0)           # 20 s
    _write_egf(d / "r.egf", seconds=20.0)
    _write_set(d / "r.set")
    _write_pos(d / "r.pos", x, y)
    r = _stlar("batch-ssm", d, "--chunk-size", "10", "--ppm", "485", "-o", out)
    assert r.returncode == bs.EXIT_PARTIAL, r.stdout[-3000:] + r.stderr[-3000:]
    assert "Processed: 1" in r.stderr and "Skipped: 1" in r.stderr
    assert [(Path(x["file"]).name, x["status"]) for x in _errors_csv(out)] == [("nopos.egf", "skipped")]
