"""batch-ssm --arena override and --ppm default (2026-12).

Arena auto-detection flips around its cutoff for the same box when coverage is sparse (12 of 426
AD-LFP open-field recordings got 4x4 instead of polar bins); --arena makes the choice explicit.
--ppm used to default to a fixed 600; it now falls back to the .pos header value, with a warning.
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from test_axona_io import _write_lfp, _write_set
from test_position import _write_pos, _trajectory

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def recording(tmp_path_factory):
    d = tmp_path_factory.mktemp("ssm")
    x, y = _trajectory(n_move=3000, n_rest=0)                       # 60 s on a circle
    _write_pos(d / "r.pos", x, y)
    sig = np.random.default_rng(0).standard_normal(4800 * 60) * 3000
    _write_lfp(d / "r.egf", sig.astype("<i2"), 4800, "<i2")
    _write_set(d / "r.set")
    return d


def _ssm(d, out, *extra):
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", MPLBACKEND="Agg")
    r = subprocess.run([sys.executable, "-m", "stlar", "batch-ssm", str(d / "r.egf"), "--chunk-size", "10",
                        "--export-binned-csvs", "-o", str(out), *extra],
                       capture_output=True, text=True, timeout=600, env=env)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r.stdout


def _overall_header(out):
    f = next(Path(out).rglob("*_mean_power_overall.*"))
    if f.suffix == ".csv":
        return f.read_text().splitlines()[0]
    import openpyxl
    return ",".join(str(c.value) for c in next(openpyxl.load_workbook(f).active.iter_rows(max_row=1)))


def test_arena_square_forces_4x4(recording, tmp_path):
    stdout = _ssm(recording, tmp_path / "sq", "--ppm", "485", "--arena", "square")
    assert "set by user" in stdout and "Computing polar" not in stdout
    assert "Bin_16" in _overall_header(tmp_path / "sq")


def test_arena_circle_forces_polar_and_ppm_defaults_to_header(recording, tmp_path):
    stdout = _ssm(recording, tmp_path / "ci", "--arena", "circle")
    assert "--ppm not given" in stdout
    assert "PPM: 600" not in stdout
    assert "Outer_S8" in _overall_header(tmp_path / "ci")
