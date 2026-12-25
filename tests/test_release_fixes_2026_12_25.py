"""Regressions found while the papers' numbers were checked with STLAR 1.0 (December 2026).

1. A dot in a folder or file name stopped the spatial mapper (`UnboundLocalError: pos_file`).
2. Axona ends most .egf files with 1 s of zeros. If that second was a chunk of its own, batch-ssm listed it with
   almost no power, so a mean over the rows was too low.
3. Settings files did not say which STLAR version wrote them.
4. The HFO GUI held a second, unreachable trajectory plot whose polar rings followed another rule than the spatial mapper.
"""
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import openpyxl
import pytest

from test_axona_io import _write_lfp, _write_set
from test_position import _trajectory, _write_pos

ROOT = Path(__file__).resolve().parents[1]
FS = 4800


def _recording(folder, stem, seconds, zero_tail_s=0):
    folder.mkdir(parents=True, exist_ok=True)
    x, y = _trajectory(n_move=int(50 * seconds), n_rest=0)
    _write_pos(folder / f"{stem}.pos", x, y)
    sig = np.random.default_rng(0).standard_normal(int(FS * seconds)) * 3000
    if zero_tail_s:
        sig[-int(FS * zero_tail_s):] = 0
    _write_lfp(folder / f"{stem}.egf", sig.astype("<i2"), FS, "<i2")
    _write_set(folder / f"{stem}.set")
    return folder / f"{stem}.egf"


def _cli(*args):
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", MPLBACKEND="Agg")
    return subprocess.run([sys.executable, "-m", "stlar", *map(str, args)], capture_output=True, text=True,
                          timeout=600, env=env, cwd=str(ROOT))


def _ssm_rows(egf, out, chunk):
    r = _cli("batch-ssm", egf, "--ppm", 485, "--arena", "circle", "--chunk-size", chunk, "-o", out)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    f = next(Path(out).rglob("*_SSM.xlsx"))
    rows = list(openpyxl.load_workbook(f, data_only=True)["SSM Data"].values)
    return rows[0], rows[1:]


@pytest.mark.parametrize("folder, stem", [("data_v1.0", "r"), ("plain", "2018.07.02")])
def test_batch_ssm_accepts_dots_in_the_path(tmp_path, folder, stem):
    egf = _recording(tmp_path / folder, stem, 20)
    _, rows = _ssm_rows(egf, tmp_path / "out", 10)
    assert len(rows) == 2


def test_zero_padded_last_second_has_no_power_values(tmp_path):
    header, rows = _ssm_rows(_recording(tmp_path / "d", "r", 21, zero_tail_s=1), tmp_path / "out", 10)
    theta, percent = header.index("Avg Theta Power"), header.index("Percent Theta")
    assert [r[0] for r in rows] == ["0-10", "10-20", "20-21"]           # the row stays: it is recorded time
    assert all(r[theta] > 0 for r in rows[:2])
    assert rows[2][theta] is None and rows[2][percent] is None
    assert rows[2][header.index("Available Band Count")] == 0


def test_short_last_chunk_with_signal_keeps_its_power(tmp_path):
    header, rows = _ssm_rows(_recording(tmp_path / "d", "r", 23), tmp_path / "out", 10)
    assert rows[2][0] == "20-23" and rows[2][header.index("Avg Theta Power")] > 0


def test_detection_settings_file_records_the_version(tmp_path):
    from hfoGUI.core.version import version
    egf = _recording(tmp_path / "d", "r", 10)
    r = _cli("hilbert-batch", "-f", egf, "-o", tmp_path / "out")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    settings = json.loads(next((tmp_path / "out").rglob("*_settings.json")).read_text(encoding="utf-8"))
    assert settings["stlar_version"] == version


def test_gui_settings_file_records_the_version(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from hfoGUI.core import Score
    from hfoGUI.core.version import version
    fake = types.SimpleNamespace(mainWindow=types.SimpleNamespace(current_set_filename=str(tmp_path / "r.set")))
    given = {"threshold": 4}
    Score._save_generic_settings(fake, "HIL", given)
    assert json.loads(Path(fake.settings_fname).read_text())["stlar_version"] == version
    assert given == {"threshold": 4}                                    # the caller's dict is not changed


def test_arena_help_does_not_describe_the_lec_arena_as_a_square_box():
    r = _cli("batch-ssm", "--help")
    text = " ".join(r.stdout.split())
    assert "LEC/AD-LFP box" not in text
    assert "--arena circle --arena-size-cm 45" in text


def test_only_the_spatial_mapper_bins_events_by_position():
    source = (ROOT / "hfoGUI" / "main.py").read_text(encoding="utf-8")
    assert "plot_pos" not in source and "Save Binned Events" not in source and "r_edges" not in source
