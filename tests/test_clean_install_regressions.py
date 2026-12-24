"""Regressions from the 2026-12 clean-install test (fresh clone, throwaway envs; report:
Reanalysis_2026-12-03/external_audit_impact/clean_install_test/REPORT.md). None of these needs PyTorch.

- bug 3: matplotlib 3.11 removed `cm.get_cmap` (the HFO GUI crashed at start); numpy 2.5 removed np.trapz/np.in1d
  and deprecated np.fix; pyproject.toml had no version bounds, so `pip install .` pulled untested majors.
- bug 5: prepare-dl on detector output (no label column) wrote manifests with empty labels; train-dl then failed.
- bug 8: --use-cwt with the default 1-D model crashed in conv1d.
- bug 14: the `stlar --help` prepare-dl example used flags that are rejected.
- bug 17: usage lines read `__main__.py hilbert-batch`.
- bug 18: metrics-batch without --data wrote rate nan silently.
- bug 19: rerunning into an existing output ended in a traceback.
- bug 20: requirements.txt pinned PyQt5-Qt5 5.15.2 (no macOS arm64 wheel), pyreadline3 for every OS and stale
  pins from before the DL split.
"""
import ast
import os
import re
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
FS = 4800


def _env():
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    env.update(QT_QPA_PLATFORM="offscreen", MPLBACKEND="Agg")
    return env


def _stlar(*args, cwd=ROOT):
    return subprocess.run([sys.executable, "-m", "stlar", *map(str, args)], cwd=str(cwd), env=_env(),
                          capture_output=True, text=True, timeout=600)


def _recording(d, name="rec", seconds=20.0):
    """Synthetic Axona .egf/.set: noise plus 150-Hz bursts every second."""
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    t = np.arange(int(FS * seconds)) / FS
    x = 300 * rng.standard_normal(t.size)
    for s in np.arange(0.5, seconds - 0.5, 1.0):
        m = (t >= s) & (t < s + 0.04)
        x[m] += 4000 * np.sin(2 * np.pi * 150 * (t[m] - s)) * np.hanning(m.sum())
    hdr = b"trial_date Wednesday, 31 Aug 2016\r\nsample_rate 4800 hz\r\nbytes_per_sample 2\r\ndata_start"
    (d / f"{name}.egf").write_bytes(hdr + np.clip(x, -32000, 32000).astype("<i2").tobytes() + b"\r\ndata_end\r\n")
    (d / f"{name}.set").write_text("ADC_fullscale_mv 1500\r\ngain_ch_16 4000\r\nEEG_ch_1 17\r\nsaveEEG_ch_1 1\r\n",
                                   encoding="cp1252")
    return d / f"{name}.egf"


def _metrics(path):
    import csv
    with open(path, newline="", encoding="utf-8") as fh:
        return {row["metric"]: row["value"] for row in csv.DictReader(fh)}


# ------------------------------------------------------------------------------------------------ bug 3
_REMOVED_NUMPY = {"fix", "trapz", "in1d", "row_stack", "product", "cumproduct", "alltrue", "sometrue", "round_",
                  "float_", "complex_", "NaN", "Inf", "infty", "asfarray", "find_common_type", "msort", "matlib"}
_FILES = sorted(p for r in ("stlar", "hfoGUI", "spatial_mapper/src") for p in (ROOT / r).rglob("*.py"))
# Owned by concurrent GUI work when these checks were added; listed so the suite stays green until fixed there.
_PENDING = {}


def _removed_api_uses(path):
    tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    bad = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute):
            base = n.value
            if isinstance(base, ast.Name) and base.id in ("np", "numpy") and n.attr in _REMOVED_NUMPY:
                bad.append(f"{base.id}.{n.attr} (line {n.lineno})")
            if n.attr == "get_cmap" and ((isinstance(base, ast.Name) and base.id == "cm") or
                                         (isinstance(base, ast.Attribute) and base.attr == "cm")):
                bad.append(f"cm.get_cmap (line {n.lineno}; removed in matplotlib 3.11)")
            if n.attr == "applymap":
                bad.append(f".applymap (line {n.lineno})")
        if isinstance(n, ast.keyword) and n.arg == "delim_whitespace":
            bad.append(f"delim_whitespace= (line {n.lineno})")
    return bad


@pytest.mark.parametrize("path", [pytest.param(p, id=p.relative_to(ROOT).as_posix(), marks=(
    [pytest.mark.xfail(reason=_PENDING[p.relative_to(ROOT).as_posix()], strict=False)]
    if p.relative_to(ROOT).as_posix() in _PENDING else [])) for p in _FILES])
def test_no_removed_or_deprecated_library_apis(path):
    assert not _removed_api_uses(path)


def test_tf_plot_colour_table_is_unchanged():
    code = ("import hfoGUI, numpy as np\nfrom core.TFplots import jet_lut\nlut = jet_lut(10000)\n"
            "assert lut.shape == (10000, 3) and lut.dtype == np.uint8\n"
            "import matplotlib.cm as cm\n"
            "if hasattr(cm, 'get_cmap'):\n"
            "    import warnings; warnings.simplefilter('ignore')\n"
            "    from matplotlib.colors import ColorConverter\n"
            "    old = cm.get_cmap('jet', 10000)\n"
            "    ref = np.array([[c * 255 for c in ColorConverter().to_rgb(old(i))] for i in range(10000)], np.uint8)\n"
            "    assert np.array_equal(lut, ref)\n"
            "print('ok')\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), env=_env(), capture_output=True, text=True)
    assert r.returncode == 0 and "ok" in r.stdout, r.stdout + r.stderr


def test_core_dependencies_have_lower_and_upper_bounds():
    proj = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    reqs = list(proj["dependencies"])
    for extra in ("dl", "onnx"):
        reqs += proj["optional-dependencies"][extra]
    for r in reqs:
        assert ">=" in r and "<" in r.replace("<=", ""), f"unbounded dependency in pyproject.toml: {r}"
    assert {"onnx", "onnxscript"} <= {re.split(r"[<>=!~ ;]", r)[0].lower()
                                     for r in proj["optional-dependencies"]["onnx"]}


def test_pinned_requirements_fall_inside_pyproject_bounds():
    from packaging.requirements import Requirement
    proj = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    bounds = {Requirement(r).name.lower().replace("_", "-"): Requirement(r).specifier
              for r in proj["dependencies"] + proj["optional-dependencies"]["dl"] +
              proj["optional-dependencies"]["onnx"]}
    for fname in ("requirements.txt", "requirements-dl.txt", "requirements-onnx.txt"):
        for line in (ROOT / fname).read_text(encoding="utf-8").splitlines():
            line = line.split("#")[0].strip()
            if not line:
                continue
            req = Requirement(line)
            name = req.name.lower().replace("_", "-")
            if name in bounds:
                pinned = next(iter(req.specifier)).version
                assert bounds[name].contains(pinned, prereleases=True), f"{fname}: {line} outside {bounds[name]}"


# ------------------------------------------------------------------------------------------------ bug 20
def test_requirements_are_portable_and_have_no_stale_pins():
    from packaging.requirements import Requirement
    reqs = [Requirement(l.split("#")[0].strip()) for l in
            (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines() if l.split("#")[0].strip()]
    names = {r.name.lower().replace("_", "-") for r in reqs}
    stale = {"sympy", "networkx", "mpmath", "flatbuffers", "protobuf", "coloredlogs", "humanfriendly", "jinja2",
             "filelock", "fsspec", "dask", "h5py", "click", "torch", "onnxruntime", "partd", "toolz", "locket",
             "pyyaml", "markupsafe", "setuptools"}
    assert not names & stale, names & stale
    for r in reqs:
        n = r.name.lower().replace("_", "-")
        if n in ("pyreadline3", "colorama"):
            assert r.marker is not None and "win32" in str(r.marker), r
    qt = [r for r in reqs if r.name.lower().replace("_", "-") == "pyqt5-qt5"]
    win = {"sys_platform": "win32"}
    mac = {"sys_platform": "darwin"}
    assert [str(r.specifier) for r in qt if r.marker.evaluate(win)] == ["==5.15.2"]   # last Windows wheels
    mac_pin = [r for r in qt if r.marker.evaluate(mac)]
    assert len(mac_pin) == 1 and next(iter(mac_pin[0].specifier)).version >= "5.15.11"  # first macOS arm64 wheel


# ------------------------------------------------------------------------------------------------ bug 8
def test_use_cwt_selects_model_type_6_and_rejects_1d_types():
    from hfoGUI.batch_status import UsageError
    from hfoGUI.dl_training.model_types import resolve_model_type
    assert resolve_model_type(None, use_cwt=True) == 6
    assert resolve_model_type(None, use_cwt=False) == 2
    assert resolve_model_type(6, use_cwt=True) == 6
    assert resolve_model_type(5, use_cwt=False) == 5
    for bad in ((2, True), (5, True), (6, False), (9, False)):
        with pytest.raises(UsageError):
            resolve_model_type(*bad)


def test_train_dl_incompatible_cwt_options_are_a_one_line_usage_error():
    r = _stlar("train-dl", "--train", "t.csv", "--val", "v.csv", "--use-cwt", "--model-type", "2")
    out = r.stdout + r.stderr
    if r.returncode == 5:
        pytest.skip("PyTorch not installed (train-dl exits 5 before checking options)")
    assert r.returncode == 2, out
    assert "Traceback" not in out and "model type 6" in out


# ------------------------------------------------------------------------------------------------ bugs 14, 17
def test_usage_lines_name_stlar_not_main_py():
    r = _stlar("hilbert-batch", "--help")
    assert r.returncode == 0
    assert "__main__.py" not in r.stdout
    assert re.search(r"usage: (python -m stlar|stlar) hilbert-batch", r.stdout), r.stdout[:300]
    from hfoGUI.cli import build_parser
    assert build_parser(prog="stlar").format_usage().startswith("usage: stlar")


def test_help_epilog_examples_parse():
    from hfoGUI.cli import build_parser
    from stlar.__main__ import EPILOG
    lines = [l.strip() for l in EPILOG.splitlines() if l.strip().startswith("python -m stlar ")]
    hfo_cmds = {"hilbert-batch", "ste-batch", "mni-batch", "consensus-batch", "dl-batch", "prepare-dl", "train-dl",
                "export-dl", "metrics-batch", "filter-scores"}
    n = 0
    for line in lines:
        argv = shlex.split(line)[3:]
        if argv[0] not in hfo_cmds:
            continue
        n += 1
        build_parser().parse_args(argv)               # SystemExit (argparse error) fails the test
        if "--split-train-val" in argv:
            assert "--allow-event-split" in argv, line
    assert n >= 5


# ------------------------------------------------------------------------------------------------ bug 19
def test_existing_output_is_a_one_line_error(tmp_path):
    egf = _recording(tmp_path / "in")
    out = tmp_path / "out"
    assert _stlar("hilbert-batch", "-f", egf, "-o", out).returncode == 0
    r = _stlar("hilbert-batch", "-f", egf, "-o", out)
    assert r.returncode == 1
    assert "Traceback" not in r.stderr
    assert [l for l in r.stderr.splitlines() if l.strip()] == [
        f"error: Output already exists: {out / 'rec_HIL.txt'}"], r.stderr


# ------------------------------------------------------------------------------------------------ bug 18
def test_metrics_duration_from_default_layout_and_settings(tmp_path):
    egf = _recording(tmp_path / "data")
    assert _stlar("hilbert-batch", "-f", egf).returncode == 0                  # -> data/HFOScores/rec/rec_HIL.txt
    r = _stlar("metrics-batch", "-f", tmp_path / "data" / "HFOScores", "-o", tmp_path / "m1")
    assert r.returncode == 0, r.stdout + r.stderr
    m = _metrics(tmp_path / "m1" / "rec_HIL_hfo_metrics.csv")
    assert float(m["recording_duration_minutes"]) == pytest.approx(20.0 / 60.0)
    assert float(m["event_rate_per_min"]) > 0

    other = tmp_path / "scores_elsewhere"                                     # -o elsewhere: settings JSON
    assert _stlar("hilbert-batch", "-f", egf, "-o", other).returncode == 0
    r = _stlar("metrics-batch", "-f", other / "rec_HIL.txt", "-o", tmp_path / "m2")
    assert r.returncode == 0, r.stdout + r.stderr
    m = _metrics(tmp_path / "m2" / "rec_HIL_hfo_metrics.csv")
    assert float(m["recording_duration_minutes"]) == pytest.approx(20.0 / 60.0)
    assert m["duration_source"].startswith("settings")


def test_metrics_unknown_duration_warns_and_is_missing(tmp_path):
    scores = tmp_path / "x_HIL.txt"
    pd.DataFrame({"ID#:": ["HIL1"], "Start Time(ms):": [100.0], "Stop Time(ms):": [140.0]}).to_csv(
        scores, sep="\t", index=False)
    r = _stlar("metrics-batch", "-f", scores, "-o", tmp_path / "m")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "recording duration unknown" in (r.stdout + r.stderr).lower()
    m = _metrics(tmp_path / "m" / "x_HIL_hfo_metrics.csv")
    assert m["duration_source"] == "missing"
    assert m["recording_duration_minutes"] in ("nan", "")


# ------------------------------------------------------------------------------------------------ bug 5
def test_prepare_dl_refuses_unlabelled_eois(tmp_path):
    egf = _recording(tmp_path / "data")
    assert _stlar("hilbert-batch", "-f", egf, "-o", tmp_path / "det").returncode == 0
    hil = tmp_path / "det" / "rec_HIL.txt"
    r = _stlar("prepare-dl", "--eoi-file", hil, "--egf-file", egf, "-o", tmp_path / "prep")
    out = r.stdout + r.stderr
    assert r.returncode == 1, out
    assert "Traceback" not in out and "label" in out and "--allow-unlabelled" in out
    assert not (tmp_path / "prep" / "manifest.csv").exists()
    r = _stlar("prepare-dl", "--eoi-file", hil, "--egf-file", egf, "-o", tmp_path / "prep2", "--allow-unlabelled")
    assert r.returncode == 0, r.stdout + r.stderr
    man = pd.read_csv(tmp_path / "prep2" / "manifest.csv")
    assert len(man) > 0 and man["label"].isna().all()
