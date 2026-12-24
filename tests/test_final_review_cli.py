"""Regression tests for the final pre-release review of the CLI, detectors, DL export and batch-ssm (2026-12-22)."""
import importlib.util
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from hfoGUI import batch_status as bs
from hfoGUI import cli
from hfoGUI.core import Detector as D
from test_axona_io import _write_lfp, _write_set
from test_position import _trajectory, _write_pos
from test_spatial_mapper import _import_spatial

FS = 4800
batch = _import_spatial("batch_ssm")
HEADER = "ID#:\tStart Time(ms):\tStop Time(ms):\tSettings File:\n"


def status(*args):
    """Exit status `stlar <args>` would return (in-process)."""
    return cli.cli_exit_status(cli.build_parser().parse_args([str(a) for a in args]))


def lfp(sec, seed=0, bursts=(), f=130, amp=25, dur=0.06):
    r = np.random.default_rng(seed)
    n = int(sec * FS)
    X = np.fft.rfft(r.standard_normal(n))
    fr = np.fft.rfftfreq(n, 1 / FS)
    fr[0] = fr[1]
    x = np.fft.irfft(X / np.sqrt(fr), n)
    x = x / x.std() * 1000 + 60 * r.standard_normal(n)
    for t in bursts:
        k, i = int(dur * FS), int(t * FS)
        x[i:i + k] += amp * 100 * np.hanning(k) * np.sin(2 * np.pi * f * np.arange(k) / FS)
    return x


def write_events(path, rows, source=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(HEADER + "".join(f"HIL{i + 1}\t{s}\t{e}\tx.json\n" for i, (s, e) in enumerate(rows)))
    if source is not None:
        path.with_name(path.stem + "_settings.json").write_text(json.dumps({"source_file": Path(source).as_posix()}))
    return path


@pytest.fixture
def stub_io(monkeypatch):
    """Detection without real files: silent signal, Hilbert returns one event."""
    monkeypatch.setattr(cli, "_load_and_scale_data", lambda *a, **k: (np.zeros(FS), FS))
    monkeypatch.setattr(cli, "hilbert_detect_events", lambda *a, **k: np.array([[100.0, 150.0]]))


def touch(*paths):
    for p in paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()


# ------------------------------------------------------------------ 1. type 5 TorchScript on CUDA
@pytest.fixture(scope="module")
def type5(tmp_path_factory):
    torch = pytest.importorskip("torch")
    from hfoGUI.dl_training.export import export_model
    from hfoGUI.dl_training.model import build_model
    d = tmp_path_factory.mktemp("t5")
    torch.manual_seed(0)
    model = build_model(5).eval()
    torch.save({"model_state": model.state_dict(), "model_type": 5}, d / "best.pt")
    export_model(d / "best.pt", d / "m.pt", example_len=480)
    return torch, model, d


def test_type5_export_has_no_device_constant_window(type5):
    torch, model, d = type5
    assert "hann_window" not in str(torch.jit.load(str(d / "m.pt")).inlined_graph)


def test_type5_checkpoint_format_and_outputs_unchanged(type5):
    torch, model, d = type5
    assert not [k for k in model.state_dict() if "window" in k]        # old checkpoints load strictly
    x = torch.randn(3, 1, 480)
    spec = torch.stft(x.squeeze(1), n_fft=128, hop_length=32, window=torch.hann_window(128), return_complex=True)
    ref = model.fc(model.net(torch.log1p(torch.abs(spec)).unsqueeze(1)).flatten(1))
    with torch.no_grad():
        assert torch.equal(model(x), ref)
        assert torch.allclose(torch.jit.load(str(d / "m.pt"))(x), ref, atol=1e-5)


def test_type5_export_runs_on_cuda(type5):
    torch, model, d = type5
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    x = torch.randn(3, 1, 480)
    for f in ("m.pt", "best.pt"):
        mdl, mt = D.load_dl_model(d / f, "cuda")
        with torch.no_grad():
            assert mt == 5 and torch.allclose(mdl(x.cuda()).cpu(), model(x), atol=1e-3)


def test_onnx_graph_that_does_not_load_is_a_failed_check(type5, tmp_path):
    """torch 2.5's first exporter writes an invalid type 5 graph; the check must report it, not abort the export."""
    pytest.importorskip("onnxruntime")
    from hfoGUI.dl_training.export import _check_onnx, _ok
    (tmp_path / "bad.onnx").write_bytes(b"not a model")
    res = _check_onnx(type5[1], tmp_path / "bad.onnx", False, [119, 480])
    assert sorted(res) == [119, 480] and not any(_ok(v) for v in res.values())


# ------------------------------------------------------------------ 2. dl-batch --eoi-file <dir>
@pytest.fixture
def dl(monkeypatch, stub_io):
    """Run dl-batch with a stub classifier; returns {score file stem: accepted start times}."""
    pytest.importorskip("torch")
    monkeypatch.setattr(cli, "dl_classify_segments", lambda x, fs, ev, **k: (np.ones(len(ev)), ["positive"] * len(ev)))

    def go(data, eoi, out=None):
        extra = ["-o", out] if out else []
        code = status("dl-batch", "-f", data, "--model-path", "m.pt", "--skip-bits2uv", "--eoi-file", eoi, *extra)
        got = {}
        for p in Path(out or data).rglob("*_DL.txt"):
            got[p.relative_to(out or data).as_posix()] = pd.read_csv(p, sep="\t").iloc[:, 1].tolist()
        return code, got
    return go


def test_candidates_of_numbered_channel(tmp_path, dl):
    touch(tmp_path / "d/s.egf", tmp_path / "d/s.egf2")
    write_events(tmp_path / "h/s_HIL.txt", [(1, 50)])
    write_events(tmp_path / "h/s_egf2_HIL.txt", [(2, 50)])
    code, got = dl(tmp_path / "d", tmp_path / "h", tmp_path / "o")
    assert code == 0 and got == {"s_DL.txt": [1], "s_egf2_DL.txt": [2]}


def test_numbered_channel_never_borrows_another_channels_events(tmp_path, dl, capsys):
    touch(tmp_path / "d/s.egf", tmp_path / "d/s.egf2")
    write_events(tmp_path / "h/s_HIL.txt", [(1, 50)])
    code, got = dl(tmp_path / "d", tmp_path / "h", tmp_path / "o")
    assert code == 3 and got == {"s_DL.txt": [1]}
    assert "s_egf2_HIL.txt" in capsys.readouterr().err


@pytest.mark.parametrize("layout", ["{a}/s_HIL.txt", "{a}/HFOScores/s/s_HIL.txt"])
def test_same_named_recordings_use_their_own_folder(tmp_path, dl, layout):
    for i, a in enumerate(("A", "B")):
        touch(tmp_path / "d" / a / "s.egf")
        write_events(tmp_path / "h" / layout.format(a=a), [(i + 1, 50)])
    code, got = dl(tmp_path / "d", tmp_path / "h")
    assert code == 0
    assert got == {"A/HFOScores/s/s_DL.txt": [1], "B/HFOScores/s/s_DL.txt": [2]}


def test_source_file_in_settings_disambiguates(tmp_path, dl):
    for i, a in enumerate(("A", "B")):
        touch(tmp_path / "d" / a / "s.egf")
        write_events(tmp_path / "h" / f"run{i}" / "s_HIL.txt", [(i + 1, 50)], source=tmp_path / "d" / a / "s.egf")
    code, got = dl(tmp_path / "d", tmp_path / "h")
    assert code == 0 and got["B/HFOScores/s/s_DL.txt"] == [2]


def test_events_of_one_animal_are_not_given_to_another(tmp_path, dl):
    for a in ("A", "B"):
        touch(tmp_path / "d" / a / "s.egf")
    write_events(tmp_path / "h/A/s_HIL.txt", [(1, 50)])
    code, got = dl(tmp_path / "d", tmp_path / "h")
    assert code == 3 and got == {"A/HFOScores/s/s_DL.txt": [1]}


def test_ambiguous_candidates_are_an_error(tmp_path, dl, capsys):
    touch(tmp_path / "d/s.egf")
    write_events(tmp_path / "h/run1/s_HIL.txt", [(1, 50)])
    write_events(tmp_path / "h/run2/s_HIL.txt", [(2, 50)])
    code, got = dl(tmp_path / "d", tmp_path / "h", tmp_path / "o")
    assert code == 4 and not got and "ambiguous" in capsys.readouterr().err
    assert dl(tmp_path / "d/s.egf", tmp_path / "h", tmp_path / "o")[0] == 1


# ------------------------------------------------------------------ 3. batch-ssm: DL bursts are not EOIs
def test_batch_ssm_skips_dl_bursts(tmp_path, capsys):
    p = tmp_path / "r_DL.txt"
    pd.DataFrame({"ID#:": ["DL1", "DLB1"], "Start Time(ms):": [1000.0, 2000.0], "Stop Time(ms):": [1060.0, 5000.0],
                  "Settings File:": "s", "Band:": ["Ripple", ""], "Is Burst:": [False, True]}
                 ).to_csv(p, sep="\t", index=False)
    assert batch.load_eois(str(p)) == [{"start": 1.0, "stop": 1.06, "label": "Ripple"}]
    assert "1 DL burst" in capsys.readouterr().out


# ------------------------------------------------------------------ 4./5. published MNI: flat and railed data
BURSTS = [2 + 3 * i for i in range(19)]


def _found(ev):
    ev = np.asarray(ev).reshape(-1, 2)
    return [t for t in BURSTS if any(s < (t + .06) * 1e3 and e > t * 1e3 for s, e in ev)]


@pytest.fixture(scope="module")
def clean():
    x = np.round(lfp(60, 7, BURSTS))
    return x, D.mni_detect_events(x, FS, 100, 160, return_info=True)


@pytest.mark.parametrize("flat,value", [((0, 10), 0), ((0, 5), 0), ((20, 40), 0), ((30, 32), 5), ((0, 10), 32767),
                                        ((20, 58), 0)])
def test_flat_stretch_is_not_baseline(clean, flat, value):
    x, (ev0, _) = clean
    y = x.copy()
    y[flat[0] * FS:flat[1] * FS] = value
    live = [t for t in _found(ev0) if not flat[0] - .5 <= t <= flat[1] + .5]
    ev, info = D.mni_detect_events(y, FS, 100, 160, return_info=True)
    assert set(live) <= set(_found(ev))
    assert info["mode"] == "baseline" and info["flat_s"] == pytest.approx(flat[1] - flat[0], abs=0.8)
    inside = [e for e in ev if flat[0] * 1e3 + 400 < e[0] < flat[1] * 1e3 - 400]
    assert not inside


def test_nearly_flat_stretch_is_not_baseline(clean):
    """A disconnected input with 1-bit jitter: far below the signal although never exactly constant."""
    x, (ev0, info0) = clean
    y = x.copy()
    y[:10 * FS] = np.random.default_rng(0).integers(0, 2, 10 * FS)
    ev, info = D.mni_detect_events(y, FS, 100, 160, return_info=True)
    assert {t for t in _found(ev0) if t > 10.5} <= set(_found(ev))
    assert info["flat_s"] > 8


def test_ordinary_and_briefly_clipped_recordings_have_nothing_flat(clean):
    x, (_, info) = clean
    assert info["flat_s"] == 0.0
    y = x.copy()
    y[20 * FS:20 * FS + 700] = 32767                                    # 146 ms on the rail, as in real clipped .egf
    assert D.mni_detect_events(y, FS, 100, 160, return_info=True)[1]["flat_s"] == 0.0


def test_railed_recording_does_not_crash():
    x = np.full(FS * 600, 32767.0)
    x[:30 * FS] = lfp(30, 3, (3, 9, 15))
    ev, info = D.mni_detect_events(x, FS, 100, 160, return_info=True)
    assert {3, 9, 15} <= {t for t in (3, 9, 15) if any(s < (t + .06) * 1e3 and e > t * 1e3 for s, e in ev)}
    assert not [e for e in ev if e[0] > 31000]


def test_gamma_fit_failure_falls_back_with_warning(monkeypatch):
    from scipy import stats
    v = np.random.default_rng(0).gamma(5.0, 2.0, 200000)
    ref = D._mni_gamma_threshold(v, 99.9)

    def boom(*a, **k):
        raise stats.FitError("Optimization converged to parameters that are outside the range")
    monkeypatch.setattr(stats.gamma, "fit", boom)
    with pytest.warns(UserWarning, match="gamma fit failed"):
        assert D._mni_gamma_threshold(v, 99.9) == pytest.approx(ref, rel=0.02)
    with pytest.warns(UserWarning):
        assert D._mni_gamma_threshold(np.array([1.0, 1.0 + 1e-15, 1.0]), 99.9) > 0


# ------------------------------------------------------------------ 6. consensus with failing detectors
def _boom(*a, **k):
    raise RuntimeError("bad data")


def _patch_detectors(monkeypatch, **fns):
    from hfoGUI.core import Score
    monkeypatch.setattr(Score, "hilbert_detect_events", fns.get("hilbert", lambda *a, **k: np.array([[100., 150.]])))
    for name in ("ste", "mni"):
        monkeypatch.setitem(D.consensus_detect_events.__globals__, f"{name}_detect_events",
                            fns.get(name, lambda *a, **k: np.array([[100., 150.]])))


@pytest.mark.parametrize("strategy,failing,ok", [("majority", ["mni"], True), ("majority", ["ste", "mni"], False),
                                                 ("strict", ["mni"], False), ("any", ["ste", "mni"], True),
                                                 ("any", ["hilbert", "ste", "mni"], False)])
def test_consensus_needs_enough_working_detectors(tmp_path, monkeypatch, capsys, strategy, failing, ok):
    _patch_detectors(monkeypatch, **{n: _boom for n in failing})
    monkeypatch.setattr(cli, "_load_and_scale_data", lambda *a, **k: (np.zeros(FS), FS))
    monkeypatch.setattr(cli, "consensus_detect_events", D.consensus_detect_events)
    touch(tmp_path / "r.egf")
    out = tmp_path / "o"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        code = status("consensus-batch", "-f", tmp_path / "r.egf", "-o", out, "--skip-bits2uv",
                      "--voting-strategy", strategy)
    assert code == (0 if ok else 1)
    assert (out / "r_CON.txt").exists() == ok
    err = capsys.readouterr().err
    assert all(n in err for n in failing) and "bad data" in err
    if ok:
        saved = json.loads((out / "r_CON_settings.json").read_text())
        assert sorted(saved["failed_detectors"]) == sorted(failing)


def test_consensus_default_return_value_is_an_array(monkeypatch):
    _patch_detectors(monkeypatch)
    assert D.consensus_detect_events(np.zeros(FS), FS).shape == (1, 2)


# ------------------------------------------------------------------ 7. batch-ssm: rat-1 and rat-12
def test_recordings_ending_in_a_digit_are_not_channel_variants(tmp_path):
    for n in ("rat-1", "rat-12", "e-1", "e-13"):
        touch(tmp_path / f"{n}.{'egf' if n[0] == 'r' else 'eeg'}", tmp_path / f"{n}.pos")
    touch(tmp_path / "rat-1.egf2", tmp_path / "only.egf4", tmp_path / "only.pos")
    skipped = []
    got = {Path(a).name for a, _ in batch.find_recording_files(str(tmp_path), skipped=skipped)}
    assert got == {"rat-1.egf", "rat-12.egf", "e-1.eeg", "e-13.eeg"}
    assert [Path(p).name for p, _ in skipped] == ["only.egf4"]


# ------------------------------------------------------------------ 8. batch-ssm: failed binned export
def _ssm_main(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["batch_ssm.py", *map(str, args)])
    try:
        batch.main()
    except SystemExit as exc:
        return exc.code or 0
    return 0


@pytest.fixture(scope="module")
def ssm_data(tmp_path_factory):
    d = tmp_path_factory.mktemp("ssm")
    x, y = _trajectory(n_move=1000, n_rest=0)
    for n in ("a", "b"):
        _write_pos(d / f"{n}.pos", x, y)
        _write_lfp(d / f"{n}.egf", (np.random.default_rng(0).standard_normal(FS * 20) * 3000).astype("<i2"), FS, "<i2")
        _write_set(d / f"{n}.set")
    return d


@pytest.mark.parametrize("arena", ["square", "circle"])
def test_failed_binned_export_fails_the_recording(ssm_data, tmp_path, monkeypatch, capsys, arena):
    # a FILE where the binned-output folder of recording b belongs: the export cannot be written
    (tmp_path / "b_binned_analysis").write_text("in the way")
    code = _ssm_main(monkeypatch, ssm_data, "--ppm", 485, "--chunk-size", 10, "--arena", arena,
                     "--export-binned-csvs", "-o", tmp_path)
    assert code == bs.EXIT_PARTIAL
    assert (tmp_path / "a_SSM.xlsx").exists() and (tmp_path / "b_SSM.xlsx").exists()
    err = capsys.readouterr().err
    assert "Failed: 1" in err and "b.egf" in err and "binned" in err
    code = _ssm_main(monkeypatch, ssm_data / "b.egf", "--ppm", 485, "--chunk-size", 10, "--arena", arena,
                     "--export-binned-csvs", "-o", tmp_path)
    assert code == bs.EXIT_ERROR


def test_failed_jpg_export_fails_the_recording(ssm_data, tmp_path, monkeypatch):
    monkeypatch.setattr(batch, "export_binned_analysis_jpgs", _boom)
    code = _ssm_main(monkeypatch, ssm_data, "--ppm", 485, "--chunk-size", 10, "--arena", "square",
                     "--export-binned-jpgs", "-o", tmp_path)
    assert code == bs.EXIT_NOTHING_PROCESSED and (tmp_path / "a_SSM.xlsx").exists()


def test_missing_explicit_eoi_file_is_an_error(ssm_data, tmp_path, monkeypatch, capsys):
    code = _ssm_main(monkeypatch, ssm_data / "a.egf", "--ppm", 485, "--eoi-file", tmp_path / "nope.txt",
                     "-o", tmp_path / "o")
    assert code == bs.EXIT_ERROR and not (tmp_path / "o").exists()
    assert "nope.txt" in capsys.readouterr().err
    write_events(tmp_path / "ev" / "a_HIL.txt", [(1000, 1050)])               # events for a, none for b
    code = _ssm_main(monkeypatch, ssm_data, "--ppm", 485, "--chunk-size", 10, "--eoi-file", tmp_path / "ev",
                     "-o", tmp_path / "o")
    assert code == bs.EXIT_PARTIAL and (tmp_path / "o" / "b_SSM.xlsx").exists()


# ------------------------------------------------------------------ 9. prepare-dl --batch-dir
def test_batch_errors_csv_is_not_an_eoi_file(tmp_path):
    (tmp_path / "batch_errors.csv").write_text("file,status,reason\n")
    assert cli._find_eoi_file(tmp_path) is None
    (tmp_path / "labels.csv").write_text("start_ms,stop_ms,label\n")
    assert cli._find_eoi_file(tmp_path).name == "labels.csv"


# ------------------------------------------------------------------ 10./11. MNI options
@pytest.mark.parametrize("command", ["mni-batch", "consensus-batch"])
@pytest.mark.parametrize("opts", [
    ["--baseline-percentile", 150], ["--baseline-percentile", 100], ["--baseline-percentile", 0],
    ["--chf-percentile", 0], ["--chf-percentile", "nan"], ["--wavelet-entropy-threshold", 5],
    ["--wavelet-entropy-threshold", -0.1], ["--min-baseline-s-per-min", -1], ["PCT", 99],
    ["--mni-method", "percentile", "PCT", 150], ["--mni-method", "percentile", "--baseline-percentile", 99]])
def test_bad_mni_options_are_usage_errors_before_processing(tmp_path, monkeypatch, capsys, command, opts):
    pct = "--threshold-percentile" if command == "mni-batch" else "--mni-percentile"
    monkeypatch.setattr(cli, "_load_and_scale_data", lambda *a, **k: pytest.fail("processing started"))
    touch(tmp_path / "d/r.egf")
    code = status(command, "-f", tmp_path / "d", "-o", tmp_path / "o", "--skip-bits2uv",
                  *[pct if o == "PCT" else o for o in opts])
    assert code == bs.EXIT_USAGE
    err = capsys.readouterr().err.strip()
    assert err.startswith("error:") and len(err.splitlines()) == 1
    assert not (tmp_path / "o").exists()


def test_peak_validation_needs_published_mni(tmp_path):
    touch(tmp_path / "r.egf")
    assert status("mni-batch", "-f", tmp_path, "--mni-method", "percentile", "--peak-validation") == 2


@pytest.mark.parametrize("kw", [dict(baseline_percentile=150), dict(chf_percentile=0),
                                dict(wavelet_entropy_threshold=5), dict(baseline_percentile=float("nan"))])
def test_mni_detector_rejects_out_of_range_parameters(kw):
    with pytest.raises(ValueError, match=next(iter(kw))):
        D.mni_detect_events(np.zeros(FS), FS, 100, 160, **kw)


# ------------------------------------------------------------------ 12. merge after the burst rule
def test_merged_dl_events_longer_than_2s_become_bursts(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    meta = [dict(start_ms=s, stop_ms=e, duration_ms=e - s, n_positive_windows=n, mean_prob=p, max_prob=p, is_burst=False)
            for s, e, n, p in ((0., 1500., 30, .9), (1520., 3000., 10, .5), (5000., 5060., 1, .8))]
    ev = np.array([[m["start_ms"], m["stop_ms"]] for m in meta])
    info = {"events": meta, "bursts": [], "n_bursts": 0, "max_event_duration_s": 2.0}
    monkeypatch.setattr(cli, "_load_and_scale_data", lambda *a, **k: (np.zeros(FS), FS))
    monkeypatch.setattr(cli, "dl_detect_events", lambda *a, **k: (ev, info))
    touch(tmp_path / "r.egf")
    assert status("dl-batch", "-f", tmp_path / "r.egf", "--model-path", "m", "--skip-bits2uv", "--no-peak-validation",
                  "-o", tmp_path / "o") == 0
    df = pd.read_csv(tmp_path / "o/r_DL.txt", sep="\t")
    assert df["ID#:"].tolist() == ["DLB1", "DL1"] and df["Is Burst:"].tolist() == [True, False]
    assert df["Duration(ms):"].tolist() == [3000.0, 60.0] and df["N Positive Windows:"].tolist() == [40, 1]
    assert df["Mean Prob:"].iloc[0] == pytest.approx(0.8)
    assert json.loads((tmp_path / "o/r_DL_settings.json").read_text())["n_bursts"] == 1


# ------------------------------------------------------------------ 13. tab-separated EOI rows
def test_tab_rows_are_split_on_tabs_only(tmp_path):
    parser = _import_spatial("eoi_parsing")
    p = tmp_path / "r_HIL.txt"
    p.write_text(HEADER + "HIL1\t100.0\t150.0\tC:/Data, 2016/rat  1; b/r_HIL_settings.json\n")
    assert parser.parse_eoi_file(str(p)) == [(100.0, 150.0)]
    assert parser.parse_eoi_seconds(str(p)) == [(0.1, 0.15)]
    for text in ("1,2\n", "1;2\n", "1   2\n", "1\t2\n"):
        p.write_text(text)
        assert parser.parse_eoi_file(str(p)) == [(1.0, 2.0)]


# ------------------------------------------------------------------ 14. -o folder with a dot, -s <dir>
def test_dotted_output_folder_in_folder_mode(tmp_path, stub_io):
    touch(tmp_path / "d/a.egf", tmp_path / "d/b.egf", tmp_path / "d/c.egf")
    (tmp_path / "d/a.set").touch(), (tmp_path / "d/b.set").touch()
    out = tmp_path / "out_v1.2"
    assert status("hilbert-batch", "-f", tmp_path / "d", "-o", out) == 3                  # c has no .set
    assert sorted(p.name for p in out.iterdir()) == ["a_HIL.txt", "a_HIL_settings.json", "b_HIL.txt",
                                                     "b_HIL_settings.json", "batch_errors.csv"]


def test_single_file_output_path_still_a_file(tmp_path, stub_io):
    touch(tmp_path / "a.egf")
    assert status("hilbert-batch", "-f", tmp_path / "a.egf", "--skip-bits2uv", "-o", tmp_path / "x.txt") == 0
    assert (tmp_path / "x.txt").is_file()


def test_set_folder_is_honoured(tmp_path, monkeypatch, stub_io):
    seen = {}
    monkeypatch.setattr(cli, "_load_and_scale_data", lambda d, s, a: (seen.__setitem__(d.stem, s), (np.zeros(FS), FS))[1])
    touch(tmp_path / "d/a.egf", tmp_path / "d/a.set", tmp_path / "d/sub/b.egf", tmp_path / "d/c.egf", tmp_path / "d/c.set",
          tmp_path / "sets/a.set", tmp_path / "sets/sub/b.set")
    code = status("hilbert-batch", "-f", tmp_path / "d", "-s", tmp_path / "sets")
    assert seen == {"a": tmp_path / "sets/a.set", "b": tmp_path / "sets/sub/b.set"}
    assert code == 3                                                    # c: not in the given folder, reported
    assert (tmp_path / "d/HFOScores/a/a_HIL.txt").exists()              # default output stays beside the recording
    seen.clear()
    assert status("hilbert-batch", "-f", tmp_path / "d/a.egf", "-s", tmp_path / "sets", "-o", tmp_path / "o") == 0
    assert seen == {"a": tmp_path / "sets/a.set"}
    assert status("hilbert-batch", "-f", tmp_path / "d/sub/b.egf", "-s", tmp_path / "d", "-o", tmp_path / "o") == 1


@pytest.mark.parametrize("bad", ["one.set", "missing"])
def test_set_option_must_be_a_folder_in_folder_mode(tmp_path, stub_io, bad):
    touch(tmp_path / "d/a.egf", tmp_path / "one.set")
    assert status("hilbert-batch", "-f", tmp_path / "d", "-s", tmp_path / bad) == 2


# ------------------------------------------------------------------ also: onnxruntime, strict JSON
def test_missing_onnxruntime_exits_5_with_one_line(tmp_path, monkeypatch, capsys):
    pytest.importorskip("torch")
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    touch(tmp_path / "d/a.egf", tmp_path / "m.onnx")
    for src in (tmp_path / "d", tmp_path / "d/a.egf"):
        assert status("dl-batch", "-f", src, "--model-path", tmp_path / "m.onnx", "--skip-bits2uv") == 5
        err = capsys.readouterr().err.strip()
        assert "onnxruntime" in err and len(err.splitlines()) == 1
    with pytest.raises(RuntimeError, match="onnxruntime"):              # in-process callers (GUI) unchanged
        D._OnnxModel(tmp_path / "m.onnx")


def test_settings_json_is_strict(tmp_path):
    args = cli.build_parser().parse_args(["mni-batch", "-f", "r.egf", "-o", str(tmp_path)])
    params = {"info": {"epochs": [{"threshold": np.inf}, {"threshold": np.float64("nan")}], "t": (1, np.int64(2))},
              "flag": np.bool_(True), "p": Path("a/b"), "x": np.array([1.0, -np.inf])}
    cli._save_results(np.empty((0, 2)), params, tmp_path / "r.egf", None, args, "MNI")

    def bad(c):
        raise AssertionError(f"non-standard JSON constant {c}")
    s = json.loads((tmp_path / "r_MNI_settings.json").read_text(), parse_constant=bad)
    assert s["info"] == {"epochs": [{"threshold": None}, {"threshold": None}], "t": [1, 2]}
    assert s["flag"] is True and s["x"] == [1.0, None]
