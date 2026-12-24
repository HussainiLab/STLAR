"""metrics-batch / filter-scores with region presets and behaviour gating, end to end (CLI).

Pins 2026-12 fixes: unlabelled fast-ripple files used the RIPPLE duration window even with
--band fast_ripple; one --pos-file was applied to every session in a batch; behaviour-gated rates
were divided by the WHOLE recording; filter-scores never computed speed when gating came from the
preset; speeds were raw pixels/frame (see test_position.py).
"""
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from test_position import _write_pos, FS, R_PX, PERIOD

DUR_S = 30.0


def _session_pos(path, moving_s):
    """moving on a circle (9.7 cm/s at ppm 485) for `moving_s` seconds, then still"""
    n_move, n_rest = int(moving_s * FS), int((DUR_S - moving_s) * FS)
    k = np.arange(n_move)
    x = 320 + R_PX * np.cos(2 * np.pi * k / (PERIOD * FS)); y = 240 + R_PX * np.sin(2 * np.pi * k / (PERIOD * FS))
    x = np.r_[x, np.full(n_rest, x[-1] if n_move else 320 + R_PX)]
    y = np.r_[y, np.full(n_rest, y[-1] if n_move else 240)]
    if n_move == 0:      # still for the whole session, but the tracked range must be non-degenerate
        x[:5] = 320 - R_PX; y[:5] = 240 + R_PX
    return _write_pos(path, np.round(x), np.round(y))


def _scores(path, events_ms):
    rows = ["ID#:\tStart Time(ms):\tStop Time(ms):\tSettings File:"]
    rows += [f"HIL{i + 1}\t{s}\t{e}\tx.json" for i, (s, e) in enumerate(events_ms)]
    path.write_text("\r\n".join(rows) + "\r\n")


# (start, stop) ms: durations 8 (too short for FR), 12 (FR ok, < ripple min 15), 40 (both ok)
EVENTS = [(5000, 5012), (8000, 8040), (24000, 24012), (26000, 26040), (28000, 28008)]


@pytest.fixture
def sessions(tmp_path):
    d = tmp_path / "scores"; d.mkdir()
    _session_pos(d / "s1.pos", moving_s=20)       # moving 0-20 s, resting 20-30 s
    _session_pos(d / "s2.pos", moving_s=0)        # resting throughout
    _scores(d / "s1_HIL.txt", EVENTS)
    _scores(d / "s2_HIL.txt", EVENTS)
    return d


def _cli(*args):
    r = subprocess.run([sys.executable, "-m", "stlar", *args], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r.stdout


def _metrics(path):
    return pd.read_csv(path).set_index("metric")["value"]


def test_metrics_batch_fast_ripple_rest_rate(sessions, tmp_path):
    out = tmp_path / "out"
    _cli("metrics-batch", "-f", str(sessions), "--preset", "LEC", "--band", "fast_ripple",
         "--pos-file", str(sessions), "--ppm", "485", "--duration-min", str(DUR_S / 60),
         "--save-filtered", "-o", str(out))
    m1 = _metrics(out / "s1_HIL_hfo_metrics_LEC_band_gated.csv")
    m2 = _metrics(out / "s2_HIL_hfo_metrics_LEC_band_gated.csv")
    # s1: resting events with FR durations (10-80 ms): 24000-24012 and 26000-26040
    assert int(m1["total_events"]) == 2
    assert float(m1["gated_duration_minutes"]) == pytest.approx(10 / 60, abs=1.5 / 60)
    assert float(m1["event_rate_per_min"]) == pytest.approx(2 / float(m1["gated_duration_minutes"]))
    # s2 rests throughout: all 4 events with FR durations; its OWN .pos, not s1's
    assert int(m2["total_events"]) == 4
    assert float(m2["gated_duration_minutes"]) == pytest.approx(DUR_S / 60, abs=1 / 60)
    kept = pd.read_csv(out / "filtered_scores" / "s1_HIL_LEC_band_gated.txt", sep="\t")
    assert list(kept.iloc[:, 1].astype(float)) == [24000.0, 26000.0]


def test_single_pos_file_is_not_applied_to_other_sessions(sessions, tmp_path):
    out = tmp_path / "out2"
    result = subprocess.run([sys.executable, "-m", "stlar", "metrics-batch", "-f", str(sessions),
                             "--preset", "LEC", "--band", "fast_ripple", "--pos-file", str(sessions / "s1.pos"),
                             "--ppm", "485", "--duration-min", "0.5", "-o", str(out)],
                            capture_output=True, text=True, timeout=300)
    assert result.returncode != 0
    assert "does not match session s2" in result.stdout
    assert "no speed data available" in result.stdout
    assert float(_metrics(out / "s1_HIL_hfo_metrics_LEC_band_gated.csv")["gated_duration_minutes"]) > 0
    assert not (out / "s2_HIL_hfo_metrics_LEC_band_gated.csv").exists()


def test_filter_scores_preset_gating_computes_speed(sessions, tmp_path):
    out = tmp_path / "out3"
    _cli("filter-scores", "-f", str(sessions / "s1_HIL.txt"), "--preset", "LEC", "--band", "fast_ripple",
         "--pos-file", str(sessions / "s1.pos"), "--ppm", "485", "-o", str(out))
    files = list(out.glob("*.txt"))
    assert len(files) == 1
    kept = pd.read_csv(files[0], sep="\t")
    assert list(kept.iloc[:, 1].astype(float)) == [24000.0, 26000.0]
