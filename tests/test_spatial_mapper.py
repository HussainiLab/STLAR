"""Spatial mapper: position units, speed, distance export, arena detection.

Before this file the entire spatial half of STLAR had zero test coverage, which
is how the distance-export unit bug survived: `export_to_csv` divided positions
by PPM to "convert pixels to cm", but positions arrive from
`Tint_Matlab.arena_config()` ALREADY in centimetres. Every reported distance was
therefore too small by a factor of ppm/100 (~4.85x at ppm=485) under a column
header that said "(cm)".

The tests below pin the unit contract end to end: pixels -> cm at load, cm
preserved through speed and distance, and a distance export that is independent
of PPM.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
_SRC = str(REPO / "spatial_mapper" / "src")


def _import_spatial(name):
    """Import a spatial_mapper module with ITS `core` package winning.

    STLAR has two packages importable as top-level `core`: `hfoGUI/core` and
    `spatial_mapper/src/core`. `stlar/__init__.py` aliases `stlar.* -> hfoGUI.*`,
    which binds top-level `core` to hfoGUI's; once cached, spatial_mapper's
    `core.processors` can no longer resolve, so importing this module after any
    test that touches `stlar` fails with ModuleNotFoundError.

    The shipped CLI is unaffected because it runs batch_ssm.py in a subprocess.
    In-process, we swap the binding for the duration of the import and restore
    it, so sibling tests see no change and results do not depend on test order.
    """
    cached = sys.modules.get(name)
    if cached is not None:
        return cached

    saved = {k: v for k, v in sys.modules.items()
             if k == "core" or k.startswith("core.")}
    for k in saved:
        del sys.modules[k]
    sys.path.insert(0, _SRC)
    try:
        return __import__(name)
    finally:
        try:
            sys.path.remove(_SRC)
        except ValueError:
            pass
        for k in [m for m in sys.modules if m == "core" or m.startswith("core.")]:
            del sys.modules[k]
        sys.modules.update(saved)


from hfoGUI.core.Tint_Matlab import arena_config, speed2D  # noqa: E402

PPMS = [485.0, 571.0, 744.0]


# --- unit contract at load time -------------------------------------------
@pytest.mark.parametrize("ppm", PPMS)
def test_arena_config_converts_pixels_to_centimetres(ppm):
    """A point `ppm` pixels from centre is exactly 1 m = 100 cm away."""
    px = np.array([0.0, ppm])
    py = np.array([0.0, 0.0])
    x_cm, _ = arena_config(px, py, "", conversion=ppm,
                           center=np.array([0.0, 0.0]), flip_y=True)
    assert np.allclose(np.ravel(x_cm), [0.0, 100.0])


def test_arena_config_flips_y():
    """Axona cameras are top/bottom inverted; y must come back negated."""
    ppm = 485.0
    _, y_cm = arena_config(np.array([0.0, 0.0]), np.array([0.0, ppm]), "",
                           conversion=ppm, center=np.array([0.0, 0.0]),
                           flip_y=True)
    assert np.allclose(np.ravel(y_cm), [0.0, -100.0])


# --- speed ----------------------------------------------------------------
def test_speed2D_recovers_a_constant_speed():
    """Positions in cm and time in s must give cm/s - the units --speed-min uses."""
    t = np.arange(0, 1.0, 0.02)
    x = 10.0 * t                      # 10 cm/s
    v = np.ravel(speed2D(x, np.zeros_like(t), t))
    assert np.allclose(v, 10.0)


def test_speed2D_is_zero_for_a_stationary_animal():
    t = np.arange(0, 1.0, 0.02)
    v = np.ravel(speed2D(np.full_like(t, 7.0), np.full_like(t, -3.0), t))
    assert np.allclose(v, 0.0)


# --- distance export ------------------------------------------------------
def _distance_rows(ppm, x, y, chunk=30):
    """Run export_to_csv and read back (distance_per_bin, cumulative)."""
    pytest.importorskip("openpyxl")
    pd = pytest.importorskip("pandas")
    import tempfile, os
    export_to_csv = _import_spatial("batch_ssm").export_to_csv

    n_chunks = len(x)
    d = tempfile.mkdtemp()
    pos_t = [float(i * chunk) for i in range(n_chunks + 1)]
    export_to_csv(os.path.join(d, "ssm.csv"), pos_t, {}, chunk, ppm, x, y)
    written = [p for p in os.listdir(d)]
    assert written, "export produced no file"
    df = pd.read_excel(os.path.join(d, written[0]))
    return (df["Distance Per Bin (cm)"].to_numpy(float),
            df["Cumulative Distance (cm)"].to_numpy(float))


@pytest.mark.parametrize("ppm", PPMS)
def test_distance_export_reports_true_centimetres(ppm):
    """REGRESSION: a straight 100 cm walk must report 100 cm, not 100*100/ppm."""
    x = [np.linspace(0.0, 100.0, 600)]
    y = [np.zeros(600)]
    per_bin, _ = _distance_rows(ppm, x, y)
    assert per_bin[0] == pytest.approx(100.0, abs=1e-6), (
        f"at ppm={ppm} got {per_bin[0]:.3f} cm; a ppm-dependent answer means the "
        "pixel->cm conversion was reintroduced on already-converted positions"
    )


def test_distance_export_is_independent_of_ppm():
    """Positions are already cm, so PPM must not enter the distance at all."""
    x = [np.linspace(0.0, 250.0, 600)]
    y = [np.zeros(600)]
    results = [_distance_rows(p, x, y)[0][0] for p in PPMS]
    assert np.allclose(results, results[0]), f"PPM leaked into distance: {results}"
    assert results[0] == pytest.approx(250.0, abs=1e-6)


def test_distance_is_path_length_not_displacement():
    """An L-shaped path of 30 + 40 cm is 70 cm walked, not the 50 cm hypotenuse."""
    leg = 300
    x = np.concatenate([np.linspace(0, 30, leg), np.full(leg, 30.0)])
    y = np.concatenate([np.zeros(leg), np.linspace(0, 40, leg)])
    per_bin, _ = _distance_rows(485.0, [x], [y])
    assert per_bin[0] == pytest.approx(70.0, abs=1e-6)


def test_stationary_animal_reports_zero_distance():
    x = [np.full(600, 12.0)]
    y = [np.full(600, -5.0)]
    per_bin, cumulative = _distance_rows(485.0, x, y)
    assert per_bin[0] == pytest.approx(0.0, abs=1e-9)
    assert cumulative[0] == pytest.approx(0.0, abs=1e-9)


def test_cumulative_distance_is_the_running_sum():
    chunks_x = [np.linspace(0.0, 10.0, 200),
                np.linspace(0.0, 20.0, 200),
                np.linspace(0.0, 30.0, 200)]
    chunks_y = [np.zeros(200)] * 3
    per_bin, cumulative = _distance_rows(485.0, chunks_x, chunks_y)
    assert np.allclose(per_bin, [10.0, 20.0, 30.0], atol=1e-6)
    assert np.allclose(cumulative, np.cumsum(per_bin), atol=1e-6)
    assert np.all(np.diff(cumulative) >= 0), "cumulative distance must not decrease"


# --- arena shape ----------------------------------------------------------
def test_detect_arena_shape_circle_vs_square():
    detect_arena_shape = _import_spatial("initialize_fMap").detect_arena_shape

    th = np.linspace(0, 2 * np.pi, 2000)
    r = np.sqrt(np.random.default_rng(0).uniform(0, 1, 2000))
    assert "Circle" in detect_arena_shape(r * np.cos(th), r * np.sin(th))

    rng = np.random.default_rng(1)
    assert "Square" in detect_arena_shape(rng.uniform(-1, 1, 3000),
                                          rng.uniform(-1, 1, 3000))


def test_detect_arena_shape_needs_enough_samples():
    detect_arena_shape = _import_spatial("initialize_fMap").detect_arena_shape

    assert "insufficient" in detect_arena_shape(np.zeros(10), np.zeros(10)).lower()
