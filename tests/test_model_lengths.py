"""Every architecture handles the event lengths it will meet (10 ms fast ripples to 500 ms) in
eager mode AND after the torch.jit.trace that export-dl performs at one fixed length.

Pins 2026-12 fixes: HFOTransformer (type 4) could not be traced (export-dl failed); Spectrogram2DCNN
(type 5) crashed on inputs shorter than 64 samples (a 10-ms fast ripple at 4.8 kHz is 48).
"""
import warnings

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from hfoGUI.dl_training.model import build_model

LENGTHS = [48, 70, 95, 96, 119, 576, 2400]


def _x(model_type, L, b=3):
    return torch.randn(b, 1, 64, L) if model_type == 6 else torch.randn(b, 1, L)


@pytest.mark.parametrize("model_type", [1, 2, 3, 4, 5, 6])
def test_eager_forward_all_lengths(model_type):
    torch.manual_seed(0)
    m = build_model(model_type).eval()
    for L in LENGTHS:
        assert tuple(m(_x(model_type, L)).shape) == (3, 1), L


@pytest.mark.parametrize("model_type", [1, 2, 3, 4, 5, 6])
def test_traced_model_matches_eager_at_other_lengths(model_type):
    torch.manual_seed(0)
    m = build_model(model_type).eval()
    from hfoGUI.dl_training.export import trace_and_verify       # what export-dl uses
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ts = trace_and_verify(m, _x(model_type, 192), is_2d_input=(model_type == 6))
    for L in [96, 119, 576, 2400]:
        x = _x(model_type, L)
        assert torch.allclose(ts(x), m(x), atol=1e-5), L


def test_classify_short_segments_with_spectrogram_model(tmp_path):
    from hfoGUI.core.Detector import dl_classify_segments
    torch.manual_seed(0)
    m = build_model(5).eval()
    path = tmp_path / "t5.pt"
    torch.save({"model_state": m.state_dict(), "model_type": 5}, path)
    sig = np.random.default_rng(0).standard_normal(4800 * 2).astype(np.float32)
    probs, _ = dl_classify_segments(sig, 4800, np.array([[100.0, 110.0], [500.0, 540.0]]), str(path))
    assert probs.shape == (2,) and np.all(np.isfinite(probs))
