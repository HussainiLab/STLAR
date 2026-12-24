"""Every advertised model architecture must actually build and run.

Model type 6 (HFO_2D_CNN) was unreachable: a guard rejected scipy >= 1.12 on
the grounds that signal.cwt had been removed. That was wrong twice over --
signal.cwt was deprecated in 1.12 but not removed until 1.15, and the Morlet
CWT is now vendored in cwt_utils, so type 6 has no scipy dependency at all.
These tests keep the README's architecture list honest.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="DL extras not installed")

from hfoGUI.dl_training.model import build_model  # noqa: E402

# types 1-5 take a raw 1-D trace; type 6 takes a pre-computed 2-D scalogram
ONE_D_TYPES = [1, 2, 3, 4, 5]
TWO_D_TYPES = [6]
FS = 4800


@pytest.mark.parametrize("model_type", ONE_D_TYPES)
def test_1d_architectures_build_and_run(model_type):
    model = build_model(model_type)
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 1, 512))
    assert out.shape[0] == 2
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("model_type", TWO_D_TYPES)
def test_2d_architectures_build_and_run(model_type):
    model = build_model(model_type)
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 1, 64, 96))
    assert out.shape[0] == 2
    assert torch.isfinite(out).all()


def test_model_type_6_is_not_blocked_by_a_scipy_version_guard():
    """Regression: type 6 must build on the pinned SciPy, whatever version."""
    import scipy

    model = build_model(6)  # must not raise
    assert model is not None, f"type 6 refused to build on scipy {scipy.__version__}"


def test_type_6_accepts_a_real_vendored_cwt_scalogram():
    """End-to-end: the vendored CWT output must be shape-compatible with type 6."""
    from hfoGUI.dl_training.cwt_utils import compute_cwt_scalogram

    t = np.arange(0, 0.1, 1 / FS)
    sig = np.sin(2 * np.pi * 200 * t)
    sig = (sig - sig.mean()) / sig.std()

    scal = compute_cwt_scalogram(sig, fs=FS)
    assert scal.ndim == 2

    x = torch.tensor(scal, dtype=torch.float32)[None, None]
    model = build_model(6)
    model.eval()
    with torch.no_grad():
        out = model(x)
    assert torch.isfinite(out).all()


def test_unknown_model_type_is_rejected():
    with pytest.raises((ValueError, RuntimeError)):
        build_model(99)
