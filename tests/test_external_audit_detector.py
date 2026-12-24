import numpy as np
import pytest

from hfoGUI.core.Detector import ste_detect_events, mni_detect_events, _band_filter


def test_ste_rejects_band_above_nyquist_instead_of_detecting_broadband():
    fs = 250
    t = np.arange(fs * 4) / fs
    signal = np.zeros_like(t)
    signal[250:375] = np.sin(2 * np.pi * 30 * t[250:375])
    with pytest.raises(ValueError, match='Nyquist'):
        ste_detect_events(signal, fs, min_freq=250, max_freq=500, required_peaks=0)


@pytest.mark.parametrize('method', [ste_detect_events, mni_detect_events, _band_filter])
@pytest.mark.parametrize('low,high', [(10, 125), (10, 126), (0, 40), (40, 30)])
def test_invalid_bands_rejected(method, low, high):
    with pytest.raises(ValueError):
        method(np.zeros(1000), 250, min_freq=low, max_freq=high)


def test_short_signal_filter_error_is_not_silently_swallowed():
    with pytest.raises(ValueError):
        ste_detect_events(np.ones(3), 1000, min_freq=80, max_freq=200)


def test_dl_overlap_and_batch_size_control_scan():
    torch = pytest.importorskip('torch')
    from hfoGUI.core.Detector import ParamDL, _LocalDLDetector

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.sizes = []
        def forward(self, x):
            self.sizes.append(len(x))
            return torch.zeros((len(x), 1))

    detector = _LocalDLDetector.__new__(_LocalDLDetector)
    detector.params = ParamDL(100, 'unused', batch_size=2, window_size=1, overlap=0.25, threshold=0.9)
    detector.window_secs = 1
    detector.hop_frac = detector.params.overlap
    detector.device = 'cpu'
    detector.model = Model()
    detector.progress_callback = None
    _, probs = detector.detect(np.zeros(300), collect_probs=True)
    assert len(probs) == 4  # starts 0, 75, 150, 225
    assert detector.model.sizes == [2, 2]


def test_dl_model_loading_preserves_grad_state(monkeypatch):
    torch = pytest.importorskip('torch')
    import hfoGUI.core.Detector as detector_module
    monkeypatch.setattr(detector_module, 'load_dl_model', lambda *args: (torch.nn.Identity(), None))
    detector = detector_module._LocalDLDetector.__new__(detector_module._LocalDLDetector)
    detector.params = detector_module.ParamDL(1000, 'unused')
    detector.device = 'cpu'
    detector.progress_callback = None
    with torch.enable_grad():
        detector._load_model()
        assert torch.is_grad_enabled()


def test_dl_segment_classification_preserves_grad_state(monkeypatch):
    torch = pytest.importorskip('torch')
    import hfoGUI.core.Detector as detector_module
    class Model(torch.nn.Module):
        def forward(self, x):
            assert not torch.is_grad_enabled()
            return torch.zeros((len(x), 1))
    monkeypatch.setattr(detector_module, 'load_dl_model', lambda *args: (Model(), None))
    with torch.enable_grad():
        detector_module.dl_classify_segments(np.zeros(1000), 1000, [[0, 100]], 'unused')
        assert torch.is_grad_enabled()
