"""`stlar.core.X` must be the same module object as `hfoGUI.core.X` (2026-12): aliasing only the
packages loaded a second copy of each submodule imported through the stlar name."""
import importlib


def test_stlar_submodules_are_the_hfogui_modules():
    import stlar  # noqa: F401
    for name in ("core.Detector", "core.Score", "core.Tint_Matlab", "dl_training.model"):
        a = importlib.import_module("stlar." + name)
        b = importlib.import_module("hfoGUI." + name)
        assert a is b, name


def test_from_import_through_stlar_shares_state():
    from stlar.core.Detector import consensus_detect_events as c1
    from hfoGUI.core.Detector import consensus_detect_events as c2
    assert c1 is c2
