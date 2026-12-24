"""The deep-learning commands without PyTorch: one-line message, exit status 5, no traceback.

PyTorch is optional (requirements-dl.txt / the [dl] extra). Before 2026-12, dl-batch printed a hint and exited 0
(a batch script or CI then treated the run as success) and train-dl / export-dl ended in a raw ModuleNotFoundError
traceback. "No torch" is simulated with an import blocker (tests/_no_torch.py), not `sys.modules['torch'] = None`,
which breaks `import scipy.signal` on SciPy >= 1.18.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from _no_torch import NO_TORCH_PRELUDE
from hfoGUI.batch_status import EXIT_MISSING_DEPENDENCY

ROOT = Path(__file__).resolve().parents[1]


def _stlar_without_torch(*args):
    code = (NO_TORCH_PRELUDE + "\nimport sys\nfrom stlar.__main__ import main_cli\n"
            "sys.argv = ['stlar'] + sys.argv[1:]\nsys.exit(main_cli())")
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    env.update(QT_QPA_PLATFORM="offscreen", MPLBACKEND="Agg")
    return subprocess.run([sys.executable, "-c", code, *map(str, args)], cwd=str(ROOT), env=env,
                          capture_output=True, text=True, timeout=300)


def test_blocker_hides_torch_but_scipy_still_imports():
    code = NO_TORCH_PRELUDE + (
        "\nimport scipy.signal, sys\n"
        "try:\n    import torch\nexcept ModuleNotFoundError:\n    pass\nelse:\n    raise SystemExit('torch imported')\n"
        "assert 'torch' not in sys.modules\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_dl_batch_requires_torch_message(tmp_path):
    egf = tmp_path / "x.egf"
    egf.touch()
    r = _stlar_without_torch("dl-batch", "-f", egf, "--model-path", "model.pt", "--skip-bits2uv")
    out = r.stdout + r.stderr
    assert "Deep Learning detection requires PyTorch" in out, out
    assert r.returncode == EXIT_MISSING_DEPENDENCY == 5, out
    assert "Traceback" not in out


@pytest.mark.parametrize("args", [
    ("train-dl", "--train", "t.csv", "--val", "v.csv"),
    ("export-dl", "--ckpt", "best.pt", "--ts", "model.pt"),
])
def test_train_and_export_without_torch_one_line_exit_5(args):
    r = _stlar_without_torch(*args)
    out = r.stdout + r.stderr
    assert r.returncode == EXIT_MISSING_DEPENDENCY, out
    assert "Traceback" not in out, out
    lines = [ln for ln in out.splitlines() if ln.strip()]
    assert len(lines) == 1, out
    assert "requires PyTorch" in lines[0] and "pip install" in lines[0], out
