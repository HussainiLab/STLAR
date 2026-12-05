"""Packaging: a non-editable install must ship every subpackage and declare every dependency.

2026-12 review: `packages = ["stlar", "hfoGUI", "spatial_mapper"]` shipped 7 .py files (no hfoGUI.core,
dl_training or spatial_mapper/src), and opencv-python, openpyxl, tqdm, psutil, PeakUtils and
scikit-learn were imported but not declared. (Verified then by installing the wheel into a fresh env.)
"""
import ast
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))

IMPORT_TO_DIST = {"cv2": "opencv-python", "sklearn": "scikit-learn", "peakutils": "PeakUtils",
                  "PIL": "pillow", "pyfftw": "pyfftw"}
OPTIONAL = {"PyQt6", "PySide6", "hfo_detection"}          # guarded fallbacks, never required
LOCAL = {"stlar", "hfoGUI", "spatial_mapper", "core", "src", "initialize_fMap", "batch_ssm", "main",
         "intanutil", "load_intan_rhd_format", "load_intan_rhs_format", "dl_training", "exporters"}


def _third_party_imports():
    mods = set()
    for r in ("stlar", "hfoGUI", "spatial_mapper/src"):
        for p in (ROOT / r).rglob("*.py"):
            for n in ast.walk(ast.parse(p.read_text(encoding="utf-8", errors="replace"))):
                if isinstance(n, ast.Import):
                    mods |= {a.name.split(".")[0] for a in n.names}
                elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
                    mods.add(n.module.split(".")[0])
    return {m for m in mods if m not in sys.stdlib_module_names and m not in LOCAL and m not in OPTIONAL}


def _norm(name):
    return re.split(r"[<>=!~\[ ;]", name, maxsplit=1)[0].strip().lower().replace("_", "-")


def test_every_import_is_declared():
    proj = PYPROJECT["project"]
    declared = {_norm(d) for d in proj["dependencies"]}
    for extra in proj.get("optional-dependencies", {}).values():
        declared |= {_norm(d) for d in extra}
    missing = sorted(m for m in _third_party_imports()
                     if _norm(IMPORT_TO_DIST.get(m, m)) not in declared and m != "pytest")
    assert not missing, f"imported but not declared in pyproject.toml: {missing}"


def test_subpackages_are_found():
    from setuptools import find_namespace_packages
    find = PYPROJECT["tool"]["setuptools"]["packages"]["find"]
    pkgs = set(find_namespace_packages(where=str(ROOT), include=find["include"], exclude=find.get("exclude", [])))
    for p in ("hfoGUI.core", "hfoGUI.dl_training", "spatial_mapper.src", "spatial_mapper.src.core.processors",
              "hfoGUI.core.load_intan_rhd_format.intanutil"):
        assert p in pkgs, p
    assert not any("tests" in p.split(".") or "examples" in p.split(".") for p in pkgs)
