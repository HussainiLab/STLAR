import importlib
import sys
import re
import pathlib

# Lightweight version extraction (no heavy imports)
try:
    _root = pathlib.Path(__file__).parent.parent
    _main_text = (_root / 'hfoGUI' / '__main__.py').read_text(encoding='utf-8')
    _m = re.search(r"version\s*=\s*['\"]([^'\"]+)['\"]", _main_text)
    version = _m.group(1) if _m else '0.0.0'
except Exception:
    version = '0.0.0'

# Alias key submodules so imports like `stlar.core` resolve
# NOTE: We avoid importing 'exporters' at module level because it depends on Qt/pyqtgraph
# and requires QApplication to be created first. Instead, use lazy imports.
_ALIASED = ('core', 'dl_training', 'intan_rhd_format')
for sub in _ALIASED:
    sys.modules[f'stlar.{sub}'] = importlib.import_module(f'hfoGUI.{sub}')


class _AliasFinder:
    """Resolve `stlar.core.X` (and dl_training) to the SAME module object as `hfoGUI.core.X`.

    Aliasing only the packages made Python load a second copy of every submodule imported through
    the `stlar.` name: two copies of module state, and the second copy rebound the package attribute
    (hfoGUI.core.Detector) to itself, so monkeypatching or isinstance checks depended on import order.
    """

    def find_spec(self, fullname, path=None, target=None):
        import importlib.util
        parts = fullname.split('.')
        if len(parts) < 3 or parts[0] != 'stlar' or parts[1] not in _ALIASED:
            return None
        return importlib.util.spec_from_loader(fullname, self)

    def create_module(self, spec):
        module = importlib.import_module('hfoGUI.' + spec.name.split('.', 1)[1])
        sys.modules[spec.name] = module
        return module

    def exec_module(self, module):
        pass  # already executed under its hfoGUI name


if not any(isinstance(f, _AliasFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _AliasFinder())

# Convenience: expose `run` like original (may require GUI deps at runtime)
try:
    from hfoGUI.main import run  # noqa: F401
except Exception:
    pass

