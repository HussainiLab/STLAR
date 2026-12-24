import importlib
import importlib.util
import sys
import re
import pathlib

# Lightweight version extraction (no heavy imports)
try:
    _root = pathlib.Path(__file__).parent.parent
    _main_text = (_root / 'hfoGUI' / 'core' / 'version.py').read_text(encoding='utf-8')
    _m = re.search(r"version\s*=\s*['\"]([^'\"]+)['\"]", _main_text)
    version = _m.group(1) if _m else '0.0.0'
except Exception:
    version = '0.0.0'

# Alias key submodules so imports like `stlar.core` resolve
_ALIASED = ('core', 'dl_training')
for sub in _ALIASED:
    sys.modules[f'stlar.{sub}'] = importlib.import_module(f'hfoGUI.{sub}')


class _AliasFinder:
    """Resolve `stlar.core.X` (and dl_training) to the SAME module object as `hfoGUI.core.X`.

    Aliasing only the packages made Python load a second copy of every submodule imported through
    the `stlar.` name: two copies of module state, and the second copy rebound the package attribute
    (hfoGUI.core.Detector) to itself, so monkeypatching or isinstance checks depended on import order.
    """

    def __init__(self):
        self._real_specs = {}

    def find_spec(self, fullname, path=None, target=None):
        parts = fullname.split('.')
        if len(parts) < 3 or parts[0] != 'stlar' or parts[1] not in _ALIASED:
            return None
        # origin: `python -m` puts it in sys.argv[0]
        real = importlib.util.find_spec('hfoGUI.' + '.'.join(parts[1:]))
        return importlib.util.spec_from_loader(fullname, self, origin=getattr(real, 'origin', None))

    def create_module(self, spec):
        module = importlib.import_module('hfoGUI.' + spec.name.split('.', 1)[1])
        self._real_specs[spec.name] = module.__spec__
        sys.modules[spec.name] = module
        return module

    def get_code(self, fullname):
        """Needed by `python -m stlar.dl_training.train` (runpy asks the loader for the code object)."""
        real = 'hfoGUI.' + fullname.split('.', 1)[1]
        return importlib.util.find_spec(real).loader.get_code(real)

    def exec_module(self, module):
        # Already executed under its hfoGUI name. importlib has just replaced module.__spec__ with
        # the alias spec; restore the real one so relative imports keep __package__ == __spec__.parent.
        real = self._real_specs.pop(module.__spec__.name, None)
        if real is not None:
            module.__spec__ = real


if not any(isinstance(f, _AliasFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _AliasFinder())

# Convenience: expose `run` like original (may require GUI deps at runtime)
try:
    from hfoGUI.main import run  # noqa: F401
except Exception:
    pass

