"""Simulate an environment WITHOUT PyTorch in a child process (helper for tests; not collected by pytest).

`sys.modules['torch'] = None` used to be the simulation. It is not equivalent to a missing package: SciPy >= 1.18
(array-API support) sees a 'torch' entry in sys.modules and dereferences it (`'NoneType' object has no attribute
'Tensor'` inside `import scipy.signal`). The prelude below installs a meta-path finder instead, so `import torch`
(and any torch submodule) raises ModuleNotFoundError exactly as in a real torch-less environment, while
`'torch' in sys.modules` stays False. The real no-torch check is still a clean env (see docs/DEVELOPMENT.md, Running the tests).
"""

NO_TORCH_PRELUDE = r'''
import importlib.abc as _abc, sys as _sys
class _BlockTorch(_abc.MetaPathFinder):
    BLOCKED = ('torch', 'torchvision', 'torchaudio')
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] in self.BLOCKED:
            raise ModuleNotFoundError("No module named '%s'" % name, name=name)
        return None
for _m in [m for m in _sys.modules if m.split('.')[0] in _BlockTorch.BLOCKED]:
    del _sys.modules[_m]
_sys.meta_path.insert(0, _BlockTorch())
'''
