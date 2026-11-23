"""Operator-local zero-copy alias via the installed TorchNPU from_blob API."""
from functools import lru_cache
from pathlib import Path
import importlib.util
import sys

@lru_cache(maxsize=1)
def _extension():
    name = "megamoe_format50_owner080"
    path = (Path(__file__).parent / "_native" / (name + ".so")).resolve()
    if not path.is_file():
        raise RuntimeError("Build/install the MegaMoE format50 owner extension first: " + str(path))
    if name in sys.modules:
        module = sys.modules[name]
        if Path(module.__file__).resolve() != path:
            raise RuntimeError("A different format50 owner extension is already loaded")
        return module
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[name] = module
    return module

def physical_view(weight):
    return _extension().format50_physical_view(weight)
