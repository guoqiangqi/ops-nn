import os
import sys
import importlib
import logging

logger = logging.getLogger(__name__)


def _discover_ops():
    ops = {}
    current_dir = os.path.dirname(os.path.abspath(__file__))

    ops_nn_root = os.path.normpath(os.path.join(current_dir, '..', '..', '..'))
    if os.path.isdir(ops_nn_root):
        for cat in sorted(os.listdir(ops_nn_root)):
            cat_path = os.path.join(ops_nn_root, cat)
            if not os.path.isdir(cat_path) or cat.startswith(('.', '_')):
                continue
            for name in sorted(os.listdir(cat_path)):
                torch_ext = os.path.join(cat_path, name, 'torch_ext')
                if os.path.isdir(torch_ext) and os.path.isfile(os.path.join(torch_ext, '__init__.py')):
                    ops[name] = os.path.normpath(torch_ext)

    if not ops:
        _skip = frozenset(('graph_convert',))
        for entry in sorted(os.listdir(current_dir)):
            if entry in _skip or entry.startswith(('.', '_')):
                continue
            pkg_dir = os.path.join(current_dir, entry)
            init_file = os.path.join(pkg_dir, '__init__.py')
            if os.path.isdir(pkg_dir) and os.path.isfile(init_file):
                ops[entry] = pkg_dir

    return ops


for _name, _path in _discover_ops().items():
    if _path not in sys.path:
        sys.path.insert(0, _path)

    _graph_dir = os.path.join(os.path.dirname(_path), 'graph_convert')
    if os.path.isdir(_graph_dir) and _graph_dir not in sys.path:
        sys.path.insert(0, _graph_dir)

    try:
        _mod = importlib.import_module(_name)
        if hasattr(_mod, _name):
            globals()[_name] = getattr(_mod, _name)
    except ImportError as e:
        logger.warning("Failed to load op '%s': %s", _name, e)
    try:
        _gmod = importlib.import_module('graph_convert_%s' % _name)
        _func = 'convert_%s' % _name
        if hasattr(_gmod, _func):
            globals()[_func] = getattr(_gmod, _func)
    except ImportError:
        pass


try:
    del _discover_ops, _name, _path, _mod, _gmod, _func
except NameError:
    pass
