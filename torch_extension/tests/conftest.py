import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
_src_root = os.path.dirname(_here)

# Remove the source tree from sys.path so that the installed cann_ops_nn
# wheel in site-packages is used instead of the source stub (which has no
# staged operator files). pytest re-adds tests/ to sys.path during
# collection, so utils.common remains importable.
sys.path[:] = [p for p in sys.path if p != "" and os.path.abspath(p) != _src_root]
