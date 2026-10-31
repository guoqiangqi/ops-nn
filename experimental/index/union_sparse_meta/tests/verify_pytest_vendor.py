"""Run unchanged original tests against the explicitly selected private wheel."""
import json
import os
from pathlib import Path
import sys
import torch_npu  # noqa: F401

os.environ['ASCEND_CUSTOM_OPP_PATH']=os.environ['USM_EXPECTED_VENDOR']
import cann_ops_nn_custom as ops
from bench_simd_backends import provenance
import pytest

# Some original tests prefer cann_ops_nn when a shared installation exists.
# Bind that spelling to the selected private package without changing tests,
# their shapes, expected arrays, or the operator implementation.
sys.modules['cann_ops_nn']=ops
wheel=os.getenv('USM_TORCH_INSTALL_PATH')
if wheel:
    assert Path(ops.__file__).resolve().is_relative_to(Path(wheel).resolve())
print(json.dumps(dict(package=ops.__file__,provenance=provenance())),flush=True)
code=pytest.main(['-q','.'])
print(json.dumps(dict(pytest_exit=code,package=ops.__file__,provenance=provenance())),flush=True)
raise SystemExit(code)
