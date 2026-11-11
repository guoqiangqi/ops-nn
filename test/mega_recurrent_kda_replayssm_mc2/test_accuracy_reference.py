"""CPU analytical checks for the standalone reference; no NPU access."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.skipif(importlib.util.find_spec('torch') is None, reason='CPU PyTorch is required')
def test_cpu_analytical_reference_and_negative_controls():
    script = Path(__file__).with_name('probe_mc2_accuracy.py')
    result = subprocess.run([sys.executable, str(script), '--cpu-self-test'],
                            env=dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD='0'),
                            check=True, capture_output=True, text=True)
    assert '"CPU_self_test": "passed"' in result.stdout
    assert '"NPU_accessed": false' in result.stdout
