#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Load the packaged FMM extension with real Torch/torch_npu and a sourced CANN SDK."""

import os
import subprocess
import sys
import tempfile
import unittest


class FusedMatmulImportTest(unittest.TestCase):
    def test_fresh_jit_import_without_device_initialization(self):
        script = """
import importlib
import os
from pathlib import Path

import torch_npu

assert not torch_npu.npu.is_initialized()
frontend = importlib.import_module(
    "cann_ops_nn.ops.matmul.fused_mat_mul.fused_mat_mul"
)
extension = frontend.fused_matmul_builder.load()
assert callable(extension.fused_matmul)
Path(extension.__file__).resolve().relative_to(
    Path(os.environ["TORCH_EXTENSIONS_DIR"]).resolve()
)
assert not torch_npu.npu.is_initialized()
"""
        with tempfile.TemporaryDirectory(prefix="fmm_import_") as cache:
            env = os.environ.copy()
            env["TORCH_EXTENSIONS_DIR"] = cache
            env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
            env["MAX_JOBS"] = "1"
            result = subprocess.run(
                [sys.executable, "-B", "-c", script],
                env=env,
                capture_output=True,
                text=True,
                timeout=600,
                check=False,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
