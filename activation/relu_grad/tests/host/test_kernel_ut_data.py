#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Run the real kernel UT generator and validate its binary file contract."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

GENERATOR = Path(
    os.environ.get(
        "RELU_GRAD_DATA_GENERATOR",
        Path(__file__).resolve().parents[1] / "ut/op_kernel/relu_grad_data/gen_data.py",
    )
)


class KernelUtDataTest(unittest.TestCase):
    def _check_generated_files(self, directory, dtype_name, count):
        dtype = np.dtype(dtype_name)
        arrays = []
        for name in ["input_gradients.bin", "input_features.bin", "golden.bin"]:
            path = Path(directory) / name
            self.assertEqual(path.stat().st_size, count * dtype.itemsize)
            value = np.fromfile(path, dtype=dtype)
            self.assertEqual(value.size, count)
            self.assertTrue(np.isfinite(value).all())
            arrays.append(value)
        gradients, features, golden = arrays
        if count:
            self.assertTrue((np.abs(gradients) <= 2).all())
            self.assertTrue((np.abs(features) <= 2).all())
        # Check the documented derivative on finite random inputs.
        np.testing.assert_array_equal(golden[features > 0], gradients[features > 0])
        np.testing.assert_array_equal(
            golden[features <= 0], np.zeros_like(golden[features <= 0])
        )

    def test_cli_generates_typed_kernel_inputs_and_golden(self):
        for dtype_name in ["float16", "float32"]:
            for shape_text, count in [("(256)", 256), ("(2, 3)", 6), ("(0)", 0)]:
                with self.subTest(dtype=dtype_name, shape=shape_text):
                    with tempfile.TemporaryDirectory() as directory:
                        result = subprocess.run(
                            [sys.executable, str(GENERATOR), shape_text, dtype_name],
                            cwd=directory,
                            capture_output=True,
                            text=True,
                            check=False,
                        )
                        self.assertEqual(
                            result.returncode, 0, result.stdout + result.stderr
                        )
                        self._check_generated_files(directory, dtype_name, count)


if __name__ == "__main__":
    unittest.main()
