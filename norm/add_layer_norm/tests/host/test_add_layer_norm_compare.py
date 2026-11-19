# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


DEFAULT_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "ut/op_kernel/add_layer_norm_data/compare_data.py"
)
SCRIPT = Path(os.environ.get("ADD_LAYER_NORM_COMPARE_SCRIPT", DEFAULT_SCRIPT))
OUTPUTS = ("y", "mean", "rstd", "x")


class AddLayerNormCompareTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="add-layer-norm-compare-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        shutil.copyfile(SCRIPT, self.root / "compare_data.py")

    def write(self, dtype, kind, name, values):
        path = self.root / f"{dtype}_{kind}_{name}.bin"
        file_dtype = "float32" if name in ("mean", "rstd") else dtype
        if file_dtype == "bfloat16_t":
            bits = np.asarray(values, dtype=np.float32).view(np.uint32)
            (bits >> 16).astype(np.uint16).tofile(path)
        else:
            np.asarray(values, dtype=file_dtype).tofile(path)
        return path

    def make_files(self, dtype):
        for name in OUTPUTS:
            self.write(dtype, "golden", name, [0.5, 1.0, 2.0])
            self.write(dtype, "output", name, [0.5, 1.0, 2.0])

    def run_compare(self, dtype):
        return subprocess.run(
            [sys.executable, str(self.root / "compare_data.py"), dtype],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )

    def test_equal_float32_outputs_pass(self):
        self.make_files("float32")
        result = self.run_compare("float32")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("PASSED", result.stdout)

    def test_each_output_mismatch_fails(self):
        for name in OUTPUTS:
            with self.subTest(name=name):
                self.make_files("float32")
                self.write("float32", "output", name, [0.5, 1.0, 0.0])
                self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_float16_statistics_are_compared_as_float32(self):
        self.make_files("float16")
        self.write("float16", "output", "rstd", [0.5, 1.0, 0.0])
        self.assertNotEqual(self.run_compare("float16").returncode, 0)
        self.make_files("float16")
        self.assertEqual(self.run_compare("float16").returncode, 0)

    def test_bfloat16_compares_last_element(self):
        self.make_files("bfloat16_t")
        self.write("bfloat16_t", "output", "x", [0.5, 1.0, 0.0])
        self.assertNotEqual(self.run_compare("bfloat16_t").returncode, 0)
        self.make_files("bfloat16_t")
        self.assertEqual(self.run_compare("bfloat16_t").returncode, 0)

    def test_small_near_zero_error_uses_absolute_tolerance(self):
        self.make_files("float32")
        self.write("float32", "golden", "y", [0.0, 1.0, 2.0])
        self.write("float32", "output", "y", [0.000009, 1.0, 2.0])
        self.assertEqual(self.run_compare("float32").returncode, 0)
        self.write("float32", "output", "y", [0.00002, 1.0, 2.0])
        self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_missing_output_fails(self):
        self.make_files("float32")
        (self.root / "float32_output_mean.bin").unlink()
        self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_empty_output_fails(self):
        self.make_files("float32")
        self.write("float32", "golden", "y", [])
        self.write("float32", "output", "y", [])
        self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_different_lengths_fail_even_if_values_broadcast(self):
        self.make_files("float32")
        self.write("float32", "golden", "y", [1.0, 1.0])
        self.write("float32", "output", "y", [1.0])
        self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_partial_element_fails(self):
        self.make_files("float32")
        with (self.root / "float32_output_y.bin").open("ab") as stream:
            stream.write(b"\x00")
        self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_unknown_dtype_fails(self):
        self.assertNotEqual(self.run_compare("not-a-dtype").returncode, 0)


if __name__ == "__main__":
    unittest.main()
