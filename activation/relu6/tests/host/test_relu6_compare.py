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
    Path(__file__).resolve().parents[1] / "ut/op_kernel/relu6_data/compare_data.py"
)
SCRIPT = Path(os.environ.get("RELU6_COMPARE_SCRIPT", DEFAULT_SCRIPT))


class Relu6CompareTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="relu6-compare-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        shutil.copyfile(SCRIPT, self.root / "compare_data.py")

    def write(self, name, dtype, values):
        path = self.root / f"{name}.bin"
        if dtype == "bfloat16":
            bits = np.asarray(values, dtype=np.float32).view(np.uint32)
            (bits >> 16).astype(np.uint16).tofile(path)
        else:
            np.asarray(values, dtype=dtype).tofile(path)
        return path

    def run_compare(self, dtype):
        return subprocess.run(
            [sys.executable, str(self.root / "compare_data.py"), dtype],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )

    def test_equal_float32_passes(self):
        self.write("golden", "float32", [0.0, 1.0, 6.0])
        self.write("output", "float32", [0.0, 1.0, 6.0])
        self.assertEqual(self.run_compare("float32").returncode, 0)

    def test_float32_mismatch_fails(self):
        self.write("golden", "float32", [0.0, 1.0])
        self.write("output", "float32", [0.0, 0.0])
        self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_float16_mismatch_fails(self):
        self.write("golden", "float16", [0.0, 1.0])
        self.write("output", "float16", [0.0, 0.0])
        self.assertNotEqual(self.run_compare("float16").returncode, 0)

    def test_int32_comparison_is_exact(self):
        self.write("golden", "int32", [1000000001])
        self.write("output", "int32", [1000000000])
        self.assertNotEqual(self.run_compare("int32").returncode, 0)

    def test_bfloat16_compares_last_element(self):
        self.write("golden", "bfloat16", [0.0, 1.0, 6.0])
        self.write("output", "bfloat16", [0.0, 1.0, 0.0])
        self.assertNotEqual(self.run_compare("bfloat16").returncode, 0)
        self.write("output", "bfloat16", [0.0, 1.0, 6.0])
        self.assertEqual(self.run_compare("bfloat16").returncode, 0)

    def test_missing_output_fails(self):
        self.write("golden", "float32", [1.0])
        self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_empty_files_fail(self):
        self.write("golden", "float32", [])
        self.write("output", "float32", [])
        self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_different_lengths_fail(self):
        self.write("golden", "float32", [1.0, 1.0])
        self.write("output", "float32", [1.0])
        self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_partial_element_fails(self):
        self.write("golden", "float32", [1.0])
        path = self.write("output", "float32", [1.0])
        with path.open("ab") as stream:
            stream.write(b"\x00")
        self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_unknown_dtype_fails(self):
        self.assertNotEqual(self.run_compare("not-a-dtype").returncode, 0)


if __name__ == "__main__":
    unittest.main()
