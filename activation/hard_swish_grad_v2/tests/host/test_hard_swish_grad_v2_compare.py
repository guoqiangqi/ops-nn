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
    / "ut/op_kernel/hard_swish_grad_v2_data/compare_data.py"
)
SCRIPT = Path(os.environ.get("HARD_SWISH_GRAD_V2_COMPARE_SCRIPT", DEFAULT_SCRIPT))


class HardSwishGradV2CompareTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="hard_swish_grad_v2-compare-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        shutil.copyfile(SCRIPT, self.root / "compare_data.py")

    def write_values(self, dtype, kind, values):
        path = self.root / f"{dtype}_{'golden' if kind == 'golden' else 'npuout'}.bin"
        if dtype == "bfloat16_t":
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

    def test_equal_float32_results_pass(self):
        self.write_values("float32", "golden", [0.0, -1.0, 3.0])
        self.write_values("float32", "output", [0.0, -1.0, 3.0])
        result = self.run_compare("float32")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("PASSED", result.stdout)

    def test_different_float32_results_fail(self):
        self.write_values("float32", "golden", [0.0, 1.0])
        self.write_values("float32", "output", [0.0, 0.0])
        result = self.run_compare("float32")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("FAILED", result.stdout)

    def test_different_float16_results_fail(self):
        self.write_values("float16", "golden", [0.0, 1.0])
        self.write_values("float16", "output", [0.0, 0.0])
        self.assertNotEqual(self.run_compare("float16").returncode, 0)

    def test_bfloat16_compares_every_element(self):
        self.write_values("bfloat16_t", "golden", [1.0, -2.0, 0.5])
        self.write_values("bfloat16_t", "output", [1.0, -2.0, 0.0])
        self.assertNotEqual(self.run_compare("bfloat16_t").returncode, 0)
        self.write_values("bfloat16_t", "output", [1.0, -2.0, 0.5])
        self.assertEqual(self.run_compare("bfloat16_t").returncode, 0)

    def test_missing_output_fails(self):
        self.write_values("float32", "golden", [1.0])
        self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_different_lengths_fail_even_if_values_broadcast(self):
        self.write_values("float32", "golden", [1.0, 1.0])
        self.write_values("float32", "output", [1.0])
        self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_empty_files_fail(self):
        self.write_values("float32", "golden", [])
        self.write_values("float32", "output", [])
        self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_partial_element_fails(self):
        self.write_values("float32", "golden", [1.0])
        output = self.write_values("float32", "output", [1.0])
        with output.open("ab") as stream:
            stream.write(b"\x00")
        self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_unknown_dtype_fails(self):
        self.assertNotEqual(self.run_compare("not-a-dtype").returncode, 0)


if __name__ == "__main__":
    unittest.main()
