# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "ut/op_kernel/pow_scalar_and_tensor_data/compare_data.py"
)


class ForeachPowScalarAndTensorCompareTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(
            prefix="foreach-pow-scalar-tensor-compare-"
        )
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        shutil.copyfile(SCRIPT, self.root / "compare_data.py")

    def write(self, kind, index, values):
        path = self.root / f"bfloat16_t_{kind}_t_foreach_pow{index}.bin"
        values = np.asarray(values, dtype=np.float32)
        (values.view(np.uint32) >> 16).astype(np.uint16).tofile(path)
        return path

    def run_compare(self):
        return subprocess.run(
            [sys.executable, "compare_data.py", "bfloat16_t"],
            cwd=self.root,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )

    def test_bfloat16_value_mismatch_fails(self):
        self.write("golden", 0, [1.0, 1.0])
        self.write("output", 0, [100.0, 1.0])
        result = self.run_compare()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("FAILED", result.stdout)

    def test_matching_bfloat16_values_pass(self):
        self.write("golden", 0, [1.0, 2.0])
        self.write("output", 0, [1.0, 2.0])
        self.assertEqual(self.run_compare().returncode, 0)

    def test_missing_output_file_fails(self):
        self.write("golden", 0, [1.0])
        result = self.run_compare()
        self.assertNotEqual(result.returncode, 0)

    def test_incomplete_bfloat16_element_fails(self):
        self.write("golden", 0, [1.0])
        (self.root / "bfloat16_t_output_t_foreach_pow0.bin").write_bytes(b"\x80")
        self.assertNotEqual(self.run_compare().returncode, 0)


if __name__ == "__main__":
    unittest.main()
