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
    Path(__file__).resolve().parents[1] / "ut/op_kernel/sub_list_data/compare_data.py"
)


class ForeachSubListCompareTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="foreach-sub-list-compare-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        shutil.copyfile(SCRIPT, self.root / "compare_data.py")

    def write(self, dtype, kind, index, values):
        path = self.root / f"{dtype}_{kind}_t_foreach_sub{index}.bin"
        values = np.asarray(values, dtype=np.float32)
        if dtype == "bfloat16_t":
            (values.view(np.uint32) >> 16).astype(np.uint16).tofile(path)
        else:
            values.astype(np.dtype(dtype)).tofile(path)
        return path

    def run_compare(self, dtype):
        return subprocess.run(
            [sys.executable, "compare_data.py", dtype],
            cwd=self.root,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )

    def test_int32_nearby_value_mismatch_fails(self):
        self.write("int32", "golden", 0, [1_000_000])
        self.write("int32", "output", 0, [999_999])
        result = self.run_compare("int32")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("FAILED", result.stdout)

    def test_matching_int32_values_pass(self):
        self.write("int32", "golden", 0, [1_000_000])
        self.write("int32", "output", 0, [1_000_000])
        self.assertEqual(self.run_compare("int32").returncode, 0)

    def test_bfloat16_mismatch_fails(self):
        self.write("bfloat16_t", "golden", 0, [1.0])
        self.write("bfloat16_t", "output", 0, [100.0])
        result = self.run_compare("bfloat16_t")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("FAILED", result.stdout)

    def test_matching_bfloat16_values_pass(self):
        self.write("bfloat16_t", "golden", 0, [1.0, 2.0])
        self.write("bfloat16_t", "output", 0, [1.0, 2.0])
        self.assertEqual(self.run_compare("bfloat16_t").returncode, 0)

    def test_missing_output_file_fails(self):
        for index in range(3):
            self.write("float32", "golden", index, [1.0, 2.0])
            if index != 2:
                self.write("float32", "output", index, [1.0, 2.0])
        result = self.run_compare("float32")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("file count mismatch", result.stdout)

    def test_wrong_index_pair_fails(self):
        self.write("float32", "golden", 0, [1.0])
        self.write("float32", "golden", 1, [1.0])
        self.write("float32", "output", 0, [1.0])
        self.write("float32", "output", 2, [1.0])
        self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_empty_output_file_fails(self):
        self.write("float32", "golden", 0, [1.0])
        self.write("float32", "output", 0, [])
        self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_element_count_mismatch_fails(self):
        self.write("float32", "golden", 0, [1.0, 2.0])
        self.write("float32", "output", 0, [1.0])
        self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_matching_float32_values_pass(self):
        self.write("float32", "golden", 0, [1.0, 2.0])
        self.write("float32", "output", 0, [1.0, 2.0])
        self.assertEqual(self.run_compare("float32").returncode, 0)


if __name__ == "__main__":
    unittest.main()
