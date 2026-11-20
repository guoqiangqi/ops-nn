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

SCRIPT = Path(__file__).resolve().parents[1] / "ut/op_kernel/log10_data/compare_data.py"


class ForeachLog10CompareTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="foreach-log10-compare-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        shutil.copyfile(SCRIPT, self.root / "compare_data.py")

    def write(self, kind, index, values):
        path = self.root / f"float32_{kind}_t_foreach_log10_{index}.bin"
        np.asarray(values, dtype=np.float32).tofile(path)
        return path

    def run_compare(self):
        return subprocess.run(
            [sys.executable, "compare_data.py", "float32"],
            cwd=self.root,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )

    def test_missing_output_file_fails(self):
        for index in range(3):
            self.write("golden", index, [1.0, 2.0])
            if index != 1:
                self.write("output", index, [1.0, 2.0])
        result = self.run_compare()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("file count mismatch", result.stdout)

    def test_wrong_index_pair_fails(self):
        self.write("golden", 0, [1.0])
        self.write("golden", 1, [1.0])
        self.write("output", 0, [1.0])
        self.write("output", 2, [1.0])
        self.assertNotEqual(self.run_compare().returncode, 0)

    def test_empty_output_file_fails(self):
        self.write("golden", 0, [1.0])
        self.write("output", 0, [])
        self.assertNotEqual(self.run_compare().returncode, 0)

    def test_element_count_mismatch_fails(self):
        self.write("golden", 0, [1.0, 2.0])
        self.write("output", 0, [1.0])
        self.assertNotEqual(self.run_compare().returncode, 0)

    def test_matching_outputs_pass(self):
        self.write("golden", 0, [1.0, 2.0])
        self.write("output", 0, [1.0, 2.0])
        self.assertEqual(self.run_compare().returncode, 0)

    def test_no_files_fails(self):
        self.assertNotEqual(self.run_compare().returncode, 0)


if __name__ == "__main__":
    unittest.main()
