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
    / "ut/op_kernel/round_off_number_data/compare_data.py"
)
SCRIPT = Path(os.environ.get("FOREACH_ROUND_OFF_NUMBER_COMPARE_SCRIPT", DEFAULT_SCRIPT))


class ForeachRoundOffNumberCompareTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(
            prefix="foreach-round-off-number-compare-"
        )
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        shutil.copyfile(SCRIPT, self.root / "compare_data.py")

    def write(self, dtype, kind, index, values):
        path = self.root / f"{dtype}_{kind}_t_foreach_round_off_number{index}.bin"
        if dtype == "bfloat16_t":
            bits = np.asarray(values, dtype=np.float32).view(np.uint32)
            (bits >> 16).astype(np.uint16).tofile(path)
        else:
            np.asarray(values, dtype=dtype).tofile(path)
        return path

    def make_files(self, dtype):
        for index in range(3):
            self.write(dtype, "golden", index, [0.0, 1.0, 2.0])
            self.write(dtype, "output", index, [0.0, 1.0, 2.0])

    def run_compare(self, dtype):
        return subprocess.run(
            [sys.executable, str(self.root / "compare_data.py"), dtype],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )

    def test_three_matching_outputs_pass(self):
        self.make_files("float32")
        self.assertEqual(self.run_compare("float32").returncode, 0)

    def test_mismatch_in_one_list_element_fails(self):
        self.make_files("float32")
        self.write("float32", "output", 1, [0.0, 1.0, 0.0])
        self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_float16_mismatch_fails(self):
        self.make_files("float16")
        self.write("float16", "output", 2, [0.0, 1.0, 0.0])
        self.assertNotEqual(self.run_compare("float16").returncode, 0)

    def test_bfloat16_compares_last_element(self):
        self.make_files("bfloat16_t")
        self.write("bfloat16_t", "output", 2, [0.0, 1.0, 0.0])
        self.assertNotEqual(self.run_compare("bfloat16_t").returncode, 0)
        self.make_files("bfloat16_t")
        self.assertEqual(self.run_compare("bfloat16_t").returncode, 0)

    def test_int32_existing_tolerance_is_preserved(self):
        self.make_files("int32")
        self.write("int32", "golden", 0, [10000])
        self.write("int32", "output", 0, [10001])
        self.assertEqual(self.run_compare("int32").returncode, 0)
        self.write("int32", "output", 0, [10002])
        self.assertNotEqual(self.run_compare("int32").returncode, 0)

    def test_int16_existing_tolerance_is_preserved(self):
        self.make_files("int16")
        self.write("int16", "golden", 0, [10000])
        self.write("int16", "output", 0, [10001])
        self.assertEqual(self.run_compare("int16").returncode, 0)
        self.write("int16", "output", 0, [10002])
        self.assertNotEqual(self.run_compare("int16").returncode, 0)

    def test_bfloat16_tolerance_matches_the_existing_test_setting(self):
        self.make_files("bfloat16_t")
        self.write("bfloat16_t", "output", 0, [0.0, 1.0078125, 2.0])
        self.assertNotEqual(self.run_compare("bfloat16_t").returncode, 0)

    def test_missing_output_fails(self):
        self.make_files("float32")
        (self.root / "float32_output_t_foreach_round_off_number1.bin").unlink()
        self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_different_indices_fail_even_with_same_file_count(self):
        self.make_files("float32")
        (self.root / "float32_output_t_foreach_round_off_number1.bin").unlink()
        self.write("float32", "output", 3, [0.0, 1.0, 2.0])
        self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_empty_pair_fails(self):
        self.make_files("float32")
        self.write("float32", "golden", 0, [])
        self.write("float32", "output", 0, [])
        self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_different_lengths_fail(self):
        self.make_files("float32")
        self.write("float32", "golden", 0, [1.0, 1.0])
        self.write("float32", "output", 0, [1.0])
        self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_partial_element_fails(self):
        self.make_files("float32")
        path = self.root / "float32_output_t_foreach_round_off_number0.bin"
        with path.open("ab") as stream:
            stream.write(b"\x00")
        self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_unknown_dtype_fails(self):
        self.assertNotEqual(self.run_compare("not-a-dtype").returncode, 0)


if __name__ == "__main__":
    unittest.main()
