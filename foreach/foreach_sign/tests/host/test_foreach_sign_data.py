# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

DEFAULT_COMPARE = (
    Path(__file__).resolve().parents[1] / "ut/op_kernel/sign_data/compare_data.py"
)
COMPARE = Path(os.environ.get("FOREACH_SIGN_COMPARE_SCRIPT", DEFAULT_COMPARE))
DEFAULT_GEN = Path(__file__).resolve().parents[1] / "ut/op_kernel/sign_data/gen_data.py"
GENERATOR = Path(os.environ.get("FOREACH_SIGN_GEN_SCRIPT", DEFAULT_GEN))


class SignComparisonTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="foreach-sign-compare-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        shutil.copyfile(COMPARE, self.root / "compare_data.py")

    def write(self, kind, index, values):
        path = self.root / f"int32_{kind}_t_foreach_sign_{index}.bin"
        np.asarray(values, dtype=np.int32).tofile(path)
        return path

    def make_files(self):
        for index in range(3):
            self.write("golden", index, [-1, 0, 1])
            self.write("output", index, [-1, 0, 1])

    def run_compare(self):
        return subprocess.run(
            [sys.executable, str(self.root / "compare_data.py")],
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_matching_files_pass(self):
        self.make_files()
        self.assertEqual(self.run_compare().returncode, 0)

    def test_mismatch_fails(self):
        self.make_files()
        self.write("output", 1, [-1, 1, 1])
        self.assertNotEqual(self.run_compare().returncode, 0)

    def test_same_size_and_mtime_still_compares_content(self):
        self.make_files()
        gold = self.root / "int32_golden_t_foreach_sign_1.bin"
        output = self.write("output", 1, [-1, 1, 1])
        os.utime(gold, (1700000000, 1700000000))
        os.utime(output, (1700000000, 1700000000))
        spec = importlib.util.spec_from_file_location(
            "sign_comparator", self.root / "compare_data.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertFalse(module.compare_data([str(gold)], [str(output)]))

    def test_missing_output_fails(self):
        self.make_files()
        (self.root / "int32_output_t_foreach_sign_1.bin").unlink()
        self.assertNotEqual(self.run_compare().returncode, 0)

    def test_extra_output_fails(self):
        self.make_files()
        self.write("output", 3, [-1, 0, 1])
        self.assertNotEqual(self.run_compare().returncode, 0)

    def test_misaligned_index_fails(self):
        self.make_files()
        (self.root / "int32_output_t_foreach_sign_1.bin").unlink()
        self.write("output", 3, [-1, 0, 1])
        self.assertNotEqual(self.run_compare().returncode, 0)

    def test_empty_files_fail(self):
        self.make_files()
        self.write("golden", 0, [])
        self.write("output", 0, [])
        self.assertNotEqual(self.run_compare().returncode, 0)

    def test_no_files_fail(self):
        self.assertNotEqual(self.run_compare().returncode, 0)

    def test_integer_generators_cover_all_signs(self):
        fake_tf = types.ModuleType("tensorflow")
        fake_tf.bfloat16 = types.SimpleNamespace(as_numpy_dtype=np.float32)
        spec = importlib.util.spec_from_file_location("sign_generator", GENERATOR)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"tensorflow": fake_tf}):
            spec.loader.exec_module(module)
        cwd = os.getcwd()
        state = np.random.get_state()
        try:
            os.chdir(self.root)
            for name, dtype in (
                ("int8", np.int8),
                ("int32", np.int32),
                ("int64", np.int64),
            ):
                with self.subTest(dtype=name):
                    np.random.seed(42)
                    module.gen_data_and_golden("{{128}}", name)
                    x = np.fromfile(f"{name}_input_t_foreach_sign_0.bin", dtype=dtype)
                    golden = np.fromfile(
                        f"{name}_golden_t_foreach_sign_0.bin", dtype=dtype
                    )
                    self.assertTrue(np.any(x < 0))
                    self.assertTrue(np.any(x == 0))
                    self.assertTrue(np.any(x > 0))
                    np.testing.assert_array_equal(golden, np.sign(x))
        finally:
            np.random.set_state(state)
            os.chdir(cwd)


if __name__ == "__main__":
    unittest.main()
