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
    Path(__file__).resolve().parents[1] / "ut/op_kernel/copy_data/compare_data.py"
)
SCRIPT = Path(os.environ.get("FOREACH_COPY_COMPARE_SCRIPT", DEFAULT_SCRIPT))


class ForeachCopyCompareTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="foreach-copy-compare-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        shutil.copyfile(SCRIPT, self.root / "compare_data.py")

    def write(self, dtype, kind, index, values):
        path = self.root / f"{dtype}_{kind}_t_foreach_copy_{index}.bin"
        if dtype == "bfloat16_t":
            bits = np.asarray(values, dtype=np.float32).view(np.uint32)
            (bits >> 16).astype(np.uint16).tofile(path)
        else:
            np.asarray(values, dtype=dtype.removesuffix("_t")).tofile(path)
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

    def test_integer_and_boolean_results_are_compared_exactly(self):
        for dtype in (
            "int8_t",
            "uint8_t",
            "int16_t",
            "uint16_t",
            "int32_t",
            "uint32_t",
            "int64_t",
            "uint64_t",
            "bool",
        ):
            with self.subTest(dtype=dtype):
                self.make_files(dtype)
                self.assertEqual(self.run_compare(dtype).returncode, 0)
                self.write(dtype, "output", 0, [0, 0, 0])
                self.assertNotEqual(self.run_compare(dtype).returncode, 0)

    def test_wide_integer_boundaries_are_not_rounded(self):
        for dtype in ("int64_t", "uint64_t"):
            with self.subTest(dtype=dtype):
                self.make_files(dtype)
                maximum = np.iinfo(dtype.removesuffix("_t")).max
                self.write(dtype, "golden", 0, [maximum])
                self.write(dtype, "output", 0, [maximum])
                self.assertEqual(self.run_compare(dtype).returncode, 0)
                self.write(dtype, "output", 0, [maximum - 1])
                self.assertNotEqual(self.run_compare(dtype).returncode, 0)

    def test_float64_is_read_as_float64(self):
        self.make_files("float64")
        self.assertEqual(self.run_compare("float64").returncode, 0)
        self.write("float64", "output", 1, [0, 1, 0])
        self.assertNotEqual(self.run_compare("float64").returncode, 0)

    def test_generator_varies_integer_and_boolean_inputs(self):
        import importlib.util
        import types
        from unittest.mock import patch

        import ml_dtypes

        generator = (
            Path(__file__).resolve().parents[1] / "ut/op_kernel/copy_data/gen_data.py"
        )
        spec = importlib.util.spec_from_file_location("copy_generator", generator)
        module = importlib.util.module_from_spec(spec)
        fake_tf = types.SimpleNamespace(
            bfloat16=types.SimpleNamespace(as_numpy_dtype=ml_dtypes.bfloat16)
        )
        with patch.dict(sys.modules, {"tensorflow": fake_tf}):
            spec.loader.exec_module(module)
        previous = Path.cwd()
        try:
            os.chdir(self.root)
            np.random.seed(314159)
            for dtype in (
                "int8_t",
                "uint8_t",
                "int16_t",
                "uint16_t",
                "int32_t",
                "uint32_t",
                "int64_t",
                "uint64_t",
                "bool",
            ):
                with self.subTest(dtype=dtype):
                    module.gen_data_and_golden("{{128}}", dtype)
                    actual = np.fromfile(
                        f"{dtype}_input_t_foreach_copy_0.bin",
                        dtype=dtype.removesuffix("_t"),
                    )
                    golden = np.fromfile(
                        f"{dtype}_golden_t_foreach_copy_0.bin",
                        dtype=dtype.removesuffix("_t"),
                    )
                    np.testing.assert_array_equal(actual, golden)
                    self.assertGreater(len(np.unique(actual)), 1)
                    self.assertEqual(actual[0], 1)
        finally:
            os.chdir(previous)

    def test_missing_output_fails(self):
        self.make_files("float32")
        (self.root / "float32_output_t_foreach_copy_1.bin").unlink()
        self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_different_indices_fail_even_with_same_file_count(self):
        self.make_files("float32")
        (self.root / "float32_output_t_foreach_copy_1.bin").unlink()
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
        path = self.root / "float32_output_t_foreach_copy_0.bin"
        with path.open("ab") as stream:
            stream.write(b"\x00")
        self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_unknown_dtype_fails(self):
        self.assertNotEqual(self.run_compare("not-a-dtype").returncode, 0)


if __name__ == "__main__":
    unittest.main()
