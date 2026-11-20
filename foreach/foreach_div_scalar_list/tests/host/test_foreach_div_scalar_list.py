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
    / "ut/op_kernel/div_scalar_list_data/compare_data.py"
)
SCRIPT = Path(os.environ.get("FOREACH_DIV_SCALAR_LIST_COMPARE_SCRIPT", DEFAULT_SCRIPT))


class ForeachDivScalarListCompareTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(
            prefix="foreach-div-scalar-list-compare-"
        )
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        shutil.copyfile(SCRIPT, self.root / "compare_data.py")

    def write(self, dtype, kind, index, values):
        path = self.root / f"{dtype}_{kind}_t_foreach_div{index}.bin"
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

    def test_each_generated_list_detects_zero_initialized_output(self):
        import importlib.util
        import types
        from unittest.mock import patch

        import ml_dtypes

        default = (
            Path(__file__).resolve().parents[1]
            / "ut/op_kernel/div_scalar_list_data/gen_data.py"
        )
        path = Path(os.environ.get("FOREACH_DIV_SCALAR_LIST_GENERATOR_SCRIPT", default))
        spec = importlib.util.spec_from_file_location("div_scalar_list_generator", path)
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
            module.gen_data_and_golden("{{128}, {128}, {128}}", "float32")
            for index in range(3):
                input_values = np.fromfile(
                    self.root / f"float32_input_t_foreach_div{index}.bin",
                    dtype=np.float32,
                )
                expected_values = np.fromfile(
                    self.root / f"float32_golden_t_foreach_div{index}.bin",
                    dtype=np.float32,
                )
                np.testing.assert_allclose(
                    expected_values, input_values / (index + 1), rtol=1e-6, atol=1e-7
                )
                shutil.copyfile(
                    self.root / f"float32_golden_t_foreach_div{index}.bin",
                    self.root / f"float32_output_t_foreach_div{index}.bin",
                )
            self.assertEqual(self.run_compare("float32").returncode, 0)
            for index in range(3):
                with self.subTest(index=index):
                    output = self.root / f"float32_output_t_foreach_div{index}.bin"
                    input_data = np.fromfile(
                        self.root / f"float32_input_t_foreach_div{index}.bin",
                        dtype=np.float32,
                    )
                    np.zeros_like(input_data).tofile(output)
                    self.assertNotEqual(self.run_compare("float32").returncode, 0)
                    shutil.copyfile(
                        self.root / f"float32_golden_t_foreach_div{index}.bin", output
                    )
        finally:
            os.chdir(previous)

    def test_missing_output_fails(self):
        self.make_files("float32")
        (self.root / "float32_output_t_foreach_div1.bin").unlink()
        self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_different_indices_fail_even_with_same_file_count(self):
        self.make_files("float32")
        (self.root / "float32_output_t_foreach_div1.bin").unlink()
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
        path = self.root / "float32_output_t_foreach_div0.bin"
        with path.open("ab") as stream:
            stream.write(b"\x00")
        self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_unknown_dtype_fails(self):
        self.assertNotEqual(self.run_compare("not-a-dtype").returncode, 0)


if __name__ == "__main__":
    unittest.main()
