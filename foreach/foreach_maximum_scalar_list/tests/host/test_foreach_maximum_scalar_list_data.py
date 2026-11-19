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
    / "ut/op_kernel/maximum_scalar_list_data/compare_data.py"
)
SCRIPT = Path(
    os.environ.get("FOREACH_MAXIMUM_SCALAR_LIST_COMPARE_SCRIPT", DEFAULT_SCRIPT)
)


class ForeachMaximumScalarListCompareTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(
            prefix="foreach-maximum-scalar-list-compare-"
        )
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        shutil.copyfile(SCRIPT, self.root / "compare_data.py")

    def write(self, dtype, kind, index, values):
        path = self.root / f"{dtype}_{kind}_t_foreach_maximum{index}.bin"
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

    def test_bfloat16_tolerance_is_enforced(self):
        self.make_files("bfloat16_t")
        self.write("bfloat16_t", "output", 0, [0.0, 1.0078125, 2.0])
        self.assertNotEqual(self.run_compare("bfloat16_t").returncode, 0)

    def test_missing_output_fails(self):
        self.make_files("float32")
        (self.root / "float32_output_t_foreach_maximum1.bin").unlink()
        self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_different_indices_fail_even_with_same_file_count(self):
        self.make_files("float32")
        (self.root / "float32_output_t_foreach_maximum1.bin").unlink()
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
        path = self.root / "float32_output_t_foreach_maximum0.bin"
        with path.open("ab") as stream:
            stream.write(b"\x00")
        self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_unknown_dtype_fails(self):
        self.assertNotEqual(self.run_compare("not-a-dtype").returncode, 0)


class ForeachMaximumScalarListDataTest(unittest.TestCase):
    def test_inputs_cover_both_sides_of_scalar_for_each_dtype(self):
        import importlib.util
        import types
        from unittest.mock import patch

        try:
            import ml_dtypes
        except ImportError:
            ml_dtypes = None
        generator = Path(
            os.environ.get(
                "FOREACH_MAXIMUM_SCALAR_LIST_GEN_SCRIPT",
                Path(__file__).resolve().parents[1]
                / "ut/op_kernel/maximum_scalar_list_data/gen_data.py",
            )
        )
        fake_tf = types.ModuleType("tensorflow")
        fake_tf.bfloat16 = types.SimpleNamespace(
            as_numpy_dtype=ml_dtypes.bfloat16 if ml_dtypes else np.float32
        )
        spec = importlib.util.spec_from_file_location("foreach_maximum_data", generator)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"tensorflow": fake_tf}):
            spec.loader.exec_module(module)
        cwd = os.getcwd()
        random_state = np.random.get_state()
        try:
            with tempfile.TemporaryDirectory(
                prefix="foreach-maximum-generator-"
            ) as directory:
                try:
                    os.chdir(directory)
                    cases = [
                        ("int32", np.int32),
                        ("float16", np.float16),
                        ("float32", np.float32),
                    ]
                    if ml_dtypes:
                        cases.append(("bfloat16_t", ml_dtypes.bfloat16))
                    for name, dtype in cases:
                        with self.subTest(dtype=name):
                            np.random.seed(42)
                            module.gen_data_and_golden("{{64}, {64}, {64}}", name)
                            for index in range(3):
                                with self.subTest(dtype=name, index=index):
                                    x = np.fromfile(
                                        f"{name}_input_t_foreach_maximum{index}.bin",
                                        dtype=dtype,
                                    ).astype(np.float32)
                                    golden = np.fromfile(
                                        f"{name}_golden_t_foreach_maximum{index}.bin",
                                        dtype=dtype,
                                    ).astype(np.float32)
                                    self.assertEqual(x.size, 64)
                                    self.assertTrue(np.any(x < index))
                                    self.assertTrue(np.any(x > index))
                                    np.testing.assert_array_equal(
                                        golden, np.maximum(x, index)
                                    )
                finally:
                    os.chdir(cwd)
        finally:
            np.random.set_state(random_state)
            os.chdir(cwd)


if __name__ == "__main__":
    unittest.main()
