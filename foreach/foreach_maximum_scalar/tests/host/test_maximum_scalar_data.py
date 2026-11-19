# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import importlib.util
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

try:
    import ml_dtypes
except ImportError:
    ml_dtypes = None

GENERATOR = Path(
    os.environ.get(
        "FOREACH_MAXIMUM_SCALAR_GEN_SCRIPT",
        Path(__file__).resolve().parents[1]
        / "ut/op_kernel/maximum_scalar_data/gen_data.py",
    )
)


class MaximumScalarDataTest(unittest.TestCase):
    def check_dtype(self, name, dtype):
        fake_tf = types.ModuleType("tensorflow")
        fake_tf.bfloat16 = types.SimpleNamespace(
            as_numpy_dtype=ml_dtypes.bfloat16 if ml_dtypes else np.float32
        )
        spec = importlib.util.spec_from_file_location("maximum_scalar_data", GENERATOR)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"tensorflow": fake_tf}):
            spec.loader.exec_module(module)
        cwd = os.getcwd()
        state = np.random.get_state()
        try:
            with tempfile.TemporaryDirectory(
                prefix="maximum-scalar-data-"
            ) as directory:
                try:
                    os.chdir(directory)
                    np.random.seed(42)
                    module.gen_data_and_golden("{{128}}", name)
                    values = np.fromfile(
                        f"{name}_input_t_foreach_maximum0.bin", dtype=dtype
                    ).astype(np.float32)
                    golden = np.fromfile(
                        f"{name}_golden_t_foreach_maximum0.bin", dtype=dtype
                    ).astype(np.float32)
                    self.assertEqual(values.size, 128)
                    self.assertTrue(np.any(values < 64))
                    self.assertTrue(np.any(values > 64))
                    np.testing.assert_array_equal(golden, np.maximum(values, 64))
                finally:
                    os.chdir(cwd)
        finally:
            np.random.set_state(state)
            os.chdir(cwd)

    def test_int32_selects_both_inputs(self):
        self.check_dtype("int32", np.int32)

    def test_float32_selects_both_inputs(self):
        self.check_dtype("float32", np.float32)

    def test_float16_selects_both_inputs(self):
        self.check_dtype("float16", np.float16)

    @unittest.skipIf(ml_dtypes is None, "ml_dtypes is required to check bfloat16")
    def test_bfloat16_selects_both_inputs(self):
        self.check_dtype("bfloat16_t", ml_dtypes.bfloat16)


if __name__ == "__main__":
    unittest.main()
