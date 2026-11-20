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

import ml_dtypes
import numpy as np


DATA = Path(__file__).resolve().parents[1] / "ut/op_kernel/addcdiv_scalar_list_data"


class ForeachAddcdivScalarListTest(unittest.TestCase):
    def test_zero_scalar_list_detects_missing_write_with_zero_output(self):
        spec = importlib.util.spec_from_file_location(
            "addcdiv_list_generator", DATA / "gen_data.py"
        )
        module = importlib.util.module_from_spec(spec)
        fake_tf = types.SimpleNamespace(
            bfloat16=types.SimpleNamespace(as_numpy_dtype=ml_dtypes.bfloat16)
        )
        with patch.dict(sys.modules, {"tensorflow": fake_tf}):
            spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory(prefix="addcdiv-list-test-") as folder:
            path = Path(folder)
            shutil.copyfile(DATA / "compare_data.py", path / "compare_data.py")
            previous = Path.cwd()
            try:
                os.chdir(path)
                module.gen_data_and_golden("{{8}, {8}, {8}}", "float32")
                for index in range(3):
                    golden = path / f"float32_golden_t_foreach_addcdiv{index}.bin"
                    values = np.fromfile(golden, dtype=np.float32)
                    np.testing.assert_array_equal(
                        values, np.full(8, 10 + index, dtype=np.float32)
                    )
                    shutil.copyfile(
                        golden, path / f"float32_output_t_foreach_addcdiv{index}.bin"
                    )
                out = path / "float32_output_t_foreach_addcdiv0.bin"
                shutil.copyfile(path / "float32_input_t_foreach_addcdiv0.bin", out)
                command = [sys.executable, str(path / "compare_data.py"), "float32"]
                before = subprocess.run(
                    command, capture_output=True, check=False, timeout=30
                )
                self.assertEqual(before.returncode, 0)
                np.zeros(8, dtype=np.float32).tofile(out)
                after = subprocess.run(
                    command, capture_output=True, check=False, timeout=30
                )
                self.assertNotEqual(after.returncode, 0)
            finally:
                os.chdir(previous)


if __name__ == "__main__":
    unittest.main()
