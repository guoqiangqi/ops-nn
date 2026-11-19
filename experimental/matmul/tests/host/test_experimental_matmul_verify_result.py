# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import contextlib
import importlib.util
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
CASES = (
    (
        "experimental/matmul/matmul_fp32/examples/scripts/verify_result.py",
        np.float32,
        4096 * 128,
    ),
    (
        "experimental/matmul/weight_quant_batch_matmul_experiment/examples/scripts/verify_result.py",
        np.float16,
        12288,
    ),
)


def load(path):
    spec = importlib.util.spec_from_file_location("verify_sample", ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class VerifyMatmulExamplesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.outfile = Path(self.tmp.name) / "output.bin"
        self.goldfile = Path(self.tmp.name) / "golden.bin"

    def verify(self, module, output, golden):
        output.tofile(self.outfile)
        golden.tofile(self.goldfile)
        with contextlib.redirect_stdout(io.StringIO()):
            return module.verify_result(str(self.outfile), str(self.goldfile))

    def test_full_size_negative_reference_errors_fail(self):
        for path, dtype, size in CASES:
            with self.subTest(path=path):
                module = load(path)
                golden = np.full(size, -1, dtype=dtype)
                output = np.full(size, 1, dtype=dtype)
                self.assertFalse(self.verify(module, output, golden))
                self.assertTrue(self.verify(module, golden, golden))

    def test_errors_after_first_hundred_are_counted(self):
        for path, dtype, size in CASES:
            with self.subTest(path=path):
                module = load(path)
                golden = np.ones(size, dtype=dtype)
                output = np.full(size, 2, dtype=dtype)
                output[:101] = (
                    np.nextafter(dtype(1), dtype(2)) if dtype == np.float16 else 1.00005
                )
                self.assertFalse(self.verify(module, output, golden))

    def test_error_ratio_boundary_is_preserved(self):
        for path, dtype, _ in CASES:
            with self.subTest(path=path):
                module = load(path)
                golden = np.ones(10000, dtype=dtype)
                output = golden.copy()
                allowed = int(module.error_tol * golden.size)
                output[:allowed] = 2
                self.assertTrue(self.verify(module, output, golden))
                output[allowed] = 2
                self.assertFalse(self.verify(module, output, golden))

    def test_nonfinite_zero_and_size_mismatches(self):
        for path, dtype, _ in CASES:
            with self.subTest(path=path):
                module = load(path)
                golden = np.full(10, np.nan, dtype=dtype)
                self.assertTrue(self.verify(module, golden, golden))
                self.assertFalse(self.verify(module, np.ones(10, dtype=dtype), golden))
                golden = np.full(10, np.inf, dtype=dtype)
                self.assertTrue(self.verify(module, golden, golden))
                self.assertFalse(
                    self.verify(module, np.full(10, -np.inf, dtype=dtype), golden)
                )
                golden = np.zeros(10, dtype=dtype)
                self.assertFalse(self.verify(module, np.ones(10, dtype=dtype), golden))
                with self.assertRaises(ValueError):
                    self.verify(
                        module, np.ones(1, dtype=dtype), np.ones(10, dtype=dtype)
                    )
                with self.assertRaises(ValueError):
                    self.verify(
                        module, np.array([], dtype=dtype), np.array([], dtype=dtype)
                    )

    def test_command_line_returns_failure_for_wrong_output(self):
        for path, dtype, _ in CASES:
            with self.subTest(path=path):
                np.ones(10, dtype=dtype).tofile(self.outfile)
                np.full(10, -1, dtype=dtype).tofile(self.goldfile)
                result = subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / path),
                        str(self.outfile),
                        str(self.goldfile),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(result.returncode, 0)
                self.goldfile.write_bytes(self.outfile.read_bytes())
                result = subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / path),
                        str(self.outfile),
                        str(self.goldfile),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
