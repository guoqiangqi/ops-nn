# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


DEFAULT_SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "norm/add_layer_norm/tests/ut/op_kernel/add_layer_norm_data/compare_data.py"
)
SCRIPT = Path(os.environ.get("ADD_LAYER_NORM_COMPARE_SCRIPT", DEFAULT_SCRIPT))
STRUCT_FORMAT = {"float16": "<e", "float32": "<f"}


class AddLayerNormCompareTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="add-layer-norm-compare-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        shutil.copyfile(SCRIPT, self.root / "compare_data.py")

    def write(self, input_dtype, kind, name, values):
        path = self.root / f"{input_dtype}_{kind}_{name}.bin"
        dtype = "float32" if name in ("mean", "rstd") else input_dtype
        with path.open("wb") as stream:
            for value in values:
                if dtype == "bfloat16_t":
                    bits = struct.unpack("<I", struct.pack("<f", value))[0]
                    stream.write(struct.pack("<H", bits >> 16))
                else:
                    stream.write(struct.pack(STRUCT_FORMAT[dtype], value))
        return path

    def make_files(self, input_dtype="float32", output_y=(0.5, 1.0, 1.5)):
        self.write(input_dtype, "golden", "y", (0.5, 1.0, 1.5))
        self.write(input_dtype, "output", "y", output_y)
        self.write(input_dtype, "golden", "mean", (1.0, 2.0))
        self.write(input_dtype, "output", "mean", (1.0, 2.0))
        self.write(input_dtype, "golden", "rstd", (2.0, 3.0))
        self.write(input_dtype, "output", "rstd", (2.0, 3.0))
        self.write(input_dtype, "golden", "x", (1.0, 2.0, 3.0))
        self.write(input_dtype, "output", "x", (1.0, 2.0, 3.0))

    def run_compare(self, dtype):
        return subprocess.run(
            [sys.executable, str(self.root / "compare_data.py"), dtype],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )

    def test_matching_files_pass(self):
        self.make_files()
        self.assertEqual(self.run_compare("float32").returncode, 0)

    def test_output_is_compared_with_golden(self):
        self.make_files(output_y=(0.5, 0.0, 1.5))
        self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_half_output_and_float32_statistics(self):
        self.make_files("float16", output_y=(0.5, 0.0, 1.5))
        self.assertNotEqual(self.run_compare("float16").returncode, 0)

    def test_bfloat16_last_element_is_checked(self):
        self.make_files("bfloat16_t", output_y=(0.5, 1.0, 0.0))
        self.assertNotEqual(self.run_compare("bfloat16_t").returncode, 0)

    def test_missing_output_fails(self):
        self.make_files()
        (self.root / "float32_output_y.bin").unlink()
        self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_no_files_fails(self):
        self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_empty_pair_fails(self):
        self.write("float32", "golden", "y", ())
        self.write("float32", "output", "y", ())
        self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_different_lengths_fail(self):
        self.make_files(output_y=(0.5,))
        self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_partial_element_fails(self):
        self.make_files()
        with (self.root / "float32_output_y.bin").open("ab") as stream:
            stream.write(b"\x00")
        self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_unknown_dtype_fails(self):
        self.make_files()
        self.assertNotEqual(self.run_compare("not-a-dtype").returncode, 0)


if __name__ == "__main__":
    unittest.main()
