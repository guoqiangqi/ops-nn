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
    / "activation/relu6/tests/ut/op_kernel/relu6_data/compare_data.py"
)
SCRIPT = Path(os.environ.get("RELU6_COMPARE_SCRIPT", DEFAULT_SCRIPT))
STRUCT_FORMAT = {"float16": "<e", "float32": "<f", "int32": "<i"}


class Relu6CompareTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="relu6-compare-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        shutil.copyfile(SCRIPT, self.root / "compare_data.py")

    def write(self, name, dtype, values):
        path = self.root / name
        with path.open("wb") as stream:
            for value in values:
                if dtype == "bfloat16":
                    bits = struct.unpack("<I", struct.pack("<f", value))[0]
                    stream.write(struct.pack("<H", bits >> 16))
                else:
                    stream.write(struct.pack(STRUCT_FORMAT[dtype], value))
        return path

    def make_files(self, dtype, golden=(0.0, 1.0, 2.0), output=(0.0, 1.0, 2.0)):
        self.write("golden.bin", dtype, golden)
        self.write("output.bin", dtype, output)

    def run_compare(self, dtype):
        return subprocess.run(
            [sys.executable, str(self.root / "compare_data.py"), dtype],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )

    def test_matching_float32_data_passes(self):
        self.make_files("float32")
        self.assertEqual(self.run_compare("float32").returncode, 0)

    def test_float32_mismatch_fails(self):
        self.make_files("float32", output=(0.0, 1.0, 0.0))
        self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_float16_mismatch_fails(self):
        self.make_files("float16", output=(0.0, 1.0, 0.0))
        self.assertNotEqual(self.run_compare("float16").returncode, 0)

    def test_bfloat16_last_element_is_checked(self):
        self.make_files("bfloat16", output=(0.0, 1.0, 0.0))
        self.assertNotEqual(self.run_compare("bfloat16").returncode, 0)

    def test_bfloat16_tolerance_is_preserved(self):
        self.make_files("bfloat16", output=(0.0, 1.005, 2.0))
        self.assertEqual(self.run_compare("bfloat16").returncode, 0)

    def test_int32_comparison_is_exact(self):
        self.make_files("int32", golden=(1, 2), output=(1, 3))
        self.assertNotEqual(self.run_compare("int32").returncode, 0)

    def test_missing_output_fails(self):
        self.write("golden.bin", "float32", (0.0, 1.0))
        self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_empty_pair_fails(self):
        self.make_files("float32", golden=(), output=())
        self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_different_lengths_fail(self):
        self.make_files("float32", golden=(1.0, 2.0), output=(1.0,))
        self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_partial_element_fails(self):
        self.make_files("float32")
        with (self.root / "output.bin").open("ab") as stream:
            stream.write(b"\x00")
        self.assertNotEqual(self.run_compare("float32").returncode, 0)

    def test_unknown_dtype_fails(self):
        self.assertNotEqual(self.run_compare("not-a-dtype").returncode, 0)


if __name__ == "__main__":
    unittest.main()
