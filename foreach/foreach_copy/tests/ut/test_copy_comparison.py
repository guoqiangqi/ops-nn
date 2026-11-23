#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class CopyComparisonTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        source = Path(__file__).parent / "op_kernel/copy_data/compare_data.py"
        shutil.copyfile(source, self.root / "compare_data.py")

    def write_pair(self, index, golden, output, dtype="int8_t"):
        for kind, data in (("golden", golden), ("output", output)):
            if data is not None:
                (self.root / f"{dtype}_{kind}_t_foreach_copy_{index}.bin").write_bytes(data)

    def run_compare(self, dtype="int8_t", count=1):
        return subprocess.run([sys.executable, str(self.root / "compare_data.py"),
                               dtype, str(count)], capture_output=True).returncode

    def test_exact_bytes_for_all_storage_types(self):
        for dtype in ("int8_t", "uint8_t", "int16_t", "uint16_t", "int32_t",
                      "uint32_t", "int64_t", "uint64_t", "float16", "bfloat16_t",
                      "float32", "float64", "bool"):
            with self.subTest(dtype=dtype):
                self.write_pair(0, bytes(range(16)), bytes(range(16)), dtype)
                self.assertEqual(self.run_compare(dtype), 0)
                self.write_pair(0, bytes(range(16)), bytes([255]) + bytes(range(1, 16)), dtype)
                self.assertNotEqual(self.run_compare(dtype), 0)

    def test_changed_nan_payload_fails(self):
        self.write_pair(0, bytes.fromhex("0100c07f"), bytes.fromhex("0200c07f"), "float32")
        self.assertNotEqual(self.run_compare("float32"), 0)

    def test_changed_zero_sign_fails(self):
        self.write_pair(0, bytes.fromhex("00000000"), bytes.fromhex("00000080"), "float32")
        self.assertNotEqual(self.run_compare("float32"), 0)

    def test_empty_directory_fails(self):
        self.assertNotEqual(self.run_compare(), 0)

    def test_missing_output_fails(self):
        self.write_pair(0, b"abcd", None)
        self.assertNotEqual(self.run_compare(), 0)

    def test_missing_pair_fails(self):
        self.write_pair(0, b"abcd", b"abcd")
        self.assertNotEqual(self.run_compare(count=2), 0)

    def test_wrong_tensor_index_fails(self):
        self.write_pair(0, b"abcd", None)
        self.write_pair(1, None, b"abcd")
        self.assertNotEqual(self.run_compare(), 0)

    def test_truncated_output_fails(self):
        self.write_pair(0, b"abcd", b"abc")
        self.assertNotEqual(self.run_compare(), 0)

    def test_empty_files_fail(self):
        self.write_pair(0, b"", b"")
        self.assertNotEqual(self.run_compare(), 0)


if __name__ == "__main__":
    unittest.main()
