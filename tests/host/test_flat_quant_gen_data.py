# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock


SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "matmul/flat_quant/tests/ut/op_kernel/flat_quant_data/gen_data.py"
)


def load_generator():
    spec = importlib.util.spec_from_file_location("flat_quant_gen_data", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FlatQuantGenDataTest(unittest.TestCase):
    def setUp(self):
        self.original_dir = Path.cwd()
        self.temp = tempfile.TemporaryDirectory(prefix="flat-quant-gen-data-")
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(os.chdir, self.original_dir)
        self.root = Path(self.temp.name)
        os.chdir(self.root)
        self.module = load_generator()
        self.unrelated_file = self.root / "keep.bin"
        self.unrelated_file.write_bytes(b"keep")

    def valid_args(self):
        return ["(2, 4)", "(4, 4)", "(4, 4)", "(0)", "float16"]

    def test_invalid_dtype_does_not_remove_existing_files(self):
        args = self.valid_args()
        args[-1] = "invalid"

        self.assertEqual(self.module.main(args), 1)
        self.assertTrue(self.unrelated_file.exists())

    def test_invalid_shape_does_not_remove_existing_files(self):
        args = self.valid_args()
        args[0] = "(0, 4)"

        self.assertEqual(self.module.main(args), 1)
        self.assertTrue(self.unrelated_file.exists())

    def test_wrong_argument_count_does_not_remove_existing_files(self):
        self.assertEqual(self.module.main(["(2, 4)"]), 1)
        self.assertTrue(self.unrelated_file.exists())

    def test_cleanup_removes_only_flat_quant_outputs_after_validation(self):
        generated_files = [
            self.root / f"float16{suffix}"
            for suffix in self.module.GENERATED_FILE_SUFFIXES
        ]
        for path in generated_files:
            path.write_bytes(b"old")

        def check_cleaned_before_generation(*_args):
            self.assertTrue(self.unrelated_file.exists())
            self.assertTrue(all(not path.exists() for path in generated_files))

        with mock.patch.object(
            self.module,
            "gen_data_and_golden",
            side_effect=check_cleaned_before_generation,
        ):
            self.assertEqual(self.module.main(self.valid_args()), 0)


if __name__ == "__main__":
    unittest.main()
