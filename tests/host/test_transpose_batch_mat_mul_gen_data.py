# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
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
    / "matmul/transpose_batch_mat_mul/tests/ut/op_kernel/transpose_batch_mat_mul_data/gen_data.py"
)


def load_generator():
    spec = importlib.util.spec_from_file_location(
        "transpose_batch_mat_mul_gen_data", SCRIPT
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TransposeBatchMatMulGenDataTest(unittest.TestCase):
    def setUp(self):
        self.original_dir = Path.cwd()
        self.temp = tempfile.TemporaryDirectory(
            prefix="transpose-batch-mat-mul-gen-data-"
        )
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(os.chdir, self.original_dir)
        self.root = Path(self.temp.name)
        os.chdir(self.root)
        self.module = load_generator()
        self.unrelated_file = self.root / "keep.bin"
        self.unrelated_file.write_bytes(b"keep")

    def valid_args(self, mode="0"):
        return ["1", "32", "128", "128", mode]

    def test_unknown_mode_returns_error_without_deleting_files(self):
        self.assertEqual(self.module.main(self.valid_args("7")), 1)
        self.assertTrue(self.unrelated_file.exists())

    def test_invalid_dimension_returns_error_without_deleting_files(self):
        args = self.valid_args()
        args[0] = "0"

        self.assertEqual(self.module.main(args), 1)
        self.assertTrue(self.unrelated_file.exists())

    def test_invalid_number_returns_error_without_deleting_files(self):
        args = self.valid_args()
        args[1] = "not-an-integer"

        self.assertEqual(self.module.main(args), 1)
        self.assertTrue(self.unrelated_file.exists())

    def test_wrong_argument_count_returns_error_without_deleting_files(self):
        self.assertEqual(self.module.main(["1", "32"]), 1)
        self.assertTrue(self.unrelated_file.exists())

    def test_cleanup_removes_only_generated_files_after_validation(self):
        generated_files = [
            self.root / filename for filename in self.module.GENERATED_DATA_FILES
        ]
        for path in generated_files:
            path.write_bytes(b"old")

        def check_cleaned_before_generation(*_args):
            self.assertTrue(self.unrelated_file.exists())
            self.assertTrue(all(not path.exists() for path in generated_files))

        with mock.patch.object(
            self.module,
            "gen_matmul_v3_data",
            side_effect=check_cleaned_before_generation,
        ) as generate:
            self.assertEqual(self.module.main(self.valid_args()), 0)

        generate.assert_called_once_with(1, 32, 128, 128)


if __name__ == "__main__":
    unittest.main()
