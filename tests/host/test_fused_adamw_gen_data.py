# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Safety checks for the FusedAdamW test data generator."""

import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


def load_generator():
    root = Path(__file__).resolve().parents[2]
    path = root / "optim/fused_adamw/tests/ut/op_kernel/adamw_data/gen_data.py"
    spec = importlib.util.spec_from_file_location("fused_adamw_gen_data", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FusedAdamWGeneratorTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.old_cwd = os.getcwd()
        os.chdir(self.temp_dir.name)
        self.addCleanup(os.chdir, self.old_cwd)
        self.tmp_path = Path(self.temp_dir.name)
        self.generator = load_generator()

    def test_invalid_arguments_preserve_existing_binary(self):
        keep_file = self.tmp_path / "keep.bin"
        keep_file.write_bytes(b"keep")
        stale_file = self.tmp_path / "float16_input_t_params_0.bin"
        stale_file.write_bytes(b"stale")
        invalid_args = (
            ("{2,3}",),
            ("{2,3}", "int8"),
            ("{0,3}", "float16"),
            ("{2,3", "float16"),
            ("{2,3} trailing", "float16"),
        )

        for args in invalid_args:
            with self.subTest(args=args):
                self.assertEqual(self.generator.main(args), 1)
                self.assertEqual(keep_file.read_bytes(), b"keep")
                self.assertEqual(stale_file.read_bytes(), b"stale")

    def test_cleanup_removes_only_generated_tensor_files(self):
        generated_names = (
            "float16_input_t_params_0.bin",
            "float16_input_t_grads_1.bin",
            "float16_input_t_exp_avgs_2.bin",
            "float16_input_t_exp_avg_sqs_3.bin",
            "float16_input_t_max_exp_avg_sqs_4.bin",
            "float16_input_t_state_steps_5.bin",
            "float16_input_t_params_ref_6.bin",
            "float32_golden_t_params_ref_7.bin",
            "bfloat16_golden_t_max_exp_avg_sqs_ref_8.bin",
        )
        generated = [self.tmp_path / name for name in generated_names]
        for path in generated:
            path.write_bytes(b"generated")

        keep_files = (
            self.tmp_path / "keep.bin",
            self.tmp_path / "float16_output_t_notes.bin",
            self.tmp_path / "float16_input_t_custom_0.bin",
            self.tmp_path / "float16_input_t_params_notes_0.bin",
            self.tmp_path / "other_output_t_sample_0.bin",
        )
        for path in keep_files:
            path.write_bytes(b"keep")

        self.generator.cleanup_generated_files()

        self.assertTrue(all(not path.exists() for path in generated))
        self.assertTrue(all(path.read_bytes() == b"keep" for path in keep_files))

    def test_valid_arguments_clean_then_generate(self):
        stale_file = self.tmp_path / "float16_input_t_params_0.bin"
        stale_file.write_bytes(b"stale")
        keep_file = self.tmp_path / "keep.bin"
        keep_file.write_bytes(b"keep")

        with patch.object(self.generator, "gen_data_and_golden") as generate:
            self.assertEqual(self.generator.main(("{2,3}{1,4}", "float16")), 0)

        self.assertFalse(stale_file.exists())
        self.assertEqual(keep_file.read_bytes(), b"keep")
        generate.assert_called_once_with("{2,3}{1,4}", "float16")


if __name__ == "__main__":
    unittest.main()
