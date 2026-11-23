#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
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

import numpy as np
import torch

source = Path(__file__).parent / "op_kernel/gen_data/gen_data.py"
spec = importlib.util.spec_from_file_location("repeat_grad_data", source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class RepeatGradDataTest(unittest.TestCase):
    def test_serialized_inputs_match_gradient(self):
        for dtype in ("float16", "float32", "bfloat16"):
            for repeat_dtype in ("int32", "int64"):
                with self.subTest(dtype=dtype, repeat_dtype=repeat_dtype):
                    with tempfile.TemporaryDirectory() as directory:
                        previous = os.getcwd()
                        try:
                            os.chdir(directory)
                            np.random.seed(11)
                            torch.manual_seed(11)
                            module.gen_data_and_golden(2, 16, 16, 1, dtype, repeat_dtype)
                            repeats = np.fromfile("repeats.bin", dtype=repeat_dtype)
                            np.testing.assert_array_equal(repeats, np.full(16, 2))
                            self.assertEqual(int(repeats.sum()), 32)
                            if dtype == "bfloat16":
                                grad = (np.fromfile("y_grad.bin", np.uint16).astype(np.uint32) << 16).view(np.float32)
                                actual = np.fromfile("x_grad.bin", np.int16)
                            else:
                                grad = np.fromfile("y_grad.bin", dtype=dtype).astype(np.float32)
                                actual = np.fromfile("x_grad.bin", dtype=dtype)
                            expected = grad.reshape(2, 16, 2, 16).sum(axis=2).reshape(-1)
                            if dtype == "bfloat16":
                                expected = torch.from_numpy(expected).to(torch.bfloat16).view(torch.int16).numpy()
                            else:
                                expected = expected.astype(dtype)
                            np.testing.assert_array_equal(actual, expected)
                        finally:
                            os.chdir(previous)


if __name__ == "__main__":
    unittest.main()
