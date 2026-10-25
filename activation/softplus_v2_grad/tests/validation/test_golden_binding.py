#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Regression for named ACLNN ``self`` binding in the SP third-party adapter."""

import importlib.util
from pathlib import Path
import unittest

import torch


class GoldenBindingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "assets" / "golden.py"
        spec = importlib.util.spec_from_file_location("sp_golden_binding_test", path)
        cls.golden = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.golden)

    def test_named_input_aliases(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            grad = torch.tensor([0.5, -0.5, 1.0, 2.0], dtype=dtype)
            source = torch.tensor([-1.0, 0.0, 1.0, 2.0], dtype=dtype)
            expected = torch.ops.aten.softplus_backward(grad, source, 1.0, 20.0)
            for grad_name, source_name in (
                ("gradOutput", "self"),
                ("grad_output", "self_t"),
                ("input_gradients", "input_features"),
                ("gradOutput", "features"),
            ):
                with self.subTest(dtype=dtype, source_name=source_name):
                    adapter = self.golden._TorchSoftplusV2Grad()
                    actual = adapter(
                        **{
                            grad_name: grad,
                            source_name: source,
                            "beta": 1.0,
                            "threshold": 20.0,
                        }
                    )[0]
                    self.assertTrue(torch.equal(actual, expected))
            adapter = self.golden._TorchSoftplusV2Grad()
            self.assertTrue(torch.equal(adapter(grad, source)[0], expected))


if __name__ == "__main__":
    unittest.main()
