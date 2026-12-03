# Copyright (c) 2026 CANN Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
import importlib
import os
import pytest
import torch

pytest.importorskip("torch_npu")
if not torch.npu.is_available():
    pytest.skip("NPU unavailable", allow_module_level=True)
package = os.environ.get("CE_TORCH_PACKAGE", "cann_ops_nn")
b = importlib.import_module(f"{package}.ops.loss.cross_entropy_loss_grad_v2")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_explicit_grad_uniform(dtype):
    torch.npu.set_device(int(os.environ.get("CE_TEST_DEVICE", "0")))
    x = torch.zeros(3, 7, device="npu", dtype=dtype)
    target = torch.tensor([0, 1, 6], device="npu")
    upstream = torch.tensor([1.0, 0.5, -2.0], device="npu")
    lse = torch.full((3,), 7.0, device="npu").log()
    actual = b.cross_entropy_loss_grad_v2(x, target, upstream, lse)
    expected = torch.full((3, 7), 1 / 7, device="npu")
    expected[torch.arange(3, device="npu"), target] -= 1
    expected *= upstream[:, None]
    torch.testing.assert_close(actual, expected.to(dtype), atol=1e-6, rtol=1e-5)
