# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Device guard and invalid-parameter recovery for the ACLNN adapter."""

from pathlib import Path

import pytest
import torch


@pytest.fixture(scope="module", autouse=True)
def load_extension():
    torch.ops.load_library(
        str(
            Path(__file__).resolve().parents[2]
            / "pytorch/build/libchunk_loss_grad_torch.so"
        )
    )


def make_inputs(device, dtype):
    return [
        torch.ones(1, 1, device=device, dtype=dtype),
        torch.zeros(2, 1, device=device, dtype=dtype),
        torch.zeros(1, device=device, dtype=torch.int64),
        1.0,
        torch.zeros(1, device=device),
        torch.full((1,), 2.0, device=device),
        torch.ones(1, device=device),
    ]


def check_result(result, dtype):
    expected = torch.tensor([[-0.5], [0.5]], dtype=dtype)
    torch.testing.assert_close(result.cpu(), expected, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_input_device_guard(dtype):
    if torch.npu.device_count() < 2:
        pytest.skip("Requires two visible NPU devices")
    with torch.npu.device(1):
        inputs = make_inputs("npu:1", dtype)
        torch.npu.synchronize()
    with torch.npu.device(0):
        result = torch.ops.npu.chunk_loss_grad(*inputs)
        assert torch.npu.current_device() == 0
        assert result.device == inputs[0].device
        check_result(result, dtype)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("invalid", ["alpha_zero", "label_shape"])
def test_invalid_parameters_then_valid_call(dtype, invalid):
    device = torch.device("npu", torch.npu.current_device())
    inputs = make_inputs(device, dtype)
    bad = list(inputs)
    if invalid == "alpha_zero":
        bad[3] = 0.0
    else:
        bad[2] = torch.zeros(2, device=device, dtype=torch.int64)
    for _ in range(3):
        with pytest.raises(RuntimeError, match="call aclnnChunkLossBackward failed"):
            torch.ops.npu.chunk_loss_grad(*bad)
    check_result(torch.ops.npu.chunk_loss_grad(*inputs), dtype)
