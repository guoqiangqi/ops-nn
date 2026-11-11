# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host alpha validation and double-to-FLOAT32 conversion contract."""

import pytest
import torch
from precision_cases import to_npu
from test_chunk_loss_grad_schedule import make_args


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "alpha", [0.0, -1.0, float("nan"), float("inf"), -float("inf"), 1e300, 1e-300]
)
def test_reject_invalid_alpha_then_recover(dtype, alpha):
    args = list(to_npu(make_args((3, 17, 19), dtype)))
    args[3] = alpha
    with pytest.raises(RuntimeError, match="call aclnnChunkLossBackward failed"):
        torch.ops.npu.chunk_loss_grad(*args)
    args[3] = 1.0
    assert torch.isfinite(torch.ops.npu.chunk_loss_grad(*args).cpu()).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(3, 17, 19), (129, 128, 1024)])
@pytest.mark.parametrize("alpha", [0.5, 1.234567890123, 32028.123456, 65504.0])
def test_alpha_is_rounded_to_float32(dtype, shape, alpha):
    args = list(to_npu(make_args(shape, dtype)))
    args[3] = alpha
    from_double = torch.ops.npu.chunk_loss_grad(*args).cpu()
    args[3] = float(torch.tensor(alpha, dtype=torch.float32))
    from_float32 = torch.ops.npu.chunk_loss_grad(*args).cpu()
    assert torch.isfinite(from_double).all()
    assert torch.equal(from_double, from_float32)
