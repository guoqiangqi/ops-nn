# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Numerical boundaries and sum-reciprocal fallback for the direct BF16 route."""

from pathlib import Path

import pytest
import torch

from test_chunk_loss_grad_cv_direct import check
from test_chunk_loss_grad_schedule import make_args


@pytest.fixture(scope="module", autouse=True)
def load_extension():
    torch.set_num_threads(1)
    torch.ops.load_library(
        str(
            Path(__file__).resolve().parents[2]
            / "pytorch/build/libchunk_loss_grad_torch.so"
        )
    )


@pytest.mark.parametrize(
    "sum_value,max_shift", [(0.5, 0.0), (8192.0, 0.0), (1.0e-39, 90.0), (1.0e37, 0.0)]
)
def test_sum_reciprocal_fallback(sum_value, max_shift):
    args = list(make_args((129, 129, 4098), torch.bfloat16))
    args[4] = args[4] + max_shift
    args[5] = torch.full_like(args[5], sum_value)
    check(args)


@pytest.mark.parametrize("alpha", [1.0, 129.0, 65504.0])
def test_alpha_reciprocal_boundary(alpha):
    args = list(make_args((129, 129, 4098), torch.bfloat16))
    args[3] = torch.tensor([alpha], dtype=torch.float32)
    check(args)
