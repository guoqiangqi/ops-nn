# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Ignored token rows against independent FP64 math and analytic gradients."""

import pytest
import torch
from precision_cases import to_npu

from test_chunk_loss_grad_schedule import make_args
from precision_cases import golden
from precision_metrics import _judge, REQUIRED_MATCHED_RATIO, MAX_ABS_ERROR_LIMIT


def check(args, ignore_index):
    result = torch.ops.npu.chunk_loss_grad(*to_npu(args), ignore_index).cpu()
    reference = golden(args, ignore_index)
    ratio, error = _judge(result, reference, args[0].dtype)
    assert torch.isfinite(result).all()
    assert (
        ratio >= REQUIRED_MATCHED_RATIO and error <= MAX_ABS_ERROR_LIMIT[args[0].dtype]
    ), (ratio, error)
    return result


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "shape",
    [
        (3, 16, 24),
        (128, 128, 1024),
        (384, 256, 2048),
        (512, 128, 8192),
        (129, 129, 1025),
        (257, 257, 4098),
        (513, 129, 1025),
    ],
)
def test_mixed_rows(dtype, shape):
    args = list(make_args(shape, dtype))
    args[2][::3] = -100
    args[2][-1] = -100
    for row in [15, 16, 31, 32, shape[0] // 2 - 1, shape[0] // 2]:
        if 0 <= row < shape[0]:
            args[2][row] = -100
    check(args, -100)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "ignore_index", [0, 127, 2**32 + 5, -(2**40), -(2**63), 2**63 - 1]
)
@pytest.mark.parametrize("shape", [(128, 128, 1024), (129, 129, 1025)])
def test_custom_int64_value(dtype, ignore_index, shape):
    args = list(make_args(shape, dtype))
    args[2][::2] = ignore_index
    args[2][1] = (
        5  # A valid label sharing the low word of the large positive ignore value.
    )
    check(args, ignore_index)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "shape",
    [(1, 1, 2), (128, 128, 1024), (512, 128, 8192), (257, 257, 4098), (513, 129, 1025)],
)
def test_all_ignored_exact_zero(dtype, shape):
    args = list(make_args(shape, dtype))
    args[2].fill_(-100)
    args[3].fill_(1)
    actual = check(args, -100)
    assert torch.count_nonzero(actual) == 0


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_ignored_class_still_receives_other_tokens(dtype):
    args = list(make_args((128, 128, 1024), dtype))
    args[0].fill_(1 / 32)
    args[1].zero_()
    args[2] = torch.arange(128, dtype=torch.int64) % 2
    args[3].fill_(1)
    args[4].zero_()
    args[5].fill_(1024)
    args[6].fill_(1)
    result = check(args, 0)
    expected = torch.full_like(result, 2 / 1024)
    expected[1].fill_(2 * (1 / 1024 - 1))
    torch.testing.assert_close(result, expected, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_global_alpha_across_chunks(dtype):
    args = list(make_args((257, 128, 1024), dtype))
    args[2][::3] = -100
    args[3].fill_(int((args[2] != -100).sum()))
    actual = torch.zeros_like(args[1])
    expected = torch.zeros_like(args[1])
    for start, end in [(0, 128), (128, 257)]:
        chunk = [x[start:end] if i in [0, 2, 4, 5] else x for i, x in enumerate(args)]
        actual.add_(check(chunk, -100))
        expected.add_(golden(chunk, -100).to(dtype))
    ratio, error = _judge(actual, expected, dtype)
    assert ratio >= REQUIRED_MATCHED_RATIO and error <= MAX_ABS_ERROR_LIMIT[dtype]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_a5_large_stride_fallback(dtype):
    if not torch.npu.get_device_name().startswith("Ascend950"):
        pytest.skip("A5 coarse-layout fallback")
    args = list(make_args((3, 65536, 17), dtype))
    args[2][1] = -(2**63)
    check(args, -(2**63))
