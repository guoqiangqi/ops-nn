# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""A2 optimized-route regressions: aligned bounds, V/N tails, scale and fallback."""

import pytest
import torch
from test_chunk_loss_grad_schedule import make_args
from test_chunk_loss_grad_cv_direct import check
from precision_cases import golden
from precision_metrics import _judge, REQUIRED_MATCHED_RATIO, MAX_ABS_ERROR_LIMIT


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "shape",
    [
        (128, 128, 1024),
        (129, 144, 1025),
        (255, 256, 1153),
        (256, 512, 4096),
        (284, 2048, 4097),
        (511, 512, 4098),
        (512, 2048, 4096),
        (128, 8192, 1024),
        (384, 256, 4096),
        (512, 512, 16384),
        # Both sides of the route predicate and a non-aligned output stride.
        (127, 128, 1024),
        (513, 128, 1024),
        (129, 129, 1024),
    ],
)
def test_arch22_route_accuracy(dtype, shape):
    check(make_args(shape, dtype))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("alpha,upstream", [(13.0, -2.5), (129.0, 0.0), (0.5, 0.25)])
@pytest.mark.parametrize("shape", [(129, 256, 1025), (128, 256, 4096)])
def test_arch22_route_scaling(dtype, alpha, upstream, shape):
    args = list(make_args(shape, dtype))
    args[3] = torch.tensor([alpha], dtype=torch.float32)
    args[6] = torch.tensor([upstream], dtype=torch.float32)
    check(args)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(129, 144, 1025), (256, 256, 4096)])
def test_arch22_repeatability(dtype, shape):
    args = tuple(x.npu() for x in make_args(shape, dtype))
    outputs = [torch.ops.npu.chunk_loss_grad(*args).cpu() for _ in range(3)]
    assert all(torch.equal(outputs[0], value) for value in outputs[1:])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(129, 144, 1025), (256, 256, 4096)])
def test_arch22_storage_offset(dtype, shape):
    cpu = make_args(shape, dtype)
    args = [x.npu() for x in cpu]
    for index in (0, 1):
        args[index] = torch.cat((torch.zeros_like(args[index][:1]), args[index]), 0)[1:]
        assert args[index].is_contiguous() and args[index].storage_offset() == shape[1]
    actual = torch.ops.npu.chunk_loss_grad(*args).cpu()
    ratio, error = _judge(actual, golden(cpu), dtype)
    assert torch.isfinite(actual).all()
    assert ratio >= REQUIRED_MATCHED_RATIO
    assert error <= MAX_ABS_ERROR_LIMIT[dtype]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("pattern", ["first", "last", "boundaries", "group_stride"])
def test_arch22_cached_targets(dtype, pattern):
    args = list(make_args((512, 128, 8192), dtype))
    if pattern == "first":
        args[2] = torch.zeros(512, dtype=torch.int64)
    elif pattern == "last":
        args[2] = torch.full((512,), 8191, dtype=torch.int64)
    elif pattern == "boundaries":
        args[2] = torch.tensor([0, 127, 128, 255, 256, 2559, 2560, 8191]).repeat(64)
    else:
        row = torch.arange(512, dtype=torch.int64)
        args[2] = (row * 128) % 8192 + row % 128
    check(args)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_arch22_refresh_cached_state(dtype):
    cpu = list(make_args((256, 128, 4096), dtype))
    args = [value.npu() for value in cpu]
    torch.ops.npu.chunk_loss_grad(*args).cpu()
    cpu[0] = (-cpu[0].float() * 0.5).to(dtype)
    cpu[2] = (cpu[2] + 2048) % 4096
    cpu[3] = torch.tensor([13.0])
    logits = cpu[0].float() @ cpu[1].float().T
    cpu[4] = logits.amax(1)
    cpu[5] = (logits - cpu[4][:, None]).exp().sum(1)
    cpu[6] = torch.tensor([-2.5])
    pointers = [value.data_ptr() for value in args]
    for actual, updated in zip(args, cpu):
        actual.copy_(updated)
    assert pointers == [value.data_ptr() for value in args]
    actual = torch.ops.npu.chunk_loss_grad(*args).cpu()
    ratio, error = _judge(actual, golden(cpu), dtype)
    assert torch.isfinite(actual).all()
    assert ratio >= REQUIRED_MATCHED_RATIO
    assert error <= MAX_ABS_ERROR_LIMIT[dtype]
