# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Direct-CV partition regressions against the frozen independent math.

Even V is intentional: odd V retains the old GM route. Cases span the direct
key's physical tails, two L1 G slots, NZ padding and L0C reuse.
"""

import json
import os

import pytest
import torch
from precision_cases import to_npu

from precision_cases import golden
from precision_metrics import _judge, REQUIRED_MATCHED_RATIO, MAX_ABS_ERROR_LIMIT
from test_chunk_loss_grad_schedule import make_args


SHAPES = [
    (128, 128, 1024),
    (129, 129, 4096),
    (129, 129, 4098),
    (257, 257, 8194),
    (284, 2049, 16386),
    (511, 513, 16386),
    (512, 513, 16384),
    (512, 513, 16386),
]


def check(cpu):
    actual = torch.ops.npu.chunk_loss_grad(*to_npu(cpu)).cpu()
    reference = golden(cpu)
    ratio, error = _judge(actual, reference, cpu[0].dtype)
    record = dict(
        shape=[cpu[0].shape[0], cpu[0].shape[1], cpu[1].shape[0]],
        dtype=str(cpu[0].dtype),
        matched_ratio=ratio,
        max_abs=error,
    )
    if os.environ.get("CHUNKLOSS_CV_RESULTS"):
        with open(os.environ["CHUNKLOSS_CV_RESULTS"], "a") as f:
            f.write(json.dumps(record) + "\n")
    assert torch.isfinite(actual).all(), record
    assert (
        ratio >= REQUIRED_MATCHED_RATIO and error <= MAX_ABS_ERROR_LIMIT[cpu[0].dtype]
    ), record


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_cv_accuracy(shape, dtype):
    check(make_args(shape, dtype))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "alpha,grad", [(2**-8, 0.125), (2**20, -64.0), (float(2**127), 64.0), (129.0, 0.0)]
)
def test_cv_scaling(dtype, alpha, grad):
    cpu = list(make_args((129, 129, 4098), dtype))
    cpu[3] = torch.tensor([alpha], dtype=torch.float32)
    cpu[6] = torch.tensor([grad], dtype=torch.float32)
    check(cpu)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cv_determinism(dtype):
    args = to_npu(make_args((257, 513, 16386), dtype))
    outputs = [torch.ops.npu.chunk_loss_grad(*args).cpu() for _ in range(4)]
    assert all(torch.equal(outputs[0], x) for x in outputs[1:])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cv_offset(dtype):
    cpu = make_args((129, 129, 4098), dtype)
    args = list(to_npu(cpu))
    for index in (0, 1):
        args[index] = torch.cat((torch.zeros_like(args[index][:1]), args[index]), 0)[1:]
        assert args[index].is_contiguous() and args[index].storage_offset() == 129
    actual = torch.ops.npu.chunk_loss_grad(*args).cpu()
    ratio, error = _judge(actual, golden(cpu), dtype)
    assert torch.isfinite(actual).all()
    assert ratio >= REQUIRED_MATCHED_RATIO and error <= MAX_ABS_ERROR_LIMIT[dtype]
