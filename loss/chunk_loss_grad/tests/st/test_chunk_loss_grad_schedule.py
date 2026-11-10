# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Accuracy/lifetime regressions for the new N-window and V-task schedules.

Upstream scaling makes these cases sensitive to missing/twice-counted partials;
the reference is the independent FP64 mathematical formula, not a tiled model.
"""

from pathlib import Path
import json
import os
import pytest
import torch
from precision_cases import golden
from precision_metrics import _judge, REQUIRED_MATCHED_RATIO, MAX_ABS_ERROR_LIMIT

torch.ops.load_library(
    str(
        Path(__file__).resolve().parents[2]
        / "pytorch/build/libchunk_loss_grad_torch.so"
    )
)
torch.set_num_threads(1)

SHAPES = [
    (65, 17, 129),
    (129, 33, 257),
    (257, 17, 129),
    (513, 33, 129),
    (1025, 8, 257),
    (1025, 8, 17),
    (3, 4097, 17),
    (7, 33, 15),
    (7, 33, 16),
    (7, 33, 17),
    (5, 17, 4097),
    (5, 7, 8193),
    (3, 32767, 17),
    (3, 65536, 17),
    (33, 32767, 17),
    (65, 65536, 17),
    (33, 32767, 457),
    # Large dense dispatch: full/tail Cube M, odd H, N tail and a second
    # token window. Compare the actual operator with independent math.
    (128, 128, 1024),
    (129, 129, 1025),
    (257, 257, 1089),
    (513, 257, 1153),
    (284, 2049, 1025),
    (129, 129, 4097),
    (129, 129, 8193),
    (129, 129, 16385),
    (513, 257, 16385),
    (1025, 129, 16385),
]


def make_args(shape, dtype):
    n, h, v = shape
    gen = torch.Generator().manual_seed(20261103 + n + h + v)
    x = (torch.randn(n, h, generator=gen) * 0.125).to(dtype)
    w = (torch.randn(v, h, generator=gen) * 0.125).to(dtype)
    labels = torch.arange(n, dtype=torch.int64) * 17 % v
    logits = x.float() @ w.float().T
    maximum = logits.amax(1)
    denominator = (logits - maximum[:, None]).exp().sum(1)
    return (
        x,
        w,
        labels,
        torch.tensor([float(n)]),
        maximum,
        denominator,
        torch.tensor([8.0 if h >= 32767 else 64.0]),
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_schedule_accuracy(shape, dtype):
    cpu = make_args(shape, dtype)
    reference = golden(cpu)
    actual = torch.ops.npu.chunk_loss_grad(*(t.npu() for t in cpu)).cpu()
    ratio, error = _judge(actual, reference, dtype)
    if os.environ.get("CHUNKLOSS_SCHEDULE_RESULTS"):
        with open(os.environ["CHUNKLOSS_SCHEDULE_RESULTS"], "a") as log:
            log.write(
                json.dumps(
                    dict(
                        shape=shape,
                        dtype=str(dtype),
                        matched_ratio=ratio,
                        max_abs=error,
                    )
                )
                + "\n"
            )
    assert torch.isfinite(actual).all()
    assert ratio >= REQUIRED_MATCHED_RATIO and error <= MAX_ABS_ERROR_LIMIT[dtype], (
        shape,
        dtype,
        ratio,
        error,
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_pipeline_determinism(dtype):
    args = tuple(t.npu() for t in make_args((1025, 8, 257), dtype))
    outputs = [torch.ops.npu.chunk_loss_grad(*args).cpu() for _ in range(3)]
    assert all(torch.equal(outputs[0], x) for x in outputs[1:])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("v", [1025, 16385])
def test_large_dense_determinism(dtype, v):
    args = tuple(t.npu() for t in make_args((513, 129, v), dtype))
    outputs = [torch.ops.npu.chunk_loss_grad(*args).cpu() for _ in range(3)]
    assert all(torch.equal(outputs[0], x) for x in outputs[1:])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_real_npu_offset(dtype):
    cpu = make_args((129, 17, 257), dtype)
    args = [t.npu() for t in cpu]
    for index in (0, 1):
        args[index] = torch.cat((torch.zeros_like(args[index][:1]), args[index]), 0)[1:]
        assert args[index].is_contiguous() and args[index].storage_offset() == 17
    actual = torch.ops.npu.chunk_loss_grad(*args).cpu()
    ratio, error = _judge(actual, golden(cpu), dtype)
    assert torch.isfinite(actual).all()
    assert ratio >= REQUIRED_MATCHED_RATIO and error <= MAX_ABS_ERROR_LIMIT[dtype]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_large_dense_npu_offset(dtype):
    cpu = make_args((129, 129, 16385), dtype)
    args = [t.npu() for t in cpu]
    for index in (0, 1):
        args[index] = torch.cat((torch.zeros_like(args[index][:1]), args[index]), 0)[1:]
        assert args[index].is_contiguous() and args[index].storage_offset() == 129
    actual = torch.ops.npu.chunk_loss_grad(*args).cpu()
    ratio, error = _judge(actual, golden(cpu), dtype)
    assert torch.isfinite(actual).all()
    assert ratio >= REQUIRED_MATCHED_RATIO and error <= MAX_ABS_ERROR_LIMIT[dtype]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "alpha,upstream",
    [(2**-8, 0.125), (2**20, -64.0), (float(2**127), 64.0), (513.0, 0.0)],
)
def test_pipeline_scaling(dtype, alpha, upstream):
    cpu = list(make_args((513, 17, 17), dtype))
    cpu[3] = torch.tensor([alpha], dtype=torch.float32)
    cpu[6] = torch.tensor([upstream], dtype=torch.float32)
    actual = torch.ops.npu.chunk_loss_grad(*(t.npu() for t in cpu)).cpu()
    ratio, error = _judge(actual, golden(cpu), dtype)
    assert torch.isfinite(actual).all()
    assert ratio >= REQUIRED_MATCHED_RATIO and error <= MAX_ABS_ERROR_LIMIT[dtype], (
        alpha,
        upstream,
        ratio,
        error,
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "alpha,upstream",
    [(2**-8, 0.125), (2**20, -64.0), (float(2**127), 64.0), (513.0, 0.0)],
)
def test_large_dense_scaling(dtype, alpha, upstream):
    cpu = list(make_args((513, 129, 16385), dtype))
    cpu[3] = torch.tensor([alpha], dtype=torch.float32)
    cpu[6] = torch.tensor([upstream], dtype=torch.float32)
    actual = torch.ops.npu.chunk_loss_grad(*(t.npu() for t in cpu)).cpu()
    ratio, error = _judge(actual, golden(cpu), dtype)
    assert torch.isfinite(actual).all()
    assert ratio >= REQUIRED_MATCHED_RATIO and error <= MAX_ABS_ERROR_LIMIT[dtype], (
        alpha,
        upstream,
        ratio,
        error,
    )
