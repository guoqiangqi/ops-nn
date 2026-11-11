# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent CPU inputs/cache producer and FP64 mathematical golden."""

from dataclasses import dataclass
import torch

SHAPES = [
    (1, 1, 1),
    (1, 1, 2),
    (2, 2, 16),
    (3, 16, 24),
    (7, 13, 9),
    (31, 16, 127),
    (32, 32, 128),
    (33, 17, 129),
    (63, 64, 64),
    (64, 64, 128),
    (65, 17, 129),
    (127, 8, 257),
    (128, 16, 17),
    (129, 33, 257),
    (3, 4095, 17),
    (3, 4096, 17),
    (3, 4097, 17),
    (1, 1, 3073),
    (64, 128, 256),
    (257, 3, 7),
]
SPECIAL = [
    "zero_hidden",
    "zero_weight",
    "ones",
    "negative",
    "grad_zero",
    "grad_negative",
    "alpha_fraction",
    "alpha_large",
    "alpha_subnormal_single_class",
    "exp_minus90",
    "hidden_subnormal",
    "mixed_subnormal",
    "g_overflow_finite_output",
    "hidden_large_g_small",
    "contiguous_offset",
]


@dataclass(frozen=True)
class Case:
    name: str
    dtype: torch.dtype
    shape: tuple = (7, 13, 9)

    @property
    def id(self):
        return f"{self.name}_{str(self.dtype).split('.')[-1]}_{'x'.join(map(str, self.shape))}"


CASES = [
    Case("random", dtype, shape)
    for dtype in (torch.float16, torch.bfloat16)
    for shape in SHAPES
]
CASES += [
    Case(name, dtype) for dtype in (torch.float16, torch.bfloat16) for name in SPECIAL
]


def inputs(case):
    torch.manual_seed(20261103)
    n, h, v = case.shape
    x = (torch.randn(n, h) * 0.125).to(case.dtype)
    w = (torch.randn(v, h) * 0.125).to(case.dtype)
    labels = torch.arange(n, dtype=torch.int64) % v
    alpha, grad = torch.tensor([float(n)]), torch.tensor([0.75])
    name = case.name
    if name == "zero_hidden":
        x.zero_()
    if name == "zero_weight":
        w.zero_()
    if name == "ones":
        x.fill_(1)
        w.fill_(1)
    if name == "negative":
        x = -x.abs()
        w = -w.abs()
    if name == "grad_zero":
        grad.zero_()
    if name == "grad_negative":
        grad.fill_(-2)
    if name == "alpha_fraction":
        alpha.fill_(2**-8)
    if name == "alpha_large":
        alpha.fill_(float(2**127))
    if name == "alpha_subnormal_single_class":
        x = torch.ones(1, 1, dtype=case.dtype)
        w = torch.zeros(1, 1, dtype=case.dtype)
        labels = torch.zeros(1, dtype=torch.int64)
        alpha.fill_(2**-140)
    if name == "exp_minus90":
        x = torch.ones(1, 1, dtype=case.dtype)
        w = torch.tensor([[0], [-90]], dtype=case.dtype)
        labels = torch.zeros(1, dtype=torch.int64)
        alpha.fill_(1)
    tiny = torch.finfo(case.dtype).tiny
    if name == "hidden_subnormal":
        x.fill_(tiny / 2)
    if name == "mixed_subnormal":
        x[:, ::2] = tiny / 2
    if name == "g_overflow_finite_output":
        x = torch.full((1, 1), 2**-20, dtype=case.dtype)
        w = torch.zeros(2, 1, dtype=case.dtype)
        labels = torch.zeros(1, dtype=torch.int64)
        alpha.fill_(2**-24)
        grad.fill_(1)
    if name == "hidden_large_g_small":
        x = torch.full(
            (1, 1),
            float(2**14 if case.dtype == torch.float16 else 2**120),
            dtype=case.dtype,
        )
        w = torch.zeros(2, 1, dtype=case.dtype)
        labels = torch.zeros(1, dtype=torch.int64)
        alpha.fill_(float(2**20 if case.dtype == torch.float16 else 2**127))
        grad.fill_(1)
    if name == "contiguous_offset":
        x = torch.cat((torch.zeros_like(x[:1]), x), dim=0)[1:]
        w = torch.cat((torch.zeros_like(w[:1]), w), dim=0)[1:]
    # Cache production matches FP32 forward-cache semantics; golden uses the supplied cache.
    logits = x.float() @ w.float().T
    maximum = logits.amax(1)
    denominator = (logits - maximum[:, None]).exp().sum(1)
    result = (x, w, labels, alpha, maximum, denominator, grad)
    assert sum(t.numel() for t in result) + w.numel() <= 200_000
    assert all(torch.isfinite(t).all() for t in result)
    return result


def golden(args, ignore_index=-100):
    x, w, labels, alpha, maximum, denominator, grad = args
    logits = x.double() @ w.double().T
    g = (logits - maximum.double()[:, None]).exp() / denominator.double()[:, None]
    valid = labels != ignore_index
    rows = torch.arange(x.shape[0])[valid]
    g[rows, labels[valid]] -= 1
    g[~valid] = 0
    return (((g / alpha.double()).T @ x.double()) * grad.double()).float()


def to_npu(args):
    """Transfer six Tensor inputs; alpha is a host Python float."""
    return tuple(
        float(value) if i == 3 else value.npu() for i, value in enumerate(args)
    )
