# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Latency check for the fused grouped matmul + SiTU-GLU kernel.

Baseline: installed ``torch_npu.npu_grouped_matmul`` (two up projections) plus
PyTorch SiTU-GLU and the row multiply. The fused kernel is compared on the
950DT/950PR target shape ``M=7683, K=3584, N=3072, E=7``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch_npu

SAMPLE_DIR = (
    Path(__file__).resolve().parents[3] / "samples/matmul/grouped_matmul_situ_glu"
)
sys.path.insert(0, str(SAMPLE_DIR))

from grouped_matmul_situ_glu import grouped_matmul_situ_glu

BETA = 1.3
LINEAR_BETA = 0.7
REPEAT = 10
WARMUP = 3


def _time(fn):
    for _ in range(WARMUP):
        fn()
    torch.npu.synchronize()
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(REPEAT):
        fn()
    end.record()
    torch.npu.synchronize()
    return start.elapsed_time(end) / REPEAT


def _installed_gmm(x, weight, group_list):
    return torch_npu.npu_grouped_matmul(
        [x],
        [weight],
        group_list=group_list,
        split_item=2,
        group_type=0,
        group_list_type=1,
    )[0]


def _baseline_two_gmm(x, wg, wu, group_list, mul_weight):
    gate = _installed_gmm(x, wg, group_list)
    up = _installed_gmm(x, wu, group_list)
    situ_a = BETA * torch.tanh(gate / BETA) * torch.sigmoid(gate)
    up_prime = LINEAR_BETA * torch.tanh(up / LINEAR_BETA)
    return situ_a * up_prime * mul_weight.unsqueeze(-1)


def _baseline_one_gmm(x, wgu, group_list, mul_weight):
    c = _installed_gmm(x, wgu, group_list)
    gate, up = torch.chunk(c, 2, dim=-1)
    situ_a = BETA * torch.tanh(gate / BETA) * torch.sigmoid(gate)
    up_prime = LINEAR_BETA * torch.tanh(up / LINEAR_BETA)
    return situ_a * up_prime * mul_weight.unsqueeze(-1)


def main():
    if not torch.npu.is_available():
        raise SystemExit("Ascend NPU is unavailable")
    device = torch.device("npu:0")
    torch.manual_seed(20261106)
    m, k, n, experts = 7683, 3584, 3072, 7
    counts = [m // experts + (1 if i < m % experts else 0) for i in range(experts)]
    x = torch.randn(m, k, dtype=torch.bfloat16, device=device)
    weight = torch.randn(2 * experts, n, k, dtype=torch.bfloat16, device=device)
    group_list = torch.tensor(counts, dtype=torch.int64, device=device)
    mul_weight = torch.rand(m, dtype=torch.float32, device=device)

    wg = weight[:experts].transpose(1, 2).contiguous()
    wu = weight[experts:].transpose(1, 2).contiguous()
    wgu = torch.cat((wg, wu), dim=2).contiguous()

    fused_ms = _time(
        lambda: grouped_matmul_situ_glu(
            x,
            weight,
            group_list,
            mul_weight=mul_weight,
            beta=BETA,
            linear_beta=LINEAR_BETA,
            group_list_type=0,
        )
    )
    two_gmm_ms = _time(lambda: _baseline_two_gmm(x, wg, wu, group_list, mul_weight))
    one_gmm_ms = _time(lambda: _baseline_one_gmm(x, wgu, group_list, mul_weight))
    gmm_only_ms = _time(lambda: _installed_gmm(x, wgu, group_list))

    print(f"shape M={m} K={k} N={n} E={experts} counts={counts}")
    print(f"fused                 : {fused_ms:.3f} ms")
    print(f"baseline two GMM      : {two_gmm_ms:.3f} ms")
    print(f"baseline one 2N GMM   : {one_gmm_ms:.3f} ms")
    print(f"installed 2N GMM only : {gmm_only_ms:.3f} ms")


if __name__ == "__main__":
    main()
