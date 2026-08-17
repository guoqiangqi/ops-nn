#!/usr/bin/env python3
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""A16S4 INT4 torch 图模式 e2e 全数据流: torchair 静态图 + 动态图

flow: npu_weight_quant_preprocess (eager，图外) -> torch.compile(npu_weight_quant_batchmatmul)
无 out_weight_format 参数，ND/NZ 由 preprocess 按 weight 属性内部判定：
- per-tensor（scale 单元素）：不支持 NZ，转置/非转置一律 ND 直拷
- per-channel / per-group：非转置 → NZ 转换；转置 → ND 直拷
- ND 非转置场景为纯透传，不经 preprocess，ND 载体直接进图喂 wqbmmv2（direct=True）
flows: NZ per-channel / NZ per-group / ND per-channel(trans) / ND per-group(trans) /
       ND per-channel(直入) / ND per-group(直入) / per-tensor / per-tensor(trans)
"""

import os

os.environ["ENABLE_ACLNN"] = "true"  # 图模式使能 ACLNN 回调

import numpy as np
import torch
import torch_npu  # noqa: F401
from torch_npu.dynamo.torchair import get_npu_backend
from torchair.configs.compiler_config import CompilerConfig

torch.manual_seed(42)
FP16 = 5  # torch ScalarType Half
INT4 = 285  # torch_npu.int4

NPU_BACKEND = get_npu_backend(compiler_config=CompilerConfig())


def pack_int4(w_np):
    # [K, N] int8 (-8..7) -> uint8 [K, N/2], low nibble = even n
    w = (w_np.numpy() & 0xF).astype("uint8")
    return (w[:, 1::2] << 4) | w[:, 0::2]


def pack_int4_along_k(w_np):
    # [K, N] int8 -> uint8 [N, K/2] 物理（沿 K 打包, low nibble = even k）
    w = (w_np.numpy() & 0xF).astype("uint8")
    return np.ascontiguousarray((w[1::2, :].T << 4) | w[0::2, :].T)


def make_weight(w_np, trans):
    if trans:
        # uint8 [K/2, N] strides [1, K/2]
        return torch.from_numpy(pack_int4_along_k(w_np)).npu().t()
    return torch.from_numpy(pack_int4(w_np)).npu()


def make_x(m, k):
    # fp16 精确可表示值，保证 CPU golden 与 kernel fp16 算术 bit-exact
    return torch.tensor(
        [0.5, -0.5, 1.0, -1.0] * (m * k // 4), dtype=torch.float16
    ).reshape(m, k)


def compare(tag, y_golden, y_actual):
    diff = abs(y_golden - y_actual)
    rel = diff / (abs(y_golden) + 1e-8)
    bad = ((diff > 1e-2) & (rel > 1e-3)).sum()
    print(f"[{tag}] max abs diff: {diff.max():.4g}, mismatch: {bad} / {y_golden.size}")
    ok = bad == 0
    print(f"[{tag}] {'PASS' if ok else 'FAIL'}")
    return ok


class WqbmmModel(torch.nn.Module):
    def __init__(self, group_size):
        super().__init__()
        self.group_size = group_size

    def forward(self, x, w, s):
        return torch.ops.npu.npu_weight_quant_batchmatmul(
            x, w, s, antiquant_group_size=self.group_size, weight_dtype=INT4
        )


def run_flow(tag, K, N, gs=0, trans=False, pertensor=False, direct=False, ms=(16, 32)):
    """单条数据流: 静态图(ms[0]) + 动态图(多组 M)"""
    print(f"\n=== flow: {tag} (K={K} N={N} gs={gs} trans={trans} direct={direct}) ===")
    G = K // gs if gs > 0 else 0
    w_np = torch.randint(-8, 8, (K, N), dtype=torch.int8)
    if pertensor:
        scale = torch.tensor([1.5], dtype=torch.float16)
        wd = w_np.float() * scale.float()
    elif gs > 0:
        scale = torch.tensor(
            [0.5, 1.0, 1.5, 2.0] * (G * N // 4), dtype=torch.float16
        ).reshape(G, N)
        wd = (w_np.float().reshape(G, gs, N) * scale.float().unsqueeze(1)).reshape(K, N)
    else:
        scale = torch.tensor([0.5, 1.0, 1.5, 2.0] * (N // 4), dtype=torch.float16)
        wd = w_np.float() * scale.float()

    weight = make_weight(w_np, trans)
    # 转置 weight 需配转置 scale：view [G, N] strides [1, G]（物理 [N, G]）
    scale_npu = (
        torch.from_numpy(np.ascontiguousarray(scale.numpy().T)).npu().t()
        if trans and gs > 0
        else scale.npu()
    )
    if direct:
        # ND 非转置为纯透传，不经 preprocess，ND 载体直接进图
        out_weight, out_scale = weight, scale_npu
    else:
        out_weight, out_scale, _, _ = torch.ops.npu.npu_weight_quant_preprocess(
            weight, scale_npu, FP16, INT4, FP16, None, None, None, gs
        )
    print(
        f"  out_weight: {out_weight.shape} strides={out_weight.stride()} "
        f"format={torch_npu.get_npu_format(out_weight)}"
    )

    all_ok = True
    for i, m in enumerate(ms):
        dynamic = i > 0  # 第一组静态图，其余走动态图
        model = torch.compile(WqbmmModel(gs), backend=NPU_BACKEND, dynamic=dynamic)
        x = make_x(m, K)
        y_golden = (x.float() @ wd).numpy()
        x_npu = x.npu()
        if dynamic:
            torch._dynamo.mark_dynamic(x_npu, 0)
        y = model(x_npu, out_weight, out_scale)
        sub = f"{tag} {'dyn' if dynamic else 'static'} M={m}"
        all_ok &= compare(sub, y_golden, y.cpu().float().numpy())
    return all_ok


def main():
    all_ok = True
    K, N = 256, 128
    # NZ per-channel
    all_ok &= run_flow("NZ per-channel", K, N)
    # NZ per-group
    all_ok &= run_flow("NZ per-group gs=64", K, N, gs=64)
    # ND per-channel（转置 weight，preprocess 内部判定 ND）
    all_ok &= run_flow("ND per-channel(trans)", K, N, trans=True)
    # ND per-group（转置 weight，配转置 scale）
    all_ok &= run_flow("ND per-group(trans) gs=64", K, N, gs=64, trans=True)
    # ND per-channel / per-group（非转置，纯透传直入）
    all_ok &= run_flow("ND per-channel(direct)", K, N, direct=True)
    all_ok &= run_flow("ND per-group(direct) gs=64", K, N, gs=64, direct=True)
    # per-tensor（scale 单元素，一律 ND）
    all_ok &= run_flow("per-tensor", K, N, pertensor=True)
    all_ok &= run_flow("per-tensor(trans)", K, N, pertensor=True, trans=True)
    print("\n=== ALL FLOWS PASS ===" if all_ok else "\n=== SOME FLOWS FAILED ===")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
