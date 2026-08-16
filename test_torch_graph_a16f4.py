#!/usr/bin/env python3
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""A16F4 (FP4_E2M1) torchair 图模式 e2e: NZ per-group / MX（非转置 weight）
flow: npu_weight_quant_preprocess (eager) -> torch.compile(npu_weight_quant_batchmatmul)
静态图 (dynamic=False) + 动态图 (dynamic=True, M 动态)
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
FP4 = 296  # torch_npu.float4_e2m1fn_x2
E8M0 = 293  # torch_npu.float8_e8m0fnu

NPU_BACKEND = get_npu_backend(compiler_config=CompilerConfig())

FP4_VALS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)


def pack_fp4(w_np):
    sign = (w_np < 0).astype("uint8") << 3
    mag = np.abs(w_np)
    nib = np.array(
        [np.argmin(np.abs(FP4_VALS - v)) for v in mag.ravel()], dtype=np.uint8
    ).reshape(w_np.shape)
    nib = (nib | sign).astype("uint8")
    return (nib[:, 1::2] << 4) | nib[:, 0::2]


def make_x(m, k):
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
            x, w, s, antiquant_group_size=self.group_size, weight_dtype=FP4
        )


def run(tag, out_weight, out_scale, gs, wd, K, ms=(16, 32)):
    all_ok = True
    for i, m in enumerate(ms):
        dynamic = i > 0
        model = torch.compile(WqbmmModel(gs), backend=NPU_BACKEND, dynamic=dynamic)
        x = make_x(m, K)
        y_golden = x.numpy().astype(np.float64) @ wd
        x_npu = x.npu()
        if dynamic:
            torch._dynamo.mark_dynamic(x_npu, 0)
        y = model(x_npu, out_weight, out_scale)
        all_ok &= compare(
            f"{tag} {'dyn' if dynamic else 'static'} M={m}",
            y_golden,
            y.cpu().float().numpy(),
        )
    return all_ok


def test_pergroup_graph(K=256, N=128, gs=64):
    tag = f"graph NZ per-group gs={gs}"
    print(f"\n=== {tag} ===")
    G = K // gs
    w_np = np.random.choice(
        [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        size=(K, N),
    )
    w_packed = pack_fp4(w_np)
    scale = np.array([0.5, 1.0, 2.0, 4.0] * (G * N // 4), dtype=np.float16).reshape(
        G, N
    )
    wd = (w_np.reshape(G, gs, N) * scale.astype(np.float64)[:, None, :]).reshape(K, N)

    weight = torch.from_numpy(w_packed).npu()
    out_weight, out_scale, _, _ = torch.ops.npu.npu_weight_quant_preprocess(
        weight, torch.from_numpy(scale).npu(), FP16, FP4, FP16, None, None, None, gs
    )
    print(
        f"  out_weight: {out_weight.shape} format={torch_npu.get_npu_format(out_weight)}"
    )
    return run(tag, out_weight, out_scale, gs, wd, K)


def test_mx_graph(K=256, N=128):
    tag = "graph MX gs=32"
    print(f"\n=== {tag} ===")
    gs = 32
    w_np = np.random.choice(
        [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        size=(K, N),
    )
    w_packed = pack_fp4(w_np)
    # MX scale 约定（与 wqbmmv2 MX kernel 一致）：2D [G=K/32, N] 连续 E8M0（真实 torch dtype float8_e8m0fnu）
    G32 = K // gs
    scale_val = np.array(
        [0x7F, 0x80, 0x7E, 0x81] * (G32 * N // 4), dtype=np.uint8
    ).reshape(G32, N)
    scale = torch.from_numpy(scale_val.copy()).view(torch.float8_e8m0fnu).npu()

    sv = np.power(2.0, scale_val.astype(np.int64) - 127)
    wd = (w_np.reshape(G32, gs, N) * sv[:, None, :]).reshape(K, N)

    weight = torch.from_numpy(w_packed).npu()
    out_weight, out_scale, _, _ = torch.ops.npu.npu_weight_quant_preprocess(
        weight, scale, FP16, FP4, E8M0, None, None, None, gs
    )
    print(
        f"  out_weight: {out_weight.shape} format={torch_npu.get_npu_format(out_weight)}"
    )
    return run(tag, out_weight, out_scale, gs, wd, K)


def main():
    all_ok = True
    all_ok &= test_pergroup_graph(256, 128, 64)
    all_ok &= test_mx_graph(256, 128)
    print(
        "\n=== ALL A16F4 GRAPH TESTS PASSED ===" if all_ok else "\n=== SOME FAILED ==="
    )
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
