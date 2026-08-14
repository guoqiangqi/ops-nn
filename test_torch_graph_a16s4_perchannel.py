#!/usr/bin/env python3
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""A16S4 INT4 torch 图模式 e2e: NZ per-channel 非转置 (torchair 静态图 + 动态图)
flow: npu_weight_quant_preprocess (eager, ND -> NZ_C0_16) -> torch.compile(npu_weight_quant_batchmatmul)
case 1: 静态图 (dynamic=False)
case 2: 动态图 (dynamic=True, mark_dynamic on M), 多组 M 验证
"""

import os

os.environ["ENABLE_ACLNN"] = "true"  # 图模式使能 ACLNN 回调

import torch
import torch_npu  # noqa: F401
from torch_npu.dynamo.torchair import get_npu_backend
from torchair.configs.compiler_config import CompilerConfig

K, N = 256, 128
torch.manual_seed(42)


def pack_int4(weight_unpacked):
    # [K, N] int8 (-8..7) -> uint8 [K, N/2], low nibble = even n
    w = (weight_unpacked & 0xF).astype("uint8")
    return (w[:, 1::2] << 4) | w[:, 0::2]


def make_x(m):
    # fp16 精确可表示值，保证 CPU golden 与 kernel fp16 算术 bit-exact
    return torch.tensor(
        [0.5, -0.5, 1.0, -1.0] * (m * K // 4), dtype=torch.float16
    ).reshape(m, K)


def compare(tag, y_golden, y_actual):
    diff = abs(y_golden - y_actual)
    rel = diff / (abs(y_golden) + 1e-8)
    bad = ((diff > 1e-2) & (rel > 1e-3)).sum()
    print(f"[{tag}] max abs diff: {diff.max()}, mismatch: {bad} / {y_golden.size}")
    print(f"[{tag}] y_golden[0,:8]: {y_golden[0, :8]}")
    print(f"[{tag}] y_actual[0,:8]: {y_actual[0, :8]}")
    ok = bad == 0
    print(f"[{tag}] {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    # ---- data ----
    w_np = torch.randint(-8, 8, (K, N), dtype=torch.int8)
    w_packed = pack_int4(w_np.numpy())  # uint8 [K, N/2]
    scale_f = torch.tensor([0.5, 1.0, 1.5, 2.0] * (N // 4), dtype=torch.float16)

    # ---- npu tensors ----
    weight = torch.from_numpy(w_packed).npu()  # uint8 [K, N/2] 非转置
    weight_scale = scale_f.npu()  # fp16 [N]

    # ---- preprocess (eager): ND -> NZ_C0_16 ----
    out_weight, out_scale, _, _ = torch.ops.npu.npu_weight_quant_preprocess(
        weight,
        weight_scale,
        5,  # x_dtype = torch ScalarType Half (FP16)
        285,  # weight_dtype = torch_npu.int4
        5,  # weight_scale_dtype = Half (FP16)
        None,
        None,
        None,
        0,
    )
    print(
        "out_weight:",
        out_weight.shape,
        out_weight.dtype,
        "format:",
        torch_npu.get_npu_format(out_weight),
    )
    print("out_scale:", out_scale.shape, out_scale.dtype)

    # ---- model to compile ----
    class WqbmmModel(torch.nn.Module):
        def forward(self, x, w, s):
            return torch.ops.npu.npu_weight_quant_batchmatmul(
                x, w, s, antiquant_group_size=0, weight_dtype=285
            )

    config = CompilerConfig()
    npu_backend = get_npu_backend(compiler_config=config)

    all_pass = True

    # ================= case 1: 静态图 =================
    print("\n=== case 1: static graph (dynamic=False) ===")
    m_static = 16
    x_static = make_x(m_static)
    y_golden = (x_static.float() @ (w_np.float() * scale_f.float())).numpy()

    model_static = torch.compile(WqbmmModel(), backend=npu_backend, dynamic=False)
    y = model_static(x_static.npu(), out_weight, out_scale)
    all_pass &= compare("static", y_golden, y.cpu().float().numpy())

    # ================= case 2: 动态图 =================
    print("\n=== case 2: dynamic graph (dynamic=True, M dynamic) ===")
    model_dyn = torch.compile(WqbmmModel(), backend=npu_backend, dynamic=True)
    for m_dyn in (16, 32, 8):
        x_dyn = make_x(m_dyn)
        x_npu = x_dyn.npu()
        torch._dynamo.mark_dynamic(x_npu, 0)
        y_golden = (x_dyn.float() @ (w_np.float() * scale_f.float())).numpy()
        y = model_dyn(x_npu, out_weight, out_scale)
        all_pass &= compare(f"dynamic M={m_dyn}", y_golden, y.cpu().float().numpy())

    print("\n=== ALL PASS ===" if all_pass else "\n=== SOME CASES FAILED ===")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
