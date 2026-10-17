#!/usr/bin/env python3
# coding: utf-8
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""PyPTO-Pro lp_norm_reduce_v2 CPU golden reference (higher precision).

Ordinary Pro mode only.

基于 NPU golden（lp_norm_reduce_v2_golden.py）的数学逻辑，在 CPU 上以更高精度
（FP32）计算。供 test_lp_norm_reduce_v2.py 的精度校验使用。

与 NPU golden 的差异:
  - 不使用 NPU 设备，纯 CPU 计算
  - 不 import torch_npu
  - FP16/BF16 输入提升至 FP32 计算，**不降回原 dtype**（返回 FP32 = 更高精度）
  - 数学逻辑与 NPU golden 完全一致（含 ±inf 哨兵编码与空 axes = 全轴语义）
"""

import torch

# 家族约定的 ±inf 编码（与 SPEC machine contract 一致）
INF_POS_SENTINEL = 2147483647.0
INF_NEG_SENTINEL = -2147483648.0
INF_SENTINEL_TOL = 1.0


def _normalize_axes(axes, rank: int) -> list:
    """空 axes -> 全轴；负轴 +rank 折算；去重（首次出现）；升序。"""
    if isinstance(axes, torch.Tensor):
        axes = axes.tolist()
    axes_list = list(axes) if axes else []
    if not axes_list:
        axes_list = list(range(rank))
    seen = set()
    for a in axes_list:
        if not -rank <= a < rank:
            raise ValueError(f"axis {a} out of range for rank {rank}")
        seen.add(a + rank if a < 0 else a)
    return sorted(seen)


# ─────────────────────────────────────────────
# CPU Golden 参考实现（更高精度）
# ─────────────────────────────────────────────


def lp_norm_reduce_v2_golden_cpu(
    x: torch.Tensor,
    axes: torch.Tensor,
    p: float = 2.0,
    keepdim: bool = False,
    epsilon: float = 1e-12,
) -> torch.Tensor:
    """CPU 更高精度 golden 参考实现。

    与 lp_norm_reduce_v2_golden 数学逻辑一致，但:
      - 在 CPU 上执行
      - FP16/BF16 输入提升至 FP32 计算，不降回原 dtype
      - 返回 FP32 tensor

    Args:
        x: 输入 tensor（CPU，fp16/fp32/bf16，任意 rank ∈ [0,8]）。
        axes: 归约轴（int64 向量；空向量等价全轴；允许负轴）。
        p: 范数阶数（0 / 1 / 2 / 一般 p>0；±inf 以 2147483647.0 / -2147483648.0 编码）。
        keepdim: true 时归约维保留为 1。
        epsilon: 不参与计算（家族签名对齐保留）。

    Returns:
        计算结果 tensor（CPU，FP32）。
    """
    # FP16/BF16 → FP32（不降回）
    x_fp32 = x.to(torch.float32) if x.dtype in (torch.float16, torch.bfloat16) else x
    axes_norm = _normalize_axes(axes, x_fp32.dim())
    dims = tuple(axes_norm)

    if abs(p - INF_POS_SENTINEL) <= INF_SENTINEL_TOL:
        return x_fp32.abs().amax(dim=dims, keepdim=keepdim)
    if abs(p - INF_NEG_SENTINEL) <= INF_SENTINEL_TOL:
        return x_fp32.abs().amin(dim=dims, keepdim=keepdim)
    if p == 0.0:
        # NaN != 0 -> 计为非零；±0 计为零
        return (x_fp32 != 0).float().sum(dim=dims, keepdim=keepdim)
    if p < 0:
        raise ValueError(f"p={p} must be non-negative or the -inf sentinel")
    return x_fp32.abs().pow(p).sum(dim=dims, keepdim=keepdim)


# ==========================================
# 验证
# ==========================================


def _validate():
    """验证 CPU golden：FP32/低精度可运行、输出 FP32、shape 正确、NaN/Inf 语义。"""
    print("=" * 60)
    print("lp_norm_reduce_v2_golden_cpu 验证报告")
    print("=" * 60)

    all_pass = True
    axes_last = torch.tensor([-1], dtype=torch.int64)

    # 1. FP32 基本功能 + shape/dtype
    x = torch.randn(4, 16, dtype=torch.float32)
    out = lp_norm_reduce_v2_golden_cpu(x, axes_last)
    checks = [
        ("fp32 shape", tuple(out.shape) == (4,)),
        ("fp32 dtype==FP32", out.dtype == torch.float32),
        ("fp32 finite", bool(torch.isfinite(out).all().item())),
    ]

    # 2. 低精度输入提升（FP16/BF16 → FP32 输出）
    for dt in (torch.float16, torch.bfloat16):
        x16 = torch.randn(8, 300, dtype=torch.float32).clamp_(-4, 4).to(dt)
        o16 = lp_norm_reduce_v2_golden_cpu(x16, axes_last)
        checks.append((f"{dt} dtype==FP32", o16.dtype == torch.float32))
        checks.append((f"{dt} shape", tuple(o16.shape) == (8,)))
        checks.append((f"{dt} finite", bool(torch.isfinite(o16).all().item())))
        # 提升精度参考：与直接 fp32 计算一致
        ref = x16.float().abs().pow(2.0).sum(dim=-1)
        checks.append(
            (
                f"{dt} matches fp32 math",
                bool(((o16 - ref).abs() <= 1e-3 + 1e-3 * ref.abs()).all().item()),
            )
        )

    # 3. p 模式语义
    x0 = torch.randn(6, 32, dtype=torch.float32)
    x0[:, ::5] = 0.0
    checks.append(
        (
            "p0 count equals manual",
            bool(
                (
                    lp_norm_reduce_v2_golden_cpu(x0, axes_last, p=0.0)
                    == (x0 != 0).float().sum(dim=-1)
                )
                .all()
                .item()
            ),
        )
    )
    checks.append(
        (
            "p1 == abs().sum",
            bool(
                torch.allclose(
                    lp_norm_reduce_v2_golden_cpu(x0, axes_last, p=1.0),
                    x0.abs().sum(dim=-1),
                    atol=1e-5,
                )
            ),
        )
    )
    checks.append(
        (
            "p2 == (x*x).sum",
            bool(
                torch.allclose(
                    lp_norm_reduce_v2_golden_cpu(x0, axes_last, p=2.0),
                    (x0 * x0).sum(dim=-1),
                    atol=1e-4,
                )
            ),
        )
    )
    checks.append(
        (
            "pgen == pow(3.5).sum",
            bool(
                torch.allclose(
                    lp_norm_reduce_v2_golden_cpu(x0, axes_last, p=3.5),
                    x0.abs().pow(3.5).sum(dim=-1),
                    rtol=1e-4,
                )
            ),
        )
    )
    checks.append(
        (
            "pinf sentinel == max|x|",
            bool(
                torch.allclose(
                    lp_norm_reduce_v2_golden_cpu(x0, axes_last, p=INF_POS_SENTINEL),
                    x0.abs().amax(dim=-1),
                )
            ),
        )
    )
    checks.append(
        (
            "pneginf sentinel == min|x|",
            bool(
                torch.allclose(
                    lp_norm_reduce_v2_golden_cpu(x0, axes_last, p=INF_NEG_SENTINEL),
                    x0.abs().amin(dim=-1),
                )
            ),
        )
    )

    # 4. axes 语义：空 axes = 全轴（标量）；负轴折算；keepdim
    checks.append(
        (
            "empty axes == all-reduce scalar",
            lp_norm_reduce_v2_golden_cpu(x0, torch.tensor([], dtype=torch.int64)).shape
            == (),
        )
    )
    xa = torch.arange(4 * 6 * 5 * 9, dtype=torch.float32).reshape(4, 6, 5, 9)
    y_neg = lp_norm_reduce_v2_golden_cpu(xa, torch.tensor([-3, -2]), p=1.0)
    ref_neg = xa.abs().sum(dim=(1, 2))
    checks.append(("negative axes fold (shape)", tuple(y_neg.shape) == (4, 9)))
    checks.append(
        ("negative axes fold (value)", bool(torch.allclose(y_neg, ref_neg, rtol=1e-5)))
    )
    y_kd = lp_norm_reduce_v2_golden_cpu(
        torch.ones(2, 3, 4), torch.tensor([1]), p=2.0, keepdim=True
    )
    checks.append(("keepdim shape", tuple(y_kd.shape) == (2, 1, 4)))
    checks.append(
        ("keepdim value (sum of 1^2 over dim1)", bool((y_kd == 3.0).all().item()))
    )

    # 5. NaN/Inf 传播（输出含 NaN/Inf，非有限）
    xs = torch.randn(3, 8)
    xs[0, 0] = float("nan")
    xs[1, :] = float("inf")
    ys = lp_norm_reduce_v2_golden_cpu(xs, axes_last, p=2.0)
    checks.append(("NaN propagates", bool((ys[0:1] != ys[0:1]).all().item())))
    checks.append(("Inf propagates", bool((ys[1:2] == float("inf")).all().item())))

    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
        all_pass = all_pass and ok

    print("=" * 60)
    print(f"RESULT: {'ALL PASS' if all_pass else 'FAILED'}")
    return all_pass


if __name__ == "__main__":
    raise SystemExit(0 if _validate() else 1)
