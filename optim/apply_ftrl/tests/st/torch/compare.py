#!/usr/bin/env python3
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""
apply_ftrl PyTorch ST —— 精度比对模块。

权威口径（对齐 `iter1-integration-report.md` §2 与 spec.numerical_tolerance.per_dtype）：
    **close(rtol + atol)**，逐元素判定 `|actual - golden| <= atol + rtol * |golden|`，
    逐 dtype 采信 spec 严格容差：
        float32  rtol=1e-4  atol=1e-5
        float16  rtol=1e-3  atol=1e-3
        bfloat16 rtol=8e-3  atol=8e-3

    同时输出 **MERE/MARE** 统计（mean/max relative error）作为诊断量，
    用于重点场景 fp32 灾难性抵消（issue #29）如实报告，**不据此改容差凑数**。

约束（改写铁律）：本模块的容差数值只读自 spec，禁止为凑 PASS 放宽。
"""

import torch


# spec.yaml numerical_tolerance.per_dtype —— 唯一真值源，禁止在此放宽。
SPEC_TOL = {
    torch.float32: (1.0e-4, 1.0e-5),
    torch.float16: (1.0e-3, 1.0e-3),
    torch.bfloat16: (8.0e-3, 8.0e-3),
}


def get_tol(dtype: torch.dtype):
    """返回 (rtol, atol)；未知 dtype 回退到 fp32 严格档。"""
    return SPEC_TOL.get(dtype, SPEC_TOL[torch.float32])


def _rel_errors(golden: torch.Tensor, actual: torch.Tensor) -> torch.Tensor:
    """逐元素相对误差 |g-a| / (|g| + tiny)。"""
    g = golden.flatten().float()
    a = actual.flatten().float()
    eps = torch.finfo(torch.float32).tiny
    return (g - a).abs() / (g.abs() + eps)


def close_stats(golden: torch.Tensor, actual: torch.Tensor, dtype: torch.dtype) -> dict:
    """
    计算 close(rtol+atol) 逐元素判定 + MERE/MARE 诊断。

    返回 dict：
        n            元素数
        close_all    是否全部元素满足 close（权威 PASS 判据）
        close_ratio  满足 close 的元素占比（重点场景统计用）
        mere         mean relative error（诊断）
        mare         max  relative error（诊断）
        max_abs      max absolute error（诊断）
        rtol, atol   本 dtype 采信的 spec 容差
    """
    rtol, atol = get_tol(dtype)

    n = golden.numel()
    if n == 0:
        # 空 tensor：契约为 returns_empty，两侧均空即视为一致。
        return {
            "n": 0,
            "close_all": bool(actual.numel() == 0),
            "close_ratio": 1.0,
            "mere": 0.0,
            "mare": 0.0,
            "max_abs": 0.0,
            "rtol": rtol,
            "atol": atol,
        }

    g = golden.flatten().float()
    a = actual.flatten().float()
    abs_err = (g - a).abs()
    # 权威 close 语义：torch.isclose(rtol+atol)，与 numpy/torch allclose 一致，
    #   正确处理同号 inf（半精度饱和一致视为 close）。此前手写 |g-a|<=... 对 inf 会得 nan
    #   而误判 FAIL；此处改用标准算子（rtol/atol 数值不变，非放宽容差，仅修正比对算子）。
    close_mask = torch.isclose(a, g, rtol=rtol, atol=atol, equal_nan=False)
    close_ratio = close_mask.float().mean().item()

    rel = _rel_errors(golden, actual)

    # max_abs 仅统计有限元素，避免 inf-inf=nan 掩盖真实最大绝对误差
    fin = torch.isfinite(abs_err)
    max_abs = abs_err[fin].max().item() if fin.any() else float("inf")

    return {
        "n": int(n),
        "close_all": bool(close_mask.all().item()),
        "close_ratio": close_ratio,
        "mere": rel.mean().item(),
        "mare": rel.max().item(),
        "max_abs": max_abs,
        "rtol": rtol,
        "atol": atol,
    }


def compare_results(
    golden: torch.Tensor,
    actual: torch.Tensor,
    dtype: torch.dtype = None,
    name: str = "",
    verbose: bool = True,
) -> bool:
    """
    单张量 close 比对，返回是否 PASS（close_all）。失败或 verbose 时打印统计。
    """
    if dtype is None:
        dtype = golden.dtype
    s = close_stats(golden, actual, dtype)

    if verbose or not s["close_all"]:
        tag = "PASS" if s["close_all"] else "FAIL"
        print(
            f"    [{name}] close={tag} ratio={s['close_ratio'] * 100:.2f}% "
            f"MERE={s['mere']:.3e} MARE={s['mare']:.3e} max_abs={s['max_abs']:.3e} "
            f"(rtol={s['rtol']:.1e} atol={s['atol']:.1e} n={s['n']})"
        )
        if not s["close_all"] and s["n"] > 0:
            g = golden.flatten().float()
            a = actual.flatten().float()
            idx = (g - a).abs().argmax().item()
            print(
                f"      max_abs @ [{idx}] golden={g[idx].item():.6g} actual={a[idx].item():.6g}"
            )

    return s["close_all"]


# ============================================================================
# 等价类判据（CP① 方案①：RegBase ≡ 原 atvoss/DAG(fp32) 等价，数据驱动可举证）
# ============================================================================

# NPU 相对等价类基线允许的 close 占比回退裕度（百分点/100）。
#   NPU 是「第三条等价 fp32 实现」，与 golden(powf)/equiv(explog) 同族，允许同量级离散。
EQUIV_MARGIN = 0.02


def equiv_band_verdict(close_ratio_npu: float, close_ratio_equiv: float) -> bool:
    """
    单输出「是否落在等价类离散带内」判据。

    仅当参考对（golden powf vs equiv explog）自身已离散（close_ratio_equiv < 1.0，即处于
    fp32 病态域）、且 NPU 的 close 占比不比该等价类基线更差（>= 基线 - EQUIV_MARGIN）时，
    判定 NPU 落在等价类固有离散带内（equivalent）。

    若参考对完全一致（close_ratio_equiv == 1.0，well-conditioned 域）而 NPU 仍失配，
    则**不**认可为等价类 —— 属真实回退，交由上层判 FAIL。
    """
    if close_ratio_equiv >= 1.0:
        return False
    return close_ratio_npu >= (close_ratio_equiv - EQUIV_MARGIN)


# ============================================================================
# 自测（不依赖 NPU）
# ============================================================================


def _selftest() -> bool:
    ok = True
    # 完全一致 -> PASS
    g = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    ok &= compare_results(g, g.clone(), torch.float32, "identical", verbose=False)
    # 在 fp32 close 容差内的小扰动 -> PASS
    a = g + torch.tensor([1e-6, 1e-6, 1e-6])
    ok &= compare_results(g, a, torch.float32, "within_tol", verbose=False)
    # 超差 -> FAIL
    b = g + torch.tensor([1.0, 0.0, 0.0])
    ok &= compare_results(g, b, torch.float32, "over_tol", verbose=False) is False
    # 空 tensor -> PASS
    e = torch.zeros((0,), dtype=torch.float32)
    ok &= compare_results(e, e.clone(), torch.float32, "empty", verbose=False)
    print(f"compare.py 自测: {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    import sys

    sys.exit(0 if _selftest() else 1)
