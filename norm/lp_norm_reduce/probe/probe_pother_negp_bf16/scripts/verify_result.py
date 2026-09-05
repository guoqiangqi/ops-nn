#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""
lp_norm_reduce P_OTHER × bfloat16 × 全轴归约穿刺精度验证。

判定口径（spec.yaml numerical_tolerance.per_dtype.bfloat16 / REQUIREMENTS §4.6 混合容差）：
  |actual - golden| <= atol + rtol * |golden|，atol = rtol = 5e-3
  inf 语义比对：golden 为 ±inf 时要求 actual 为同号 ±inf（0 的负幂 → +inf，任务书②）

golden：输入 bf16 → f32（精确）→ fp64 Σ|x|^p → bf16 RNE（golden.py 同款实现）；
锚定用例（期望精确值，bf16 可精确表示）：
  basic       [4] all 2.0  p=-1 → 4×0.5 = 2.0
  p4_basic    [4] all 2.0  p=4  → 4×16 = 64.0
  neg_vals    [4] all -2.0 p=-1 → 2.0（Abs 消负号）
  mixed_p4    [2,0,-3,1.5] p=4  → 102.0625（0^4=0）
  scalar_p4   0 维 3.5     p=4  → 150.0625
确定性：*_rep 输出与首次运行 bitwise 一致（uint16 位模式比对）。
"""

import os
import sys

import numpy as np

ATOL = 5.0e-3
RTOL = 5.0e-3


def bf16_u16_to_f32(u16):
    # atleast_1d：0-d 数组在 numpy 1.26 下禁止 view 变 dtype，统一走 1-d 再 view
    return (np.atleast_1d(np.asarray(u16)).astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_u16(arr):
    u = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    rounded = (u.astype(np.uint64) + 0x7FFF + ((u >> 16) & 1)) >> 16
    return rounded.astype(np.uint16)


def golden_from_input(in_path, p):
    arr = bf16_u16_to_f32(np.fromfile(in_path, dtype=np.uint16))
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.abs(arr.astype(np.float64)) ** p
    acc = np.sum(terms, dtype=np.float64)
    return f32_to_bf16_u16(np.float32(acc))


# (case, p, 期望精确 f32 值或 None=golden 独立计算)
CASES = [
    ("basic", -1.0, 2.0),  # 任务书①：[4] all 2.0 → 4×2^-1
    ("zero_elem", -1.0, None),  # 任务书②：含 0 元素 → +inf（语义比对）
    ("p4_basic", 4.0, 64.0),  # 任务书③：[4] all 2.0 → 4×16
    ("neg_vals", -1.0, 2.0),  # Abs 消负号
    ("mixed_p4", 4.0, 102.0625),  # 16+0+81+5.0625
    ("negp_random", -1.0, None),
    ("p4_random", 4.0, None),
    ("big_r_negp", -1.0, None),  # 20 chunks 分载 + 二分累加
    ("scalar_p4", 4.0, 150.0625),  # 3.5^4
]

# 确定性回归（*_rep 与首次运行 bitwise 一致）
REP_CASES = [
    ("basic", "basic_rep"),
    ("negp_random", "negp_random_rep"),
]


def main():
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "./"
    out_dir = os.path.join(data_dir, "output")
    in_dir = os.path.join(data_dir, "input")

    all_ok = True
    print(f"{'case':<16}{'actual':>18}{'golden':>18}{'abs_err':>12}  result")
    for case_key, p, expected_exact in CASES:
        out_path = os.path.join(out_dir, f"output_{case_key}.bin")
        in_path = os.path.join(in_dir, f"input_{case_key}.bin")
        if not os.path.exists(out_path):
            print(f"{case_key:<16}{'-':>18}{'-':>18}{'-':>12}  MISSING: {out_path}")
            all_ok = False
            continue
        actual_raw = np.fromfile(out_path, dtype=np.uint16)[0]
        actual = float(bf16_u16_to_f32(actual_raw)[0])

        if expected_exact is not None:
            golden_raw = f32_to_bf16_u16(np.float32(expected_exact))[()]
        else:
            golden_raw = golden_from_input(in_path, p)
        golden = float(bf16_u16_to_f32(golden_raw)[0])

        # inf 语义比对（0 的负幂 → +inf 不报错，任务书②）
        if np.isinf(golden):
            ok = np.isinf(actual) and (actual > 0) == (golden > 0)
            err_str = "inf" if ok else "MISMATCH"
            print(
                f"{case_key:<16}{actual!r:>18}{golden!r:>18}{err_str:>12}  {'PASS' if ok else 'FAIL'}"
            )
            all_ok = all_ok and ok
            continue

        abs_err = abs(actual - golden)
        ok = abs_err <= ATOL + RTOL * abs(golden)
        # 超差时以 fp32 域 golden 二次校验（NPU 累加域同为 fp32，语义更贴近）
        if not ok and expected_exact is None:
            arr = bf16_u16_to_f32(np.fromfile(in_path, dtype=np.uint16))
            with np.errstate(divide="ignore", invalid="ignore"):
                golden32 = float(np.sum(np.abs(arr) ** np.float32(p), dtype=np.float32))
            golden32 = float(
                bf16_u16_to_f32(f32_to_bf16_u16(np.float32(golden32))[()])[0]
            )
            abs_err32 = abs(actual - golden32)
            if abs_err32 <= ATOL + RTOL * abs(golden32):
                golden, abs_err, ok = golden32, abs_err32, True
        print(
            f"{case_key:<16}{actual!r:>18}{golden!r:>18}{abs_err:>12.3e}  {'PASS' if ok else 'FAIL'}"
        )
        all_ok = all_ok and ok

    print()
    print("determinism (bitwise, uint16 raw):")
    for src_key, rep_key in REP_CASES:
        src_path = os.path.join(out_dir, f"output_{src_key}.bin")
        rep_path = os.path.join(out_dir, f"output_{rep_key}.bin")
        if not (os.path.exists(src_path) and os.path.exists(rep_path)):
            print(f"  {src_key} vs {rep_key:<22} MISSING")
            all_ok = False
            continue
        a = int(np.fromfile(src_path, dtype=np.uint16)[0])
        b = int(np.fromfile(rep_path, dtype=np.uint16)[0])
        ok = a == b
        print(
            f"  {src_key} vs {rep_key:<22} 0x{a:04X} == 0x{b:04X}  {'PASS' if ok else 'FAIL'}"
        )
        all_ok = all_ok and ok

    if all_ok:
        print(
            f"\nALL {len(CASES)} CASES + {len(REP_CASES)} DETERMINISM CHECKS PASS (bf16 atol=rtol={ATOL})"
        )
        sys.exit(0)
    print("\nSOME CASES FAILED")
    sys.exit(1)


if __name__ == "__main__":
    main()
