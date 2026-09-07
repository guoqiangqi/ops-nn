#!/usr/bin/env python3
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""
verify_result.py — lp_norm_reduce P_INF × bf16 穿刺精度验证

验收口径（任务书 / spec.yaml numerical_tolerance.per_dtype.bfloat16）：
  |actual - golden| <= atol + rtol * |golden|，atol = rtol = 5e-3，matched_ratio = 1.0
  —— P_INF max 路径无累加误差，误差仅来自升精度与输出 cast 舍入；
     bf16→fp32 精确、max 结果为精确 bf16 值、fp32→bf16 RINT 回转精确 → 期望 bitwise。

验证方式：
  1. golden 独立复算：从 input_*.bin 重算 max|x|（与 gen_data.py 落盘 golden 交叉校验后使用）
  2. bitwise 判定：输出 uint16 位型与 golden 位型逐位一致（严于容差，记录 bitwise 率）
  3. 容差兜底：非 bitwise 时按 BF16 混合容差判定（5e-3/5e-3）
  4. 锚定用例精确值：basic=2.5 / neg=3.5 / mixed=8.25 / zero=0.0 / scalar=3.5
"""

import os
import sys

import numpy as np

ATOL = 5e-3
RTOL = 5e-3

# (tag, 精确期望值 or None)
CASES = [
    ("basic", 2.5),  # 任务书锚定：[4] all_same(2.5)，p=INT_MAX，axes=[] → 2.5
    ("neg", 3.5),  # [-3.5,3.5,-2.0,2.0] → max|x| = 3.5（负值语义）
    ("mixed", 8.25),  # 混合幅值，最大幅值来自负值元素 -8.25 → 8.25
    ("zero", 0.0),  # 全零输入
    ("scalar", 3.5),  # 0 维标量（storage {1}）
    ("3d", None),  # [7,5,3] 随机 golden
    ("r8193", None),  # 17 chunks（二分尾部配对）
    ("r10000", None),  # 20 chunks（Max 跨 chunk 合并）
    ("r100k", None),  # 196 chunks（cacheCount=8 层边界）
]


def f32_to_bf16_bits(x):
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    rounded = (u.astype(np.uint64) + 0x7FFF + ((u >> 16) & 1).astype(np.uint64)) >> 16
    return rounded.astype(np.uint16)


def bf16_bits_to_f32(b):
    return (np.ascontiguousarray(b, dtype=np.uint32) << 16).view(np.float32)


def recompute_golden(x_u16):
    """独立复算 P_INF golden：fp32 域 max|x| → bf16 RINT（与 gen_data 同语义独立实现）。"""
    x32 = bf16_bits_to_f32(x_u16)
    return f32_to_bf16_bits(np.asarray(np.max(np.abs(x32)), dtype=np.float32))


def read_u16(path):
    arr = np.fromfile(path, dtype=np.uint16)
    if arr.size == 0:
        raise RuntimeError(f"empty file: {path}")
    return arr


def main():
    base = os.environ.get("PROBE_DATA_DIR", "./")
    in_dir = os.path.join(base, "input")
    out_dir = os.path.join(base, "output")
    gold_dir = os.path.join(base, "golden")

    all_ok = True
    bitwise_total = 0
    print(
        f"{'case':<10}{'actual':>14}{'golden':>14}{'bitwise':>9}{'abs_err':>12}  result"
    )
    print("-" * 72)
    for tag, expected_exact in CASES:
        in_path = os.path.join(in_dir, f"input_{tag}.bin")
        out_path = os.path.join(out_dir, f"output_{tag}.bin")
        gold_path = os.path.join(gold_dir, f"golden_{tag}.bin")

        x_u16 = read_u16(in_path)
        out_u16 = read_u16(out_path)

        # golden 独立复算 + gen_data 落盘 golden 交叉校验
        gold_re = recompute_golden(x_u16)
        gold_file = read_u16(gold_path)
        if not np.array_equal(gold_re, gold_file):
            print(
                f"[{tag}] FAILED: golden recompute {gold_re} != gen_data golden {gold_file}"
            )
            all_ok = False
            continue
        gold_u16 = gold_re

        actual = float(bf16_bits_to_f32(out_u16)[0])
        golden = float(bf16_bits_to_f32(gold_u16)[0])
        bitwise = bool(out_u16[0] == gold_u16[0])
        if bitwise:
            bitwise_total += 1

        err = abs(actual - golden)
        tol = ATOL + RTOL * abs(golden)
        tol_ok = err <= tol

        ok = tol_ok
        # 锚定用例精确值校验
        note = ""
        if expected_exact is not None and actual != expected_exact:
            ok = False
            note = f"(expect exact {expected_exact})"

        status = "PASS" if ok else "FAIL"
        if not ok:
            all_ok = False
        print(
            f"{tag:<10}{actual:>14.6f}{golden:>14.6f}{str(bitwise):>9}{err:>12.3e}  {status} {note}"
        )
        if not bitwise and ok:
            print(
                f"           (non-bitwise but within tolerance: bits 0x{out_u16[0]:04x} vs 0x{gold_u16[0]:04x})"
            )

    print("-" * 72)
    print(f"bitwise matched: {bitwise_total}/{len(CASES)}")

    if all_ok:
        print("=== ALL CASES PASS (BF16 atol=rtol=5e-3) ===")
        return 0
    print("=== SOME CASES FAILED ===")
    return 1


if __name__ == "__main__":
    sys.exit(main())
