#!/usr/bin/env python3
# -*- coding: utf-8 -*-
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
lp_norm_reduce P0 × bfloat16 × 全轴归约（p=0, axes=[]）穿刺精度验证。

判定口径（PLAN.md 迭代二穿刺1 / REQUIREMENTS §4.6 / DESIGN.md §10）：
  P0 非零计数输出为精确非负整数，逐位一致（bitwise）——
  NPU 输出 bf16 位型 == 期望计数（fp32 整数 → bf16 RNE）位型。
  全部用例计数 ≤ 256 = 2^8，均在 bf16 精确整数表示域内（7 bit 尾数 + 隐含 1），
  故"精确非负整数"与"RINT cast 后位型"在本用例集内等价、可 bitwise 断言。

golden 口径（numpy 独立实现，非算子复算）：
  bf16 位型 → fp32（高位拼接，无损）→ count_nonzero（IEEE 语义：-0.0 计 0、
  denormal/NaN/±inf 计 1）；每个用例另有生成期锚定值双重校验。
"""

import os
import sys

import numpy as np

# (case, 生成期锚定期望计数；None 表示仅按输入独立计算——本穿刺全部有锚定)
CASES = [
    ("basic", 4),  # 任务书锚定：[4] 全非零 → 4.0
    ("with_zero", 3),  # 任务书锚定：[2,0,3,5] → 3.0
    ("zero_all", 0),  # 全零 → 0.0
    ("scalar", 1),  # 0 维标量 3.5 → 1.0
    ("single_zero", 0),  # [1] 单零 → 0.0
    ("edge", 5),  # [-0.0,denorm,NaN,+inf,-inf,2.0,-0.0,0.0] → 5.0
    ("3d", 63),  # [7,5,3] 63 非零
    ("count256", 256),  # [300] 256 非零（bf16 精确整数上界 2^8）
    ("big_r", 200),  # [10000] 200 非零（20 chunks 分载）
    ("r8193", 250),  # [8193] 250 非零（17 chunks 二分尾部配对）
]


def bf16_bits_to_fp32(bits: np.ndarray) -> np.ndarray:
    """bf16 位型（uint16）→ fp32（高 16 位拼接，无损解码）。"""
    return (bits.astype(np.uint32) << 16).view(np.float32)


def fp32_to_bf16_bits(a: np.ndarray) -> np.ndarray:
    """fp32 → bf16 位型（uint16），RNE 舍入（与 kernel Cast RINT 口径一致）。"""
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32).astype(np.uint64)
    lsb = (u >> 16) & 1
    rounded = u + 0x7FFF + lsb
    return ((rounded & 0xFFFF0000) >> 16).astype(np.uint16)


def main() -> None:
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "./"
    out_dir = os.path.join(data_dir, "output")
    in_dir = os.path.join(data_dir, "input")

    all_ok = True
    print(
        f"{'case':<12}{'actual':>10}{'golden':>10}  {'actual_bits':>12}{'expect_bits':>12}  result"
    )
    for case_key, anchor in CASES:
        out_path = os.path.join(out_dir, f"output_{case_key}.bin")
        in_path = os.path.join(in_dir, f"input_{case_key}.bin")
        if not os.path.exists(out_path):
            print(
                f"{case_key:<12}{'-':>10}{'-':>10}  {'-':>12}{'-':>12}  MISSING: {out_path}"
            )
            all_ok = False
            continue

        out_bits = np.fromfile(out_path, dtype=np.uint16)
        actual = float(bf16_bits_to_fp32(out_bits)[0])

        # golden：输入独立计数（numpy，IEEE 语义）
        in_bits = np.fromfile(in_path, dtype=np.uint16)
        golden = int(np.count_nonzero(bf16_bits_to_fp32(in_bits)))
        # 生成期锚定双重校验（锚定值与独立计数不一致 = 数据生成缺陷，直接判失败）
        if anchor is not None and golden != anchor:
            print(
                f"{case_key:<12}{actual:>10.1f}{golden:>10}  {'0x%04X' % out_bits[0]:>12}{'-':>12}"
                f"  FAIL (anchor {anchor} != counted {golden})"
            )
            all_ok = False
            continue

        # 期望位型：fp32 整数计数 → bf16 RNE（计数 ≤ 256 均精确表示，无舍入差）
        expect_bits = int(fp32_to_bf16_bits(np.array([golden], dtype=np.float32))[0])
        bitwise_ok = int(out_bits[0]) == expect_bits
        # 数值冗余校验：actual 应为精确非负整数且等于 golden
        value_ok = (
            actual == float(golden) and actual >= 0.0 and float(actual).is_integer()
        )
        ok = bitwise_ok and value_ok
        status = "PASS" if ok else "FAIL"
        print(
            f"{case_key:<12}{actual:>10.1f}{golden:>10}  {'0x%04X' % out_bits[0]:>12}"
            f"{'0x%04X' % expect_bits:>12}  {status}"
        )
        all_ok = all_ok and ok

    if all_ok:
        print(f"\nALL {len(CASES)} CASES PASS (P0 非零计数 bitwise 一致)")
        sys.exit(0)
    print("\nSOME CASES FAILED")
    sys.exit(1)


if __name__ == "__main__":
    main()
