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
gen_data.py — lp_norm_reduce P_INF × bf16 穿刺数据生成

case 矩阵（全部 p=INT_MAX=2147483647，axes=[] 全轴归约，bf16 原始 uint16 位型落盘）：
  basic   : [4] all_same(2.5)        → 期望 2.5（任务书锚定用例）
  neg     : [4] [-3.5,3.5,-2.0,2.0]  → 期望 3.5（负值不改变 max(abs) 语义）
  mixed   : [6] 混合幅值（最大幅值为负值元素 -8.25）→ 期望 8.25
  zero    : [4] 全零                  → 期望 0.0
  scalar  : [1] 3.5（0 维标量 storage {1}）→ 期望 3.5
  3d      : [7,5,3] 随机（非常规 shape，尾块非 32B 对齐 padding）
  r8193   : [8193] 随机（17 chunks：bisectionPos=16 + tail=1 二分尾部配对）
  r10000  : [10000] 随机（20 chunks：Max 跨 chunk 合并主体）
  r100k   : [100000] 随机（196 chunks：cacheCount=8 层边界）

golden 语义（spec.yaml math_semantics：p==INT_MAX → y = max|x|）：
  bf16 输入升 fp32（精确，bf16 为截断 fp32）→ fp32 域 max(|x|)（选择语义无累加误差）
  → cast 回 bf16（RINT，round-to-nearest-even）。
  max 结果必为输入中某元素的绝对值（精确 bf16 值）→ fp32→bf16 RINT 回转精确，期望 bitwise。
"""

import os

import numpy as np


def f32_to_bf16_bits(x: np.ndarray) -> np.ndarray:
    """fp32 → bf16 位型（RINT：round-to-nearest-even），返回 uint16 数组。"""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    # round-to-nearest-even：加 0x7FFF + 保留段最低位（lsb of kept part）
    rounded = (u.astype(np.uint64) + 0x7FFF + ((u >> 16) & 1).astype(np.uint64)) >> 16
    return rounded.astype(np.uint16)


def bf16_bits_to_f32(b: np.ndarray) -> np.ndarray:
    """bf16 位型 → fp32（精确：bf16 即 fp32 高 16 位）。"""
    shifted = np.ascontiguousarray(b, dtype=np.uint32) << 16
    return shifted.view(np.float32)


def golden_lp_norm_reduce_pinf_bf16(x_u16: np.ndarray) -> np.ndarray:
    """P_INF 分支 golden：fp32 域 max|x|，cast 回 bf16（RINT）。输出单元素 uint16。"""
    x32 = bf16_bits_to_f32(x_u16)
    y32 = np.max(np.abs(x32))  # 全轴归约（axes=[]）→ 标量
    return f32_to_bf16_bits(np.asarray(y32, dtype=np.float32))


def write_bin(path: str, arr: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arr.tofile(path)
    print(f"write {path} shape={arr.shape} dtype={arr.dtype} bytes={arr.nbytes}")


def gen_case(base: str, tag: str, x_f32: np.ndarray) -> np.ndarray:
    """fp32 输入 → bf16 输入落盘 + golden 落盘，返回 bf16 位型。"""
    x_u16 = f32_to_bf16_bits(x_f32)
    y_u16 = golden_lp_norm_reduce_pinf_bf16(x_u16)
    write_bin(os.path.join(base, "input", f"input_{tag}.bin"), x_u16)
    write_bin(os.path.join(base, "golden", f"golden_{tag}.bin"), y_u16)
    print(
        f"  [{tag}] golden = {float(bf16_bits_to_f32(y_u16)[0]):.6f} (bits 0x{int(y_u16[0]):04x})"
    )
    return x_u16


def main():
    base = os.environ.get("PROBE_DATA_DIR", "./")

    # case 1：[4] all_same(2.5)（任务书锚定用例，2.5 为 bf16 精确值）
    gen_case(base, "basic", np.full(4, 2.5, dtype=np.float32))

    # case 2：[4] 负值/正负对称（max(abs) 语义：负值与正值同幅 → 取该幅值）
    gen_case(base, "neg", np.asarray([-3.5, 3.5, -2.0, 2.0], dtype=np.float32))

    # case 3：[6] 混合幅值（最大幅值 8.25 由负值元素贡献 → 验证 max|x| 对符号不敏感）
    gen_case(
        base,
        "mixed",
        np.asarray([0.5, -8.25, 3.0, -1.0, 8.25, -0.125], dtype=np.float32),
    )

    # case 4：[4] 全零（zero_input 不变量）
    gen_case(base, "zero", np.zeros(4, dtype=np.float32))

    # case 5：0 维标量（storage shape {1}，EnsureNotScalar 先例）
    gen_case(base, "scalar", np.asarray([3.5], dtype=np.float32))

    # case 6：[7,5,3] 随机（固定 seed；正负混合，尾块 105 元素非 32B 对齐）
    rng = np.random.default_rng(20260904)
    gen_case(base, "3d", (rng.standard_normal((7, 5, 3)) * 1.5).astype(np.float32))

    # case 7：[8193] 随机（17 chunks：bisectionPos=16 + tail=1）
    rng = np.random.default_rng(950)
    gen_case(base, "r8193", (rng.standard_normal(8193) * 1.5).astype(np.float32))

    # case 8：[10000] 随机（20 chunks）
    rng = np.random.default_rng(951)
    gen_case(base, "r10000", (rng.standard_normal(10000) * 1.5).astype(np.float32))

    # case 9：[100000] 随机（196 chunks，cacheCount=8 层边界）
    rng = np.random.default_rng(952)
    gen_case(base, "r100k", (rng.standard_normal(100000) * 1.5).astype(np.float32))

    print("gen_data done")


if __name__ == "__main__":
    main()
