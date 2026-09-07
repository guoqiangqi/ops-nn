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
生成 lp_norm_reduce P0 × bfloat16 × 全轴归约（p=0, axes=[]）穿刺的测试输入
（bf16 raw bin：uint16 little-endian 位型）。

用例对齐 op_host/lp_norm_reduce_probe.asc 的 main（全部 axes=空 → 全轴非零计数）：
  input_basic        [4]   [1.5,-2.5,3.0,4.0] 全非零     期望计数 4.0（任务书锚定）
  input_with_zero    [4]   [2,0,3,5] 含零元素            期望计数 3.0（任务书锚定）
  input_zero_all     [4]   全零                          期望计数 0.0
  input_scalar       [1]   0 维标量 3.5（storage {1}）    期望计数 1.0
  input_single_zero  [1]   单零元素                       期望计数 0.0
  input_edge         [8]   IEEE 边界值位型                期望计数 5.0
  input_3d           [7,5,3] 63 非零 / 42 零              期望计数 63.0
  input_count256     [300] 256 非零                       期望计数 256.0（bf16 精确整数上界 2^8）
  input_big_r        [10000] 200 非零                     期望计数 200.0（20 chunks 分载）
  input_r8193        [8193] 250 非零                      期望计数 250.0（17 chunks 二分尾部）

bf16 编码：fp32 → bf16 采用 RNE（round-to-nearest-even）；
IEEE 边界值（±0.0/denormal/NaN/±inf）以显式位型构造。
"""

import os

import numpy as np


def fp32_to_bf16_bits(a: np.ndarray) -> np.ndarray:
    """fp32 数组 → bf16 位型（uint16），RNE 舍入（含 inf/NaN 保形）。"""
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32).astype(np.uint64)
    lsb = (u >> 16) & 1
    rounded = u + 0x7FFF + lsb  # RNE：恰好半 ULP 时向偶舍入
    return ((rounded & 0xFFFF0000) >> 16).astype(np.uint16)


def main() -> None:
    out_dir = os.environ.get("PROBE_DATA_DIR", "./input")
    os.makedirs(out_dir, exist_ok=True)

    rng = np.random.default_rng(20260904)

    def nonzero_values(n: int) -> np.ndarray:
        """n 个非零 fp32 值（幅值 ≥ 0.5，RNE 转 bf16 后必为非零正规数）。"""
        signs = rng.choice([-1.0, 1.0], size=n)
        return (signs * rng.uniform(0.5, 4.0, size=n)).astype(np.float32)

    def with_exact_nonzeros(total: int, nonzero: int) -> np.ndarray:
        """total 元素中精确 nonzero 个非零（其余为 0），位置由固定 seed 决定。"""
        arr = np.zeros(total, dtype=np.float32)
        idx = rng.choice(total, size=nonzero, replace=False)
        arr[idx] = nonzero_values(nonzero)
        return arr

    cases = {
        # (文件名, bf16 位型数组)
        "input_basic": fp32_to_bf16_bits(
            np.array([1.5, -2.5, 3.0, 4.0], dtype=np.float32)
        ),
        "input_with_zero": fp32_to_bf16_bits(
            np.array([2.0, 0.0, 3.0, 5.0], dtype=np.float32)
        ),
        "input_zero_all": fp32_to_bf16_bits(np.zeros((4,), dtype=np.float32)),
        "input_scalar": fp32_to_bf16_bits(np.array([3.5], dtype=np.float32)),
        "input_single_zero": fp32_to_bf16_bits(np.array([0.0], dtype=np.float32)),
        # IEEE 边界值位型：-0.0 / 最小 denormal / qNaN / +inf / -inf / 2.0 / -0.0 / 0.0
        # 期望计数 5（denorm/NaN/+inf/-inf/2.0 非零；-0.0 与 0.0 计 0）
        "input_edge": np.array(
            [0x8000, 0x0001, 0x7FC0, 0x7F80, 0xFF80, 0x4000, 0x8000, 0x0000],
            dtype=np.uint16,
        ),
        "input_3d": fp32_to_bf16_bits(with_exact_nonzeros(7 * 5 * 3, 63)),
        "input_count256": fp32_to_bf16_bits(with_exact_nonzeros(300, 256)),
        "input_big_r": fp32_to_bf16_bits(with_exact_nonzeros(10000, 200)),
        "input_r8193": fp32_to_bf16_bits(with_exact_nonzeros(8193, 250)),
    }

    for name, bits in cases.items():
        path = os.path.join(out_dir, name + ".bin")
        bits.tofile(path)
        # 自检：bf16 位型解码回 fp32 后的非零计数（golden 口径）
        decoded = (bits.astype(np.uint32) << 16).view(np.float32)
        print(
            f"{name}: numel={bits.size} bytes={bits.nbytes} nonzero_count={int(np.count_nonzero(decoded))} -> {path}"
        )


if __name__ == "__main__":
    main()
