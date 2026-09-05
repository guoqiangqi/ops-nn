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
生成 lp_norm_reduce P_OTHER × bfloat16 × 全轴归约穿刺的测试输入（bf16 raw bin = uint16 LE）。

bf16 转换：float32 → bfloat16（round-to-nearest-even 截断），bitwise 自包含实现
（numpy 无原生 bfloat16，ml_dtypes 不引入依赖）。

用例对齐 op_host/lp_norm_reduce_probe.asc 的 main：
  case_basic        [4]   all 2.0          p=-1 → 4×2^-1 = 2.0（任务书①锚定）
  case_zero_elem    [4]   [2,0,2,2]        p=-1 → +inf 不报错（任务书②，0 的负幂）
  case_p4_basic     [4]   all 2.0          p=4  → 4×16 = 64.0（任务书③锚定）
  case_neg_vals     [4]   all -2.0         p=-1 → Σ|−2|^-1 = 2.0（Abs 消负号）
  case_mixed_p4     [4]   [2,0,-3,1.5]     p=4  → 16+0+81+5.0625 = 102.0625（0^4=0）
  case_negp_random  [1000] 随机 [0.5,2.5]  p=-1 → golden 对比（远离 0，负 p 结果有限）
  case_p4_random    [1000] 随机 [0.5,2.5]  p=4  → golden 对比
  case_big_r_negp   [10000] 随机 [0.5,2.0] p=-1 → golden 对比（20 chunks 分载 + 二分累加）
  case_scalar_p4    []    标量 3.5         p=4  → 3.5^4 = 150.0625（0 维 storage {1}）
"""

import os

import numpy as np


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """float32 → bfloat16 位模式（uint16），round-to-nearest-even。

    inf/NaN 位模式由进位路径天然保持（0x7F800000 + 0x7FFF + lsb >> 16 = 0x7F80）。
    """
    u = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    rounded = (u.astype(np.uint64) + 0x7FFF + ((u >> 16) & 1)) >> 16
    return rounded.astype(np.uint16)


def main() -> None:
    out_dir = os.environ.get("PROBE_DATA_DIR", "./input")
    os.makedirs(out_dir, exist_ok=True)

    rng = np.random.default_rng(20260904)

    cases = {
        # (文件名, 生成函数)
        "input_basic": lambda: np.full((4,), 2.0, dtype=np.float32),
        "input_zero_elem": lambda: np.array([2.0, 0.0, 2.0, 2.0], dtype=np.float32),
        "input_p4_basic": lambda: np.full((4,), 2.0, dtype=np.float32),
        "input_neg_vals": lambda: np.full((4,), -2.0, dtype=np.float32),
        "input_mixed_p4": lambda: np.array([2.0, 0.0, -3.0, 1.5], dtype=np.float32),
        "input_negp_random": lambda: rng.uniform(0.5, 2.5, size=1000).astype(
            np.float32
        ),
        "input_p4_random": lambda: rng.uniform(0.5, 2.5, size=1000).astype(np.float32),
        "input_big_r_negp": lambda: rng.uniform(0.5, 2.0, size=10000).astype(
            np.float32
        ),
        "input_scalar_p4": lambda: np.float32(3.5),
    }

    for name, gen in cases.items():
        arr = np.asarray(gen(), dtype=np.float32)
        u16 = f32_to_bf16_u16(arr)
        path = os.path.join(out_dir, name + ".bin")
        u16.tofile(path)
        print(
            f"{name}: numel={u16.size} bytes={u16.nbytes} "
            f"first_vals={np.asarray(arr.flat[:4])} -> {path}"
        )


if __name__ == "__main__":
    main()
