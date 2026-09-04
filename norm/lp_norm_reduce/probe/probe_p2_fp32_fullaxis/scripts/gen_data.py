#!/usr/bin/env python3
# -*- coding: utf-8 -*-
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
生成 lp_norm_reduce P2 × fp32 × 全轴归约穿刺的测试输入（np.float32 little-endian raw bin）。

用例对齐 op_host/lp_norm_reduce_probe.asc 的 main：
  case_basic   [2,3]  all_same(2.0)            期望 Σx² = 24.0（任务书锚定）
  case_3d      [7,5,3] 随机                     golden 由 golden.py 统一计算
  case_big_r   [10000] 随机                     覆盖 R 分载 chunk 循环
  case_4d      [2,3,4,5] 随机
  case_scalar  [] 0 维标量 3.5                  期望 12.25
  case_zero    [4] 全零                         期望 0.0
  case_neg     [2,2] [-3,3,-4,4]               期望 50.0
  case_r8193   [8193] 随机（17 chunks，二分尾部配对路径）
  case_r100k   [100000] 随机（196 chunks，cacheCount=8 层边界）
"""

import os

import numpy as np


def main() -> None:
    out_dir = os.environ.get("PROBE_DATA_DIR", "./input")
    os.makedirs(out_dir, exist_ok=True)

    rng = np.random.default_rng(20260904)

    cases = {
        # (文件名, shape, 生成函数)
        "input_basic": ((2, 3), lambda: np.full((2, 3), 2.0, dtype=np.float32)),
        "input_3d": (
            (7, 5, 3),
            lambda: rng.uniform(-2.0, 2.0, size=(7, 5, 3)).astype(np.float32),
        ),
        "input_big_r": (
            (10000,),
            lambda: rng.uniform(-3.0, 3.0, size=10000).astype(np.float32),
        ),
        "input_4d": (
            (2, 3, 4, 5),
            lambda: rng.uniform(-1.5, 1.5, size=(2, 3, 4, 5)).astype(np.float32),
        ),
        "input_scalar": ((), lambda: np.float32(3.5)),
        "input_zero": ((4,), lambda: np.zeros((4,), dtype=np.float32)),
        "input_neg": (
            (2, 2),
            lambda: np.array([[-3.0, 3.0], [-4.0, 4.0]], dtype=np.float32),
        ),
        # 分载边界补充：17 chunks（bisectionPos=16 + tail=1，覆盖二分尾部配对路径）
        "input_r8193": (
            (8193,),
            lambda: rng.uniform(-2.0, 2.0, size=8193).astype(np.float32),
        ),
        # cache 层边界：196 chunks（bisectionPos=128，cacheCount=8——ubFactorR=512 下
        # 单核 normal 路径 cache 顶层 7×2KB=14KB<16KB 的边界；再大 R 需 group 两阶段，超出本穿刺范围）
        "input_r100k": (
            (100000,),
            lambda: rng.uniform(-1.0, 1.0, size=100000).astype(np.float32),
        ),
    }

    for name, (shape, gen) in cases.items():
        arr = np.asarray(gen(), dtype=np.float32)
        path = os.path.join(out_dir, name + ".bin")
        arr.tofile(path)
        expect = float(np.sum(arr.astype(np.float64) ** 2))  # fp64 golden 锚定
        print(
            f"{name}: shape={arr.shape} numel={arr.size} bytes={arr.nbytes} "
            f"golden_sum_sq(fp64)={expect!r} -> {path}"
        )


if __name__ == "__main__":
    main()
