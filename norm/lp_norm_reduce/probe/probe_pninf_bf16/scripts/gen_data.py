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
生成 lp_norm_reduce P_NINF × bfloat16 穿刺的测试输入（bf16 位模式 raw bin，uint16 little-endian）。

用例对齐 op_host/lp_norm_reduce_probe.asc 的 main：
  case_basic   [4]    all_same(2.5)              期望 min|x| = 2.5（任务书锚定①）
  case_neg     [2,2]  [-3.0, 1.5, -0.5, 2.0]     期望 min|x| = 0.5（min 取自负数元素）
  case_zero    [4]    [0.0, -2.0, 3.5, -0.0]     期望 min|x| = 0.0（含零元素）
  case_3d      [7,5,3] 随机                       golden 由 verify_result.py 从 bf16 位独立计算
  case_big_r   [10000] 随机                       20 chunks（R 分载 + UpdateCache Min 合并）
  case_r8193   [8193] 随机                        17 chunks（bisectionPos=16 + tail=1 尾部配对）
  case_r100k   [100000] 随机                      196 chunks（cacheCount=8 层边界）
  case_scalar  []     0 维标量 -3.5               期望 min|x| = 3.5（storage shape {1}）

fp32 → bf16 转换为 RNE 舍入（与 kernel 输出侧 CAST_RINT 语义一致）；golden 一律从
存盘的 bf16 位反算（fp32 视图 abs → min），不依赖舍入方向的正确性。
"""

import os

import numpy as np


def f32_to_bf16_bits(arr: np.ndarray) -> np.ndarray:
    """fp32 → bf16 位模式（RNE 舍入到 bf16 网格）。"""
    u = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    lsb = (u >> 16) & np.uint32(1)
    rounded = u + np.uint32(0x7FFF) + lsb  # round-to-nearest-even
    return (rounded >> 16).astype(np.uint16)


def main() -> None:
    out_dir = os.environ.get("PROBE_DATA_DIR", "./input")
    os.makedirs(out_dir, exist_ok=True)

    rng = np.random.default_rng(20260905)

    cases = {
        # (文件名, shape, 生成函数)
        "input_basic": ((4,), lambda: np.full((4,), 2.5, dtype=np.float32)),
        "input_neg": (
            (2, 2),
            lambda: np.array([[-3.0, 1.5], [-0.5, 2.0]], dtype=np.float32),
        ),
        "input_zero": (
            (4,),
            lambda: np.array([0.0, -2.0, 3.5, -0.0], dtype=np.float32),
        ),
        "input_3d": (
            (7, 5, 3),
            lambda: rng.uniform(-2.0, 2.0, size=(7, 5, 3)).astype(np.float32),
        ),
        "input_big_r": (
            (10000,),
            lambda: rng.uniform(-3.0, 3.0, size=10000).astype(np.float32),
        ),
        "input_r8193": (
            (8193,),
            lambda: rng.uniform(-2.0, 2.0, size=8193).astype(np.float32),
        ),
        "input_r100k": (
            (100000,),
            lambda: rng.uniform(-1.0, 1.0, size=100000).astype(np.float32),
        ),
        "input_scalar": ((), lambda: np.float32(-3.5)),
    }

    for name, (shape, gen) in cases.items():
        arr = np.asarray(gen(), dtype=np.float32).reshape(shape)
        bits = f32_to_bf16_bits(arr)
        path = os.path.join(out_dir, name + ".bin")
        bits.tofile(path)
        # golden 反算预览（从存盘 bf16 位独立计算，与 verify_result.py 同口径）
        f32 = (bits.astype(np.uint32) << 16).view(np.float32)
        expect = float(np.min(np.abs(f32)))
        print(
            f"{name}: shape={shape} numel={bits.size} bytes={bits.nbytes} "
            f"golden_min_abs(bf16→f32)={expect!r} -> {path}"
        )


if __name__ == "__main__":
    main()
