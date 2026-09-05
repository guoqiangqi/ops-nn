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
lp_norm_reduce P_OTHER 分支 golden（numpy 独立实现 Σ|x|^p，spec.yaml math_semantics.formula 切片）。

golden 实现与算子解耦：
  输入 bf16 raw bin（uint16 LE）→ f32（精确，bf16 ⊂ fp32）→ fp64 域 Σ|x|^p →
  bf16 RNE 舍入（与 NPU 侧 fp32 累加 + CAST_RINT 回 bf16 的语义对齐，差异由容差吸收）。

负 p 语义：|x|=0 → 0^p = +inf（0 的负幂，DESIGN.md §1.3 语义边界，不报错）；
正 p 语义：0^p = 0。
"""

import sys

import numpy as np


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """bfloat16 位模式（uint16）→ float32（无损）。0-d 兼容：统一 atleast_1d 再 view。"""
    return (np.atleast_1d(np.asarray(u16)).astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """float32 → bfloat16 位模式（uint16），round-to-nearest-even。"""
    u = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    rounded = (u.astype(np.uint64) + 0x7FFF + ((u >> 16) & 1)) >> 16
    return rounded.astype(np.uint16)


def golden_pother_bf16(input_path: str, p: float) -> np.uint16:
    arr = bf16_u16_to_f32(np.fromfile(input_path, dtype=np.uint16))
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.abs(arr.astype(np.float64)) ** p  # 0^负幂 → inf（语义正确）
    acc = np.sum(terms, dtype=np.float64)
    return f32_to_bf16_u16(np.float32(acc))[()]


def main() -> None:
    if len(sys.argv) != 4:
        print("usage: golden.py <input.bin> <p> <output.bin>")
        sys.exit(2)
    p = float(sys.argv[2])
    res = golden_pother_bf16(sys.argv[1], p)
    np.asarray(res, dtype=np.uint16).tofile(sys.argv[3])
    f32 = float(bf16_u16_to_f32(res)[0])
    print(f"golden Σ|x|^{p:g} (bf16) = {f32}")


if __name__ == "__main__":
    main()
