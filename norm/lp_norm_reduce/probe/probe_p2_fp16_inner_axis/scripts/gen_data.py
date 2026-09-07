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
gen_data.py — lp_norm_reduce P2 × fp16 穿刺数据生成

case_axis_neg / case_axis_pos : x.shape = [2, 3], fp16, p=2, axes=[-1]（与 axes=[1] 共用同一份输入）
case_r100                     : x.shape = [4, 100], fp16, p=2, axes=[-1]

golden 语义（spec.yaml math_semantics + REQUIREMENTS §8.1.9 精度机制）:
  y = Σ_axis x² ，fp16 输入先升 fp32 计算累加（模拟 kernel Cast fp32 域平方累加），
  最终 cast 回 fp16（numpy astype(float16) 为 round-to-nearest-even，与 RINT 一致）。
"""

import os

import numpy as np


def golden_lp_norm_reduce_p2_fp16(x: np.ndarray, axes) -> np.ndarray:
    """P2 分支 golden：fp16 输入升 fp32 平方求和，再 cast 回 fp16。"""
    x32 = x.astype(np.float32)  # 升精度（kernel: Cast<half→float>）
    sq = x32 * x32  # P2: Mul(x, x)，fp32 域
    ax = tuple(a % x.ndim for a in axes) if len(axes) != 0 else None
    y32 = np.sum(sq, axis=ax, keepdims=False).astype(np.float32)  # fp32 域 ReduceSum
    return y32.astype(np.float16)  # cast 回 fp16（RINT，round-to-nearest-even）


def write_bin(path: str, arr: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arr.tofile(path)
    print(f"write {path} shape={arr.shape} dtype={arr.dtype} bytes={arr.nbytes}")


def make_input(shape, seed):
    """固定 seed 随机 + 覆盖正负值与不同量级（含 <1 与 >1 混合，充分检验累加精度）。"""
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal(shape) * 1.5).astype(np.float16)
    return x


def main():
    base = os.environ.get("PROBE_DATA_DIR", "./")

    # case 1/2：[2,3] fp16，axes=[-1] 与 axes=[1] 共用输入（负轴归一等价性验证）
    x1 = make_input((2, 3), seed=20260904)
    y1_neg = golden_lp_norm_reduce_p2_fp16(x1, [-1])
    y1_pos = golden_lp_norm_reduce_p2_fp16(x1, [1])
    assert y1_neg.shape == (2,), f"golden shape {y1_neg.shape} != (2,)"
    assert np.array_equal(y1_neg, y1_pos), (
        "golden: axes=[-1] must equal axes=[1] after normalization"
    )
    write_bin(os.path.join(base, "input", "input_axis_neg.bin"), x1)
    write_bin(os.path.join(base, "golden", "golden_axis_neg.bin"), y1_neg)

    # case 3：[4,100] fp16，axes=[-1]（R=100，尾块非 32B 对齐，覆盖 padding 路径）
    x2 = make_input((4, 100), seed=950)
    y2 = golden_lp_norm_reduce_p2_fp16(x2, [-1])
    assert y2.shape == (4,), f"golden shape {y2.shape} != (4,)"
    write_bin(os.path.join(base, "input", "input_r100.bin"), x2)
    write_bin(os.path.join(base, "golden", "golden_r100.bin"), y2)

    print("gen_data done")


if __name__ == "__main__":
    main()
