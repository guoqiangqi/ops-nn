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

"""golden.py CPU 自测——迭代二批次（新增分支×dtype 组合已知期望值断言）。

对应 ttk_kernel_lp_norm_reduce.csv 迭代二批次（189 启用行 + 4 禁用映射行）：
  - 分支矩阵 24 格（p∈{INT_MAX,INT_MIN,0,1,2,3,-1,4} × {fp16,fp32,bf16}）
    ×（(2,3)ax1 基线 / 全轴 0 维输出）已知期望值
  - keepdim 两态 / 负轴归一等价 / 首轴 / 重复 axes 去重（[-1,1] 与 [1,1]）
  - 空 Tensor 形态 ×3 dtype：b3 全空 sum→0、b6 归约维空→0、b8/b8c 非归约维空→空输出
    （含 sum 类各分支空输入→0 与 ±inf 空输出不报错，issue_20260904 决议 Option 2）
  - spec 锚定已知期望值：b2 0 维、b12-b17 分支精确值、e1-e5 极端输入
断言来源（已知期望值，非循环论证）：
  - docs/spec.yaml boundary_conditions / extreme_inputs machine_check 期望值
  - 手工数学期望（all_same 输入的解析解）
  - 输出 dtype 恒等于输入（C-MAN-001）/ 输出 shape reduce 规则（C-MAN-002）

用法: python3 golden_selftest_iter2.py
退出码: 0 全部通过 / 1 存在失败
"""

import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from golden import lp_norm_reduce_golden, P_POS_INF, P_NEG_INF  # noqa: E402

INT_MAX = P_POS_INF
INT_MIN = P_NEG_INF

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond), detail))
    mark = "PASS" if cond else "FAIL"
    print(f"[{mark}] {name}" + (f"  ({detail})" if detail and not cond else ""))


def expect_raise(name, fn):
    try:
        fn()
    except ValueError as e:
        RESULTS.append((name, True, str(e)))
        print(f"[PASS] {name}  (raised ValueError: {e})")
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"wrong exception {type(e).__name__}: {e}"))
        print(f"[FAIL] {name}  (wrong exception {type(e).__name__}: {e})")
    else:
        RESULTS.append((name, False, "no exception raised"))
        print(f"[FAIL] {name}  (no exception raised)")


# dtype 也可以是 None 表示跳过 bf16（ml_dtypes 缺失时降级）
try:
    from ml_dtypes import bfloat16 as BF16

    DTYPE_OBJS = [("fp16", np.float16), ("fp32", np.float32), ("bf16", BF16)]
except ImportError:
    BF16 = None
    DTYPE_OBJS = [("fp16", np.float16), ("fp32", np.float32)]
    print("[SKIP] bf16 断言（ml_dtypes 不可用）")

# (2,3) all_same(2.0) 的解析期望（FP16/BF16/FP32 均精确可表示）
#   ax=[1]（每行 3 元素）: pinf/pninf=2.0, p0=3.0, p1=6.0, p2=12.0, p3=24.0, pm1=1.5, p4=48.0
#   全轴（6 元素）:      pinf/pninf=2.0, p0=6.0, p1=12.0, p2=24.0, p3=48.0, pm1=3.0, p4=96.0
P_KEYS = ["pinf", "pninf", "p0", "p1", "p2", "p3", "pm1", "p4"]
P_VALS = {
    "pinf": INT_MAX,
    "pninf": INT_MIN,
    "p0": 0,
    "p1": 1,
    "p2": 2,
    "p3": 3,
    "pm1": -1,
    "p4": 4,
}
EXP_AX1 = {
    "pinf": 2.0,
    "pninf": 2.0,
    "p0": 3.0,
    "p1": 6.0,
    "p2": 12.0,
    "p3": 24.0,
    "pm1": 1.5,
    "p4": 48.0,
}
EXP_FULL = {
    "pinf": 2.0,
    "pninf": 2.0,
    "p0": 6.0,
    "p1": 12.0,
    "p2": 24.0,
    "p3": 48.0,
    "pm1": 3.0,
    "p4": 96.0,
}


def dname(dt):
    return {np.float16: "float16", np.float32: "float32"}.get(dt, "bfloat16")


def main():
    np.seterr(all="ignore")
    warnings.filterwarnings("ignore")

    # ============ A. 分支矩阵 24 格 × (2,3)ax1 基线（已知期望值 + dtype/shape 断言） ============
    for tag, dt in DTYPE_OBJS:
        for pk in P_KEYS:
            y = lp_norm_reduce_golden(np.full((2, 3), 2.0, dt), p=P_VALS[pk], axes=[1])
            check(
                f"I2-M_{tag}_{pk}_ax1",
                y.shape == (2,)
                and y.dtype == dt
                and np.array_equal(y, np.full((2,), EXP_AX1[pk], dt)),
                f"shape={y.shape} dtype={y.dtype} val={y}",
            )

    # ============ B. 分支矩阵 24 格 × 全轴（0 维输出） ============
    for tag, dt in DTYPE_OBJS:
        for pk in P_KEYS:
            y = lp_norm_reduce_golden(np.full((2, 3), 2.0, dt), p=P_VALS[pk], axes=[])
            check(
                f"I2-F_{tag}_{pk}_full",
                y.shape == () and y.dtype == dt and float(y) == EXP_FULL[pk],
                f"shape={y.shape} dtype={y.dtype} val={y}",
            )

    # ============ C. keepdim 两态（(2,3)ax1+kd → (2,1)；全轴+kd → (1,1)） ============
    for tag, dt in DTYPE_OBJS:
        y = lp_norm_reduce_golden(np.full((2, 3), 2.0, dt), p=2, axes=[1], keepdim=True)
        check(
            f"I2-K_{tag}_ax1_kd",
            y.shape == (2, 1) and np.array_equal(y, np.full((2, 1), 12.0, dt)),
            f"shape={y.shape} val={y}",
        )
        y = lp_norm_reduce_golden(
            np.full((2, 3), 2.0, dt), p=INT_MAX, axes=[], keepdim=True
        )
        check(
            f"I2-K_{tag}_full_kd_pinf",
            y.shape == (1, 1) and float(y) == 2.0,
            f"shape={y.shape} val={y}",
        )

    # ============ D. 负轴归一等价（axes=[-1] ≡ axes=[1]，全 24 格） ============
    for tag, dt in DTYPE_OBJS:
        for pk in P_KEYS:
            y_pos = lp_norm_reduce_golden(
                np.full((2, 3), 2.0, dt), p=P_VALS[pk], axes=[1]
            )
            y_neg = lp_norm_reduce_golden(
                np.full((2, 3), 2.0, dt), p=P_VALS[pk], axes=[-1]
            )
            check(
                f"I2-N_{tag}_{pk}_axneg",
                y_neg.shape == (2,) and y_neg.tobytes() == y_pos.tobytes(),
                f"[-1]{y_neg} vs [1]{y_pos}",
            )

    # ============ E. 首轴 [0]（ARA：(2,3)→(3,)）与 0 维输入 ============
    for tag, dt in DTYPE_OBJS:
        y = lp_norm_reduce_golden(np.full((2, 3), 2.0, dt), p=2, axes=[0])
        check(
            f"I2-A0_{tag}_ax0",
            y.shape == (3,) and np.array_equal(y, np.full((3,), 8.0, dt)),
            f"shape={y.shape} val={y}",
        )

    # ============ F. 重复 axes 去重（[-1,1] / [1,1] ≡ [1]，spec e5 期望 12.0） ============
    for tag, dt in DTYPE_OBJS:
        for ax_dup in ([-1, 1], [1, 1]):
            y = lp_norm_reduce_golden(np.full((2, 3), 2.0, dt), p=2, axes=ax_dup)
            check(
                f"I2-D_{tag}_dup{ax_dup}",
                y.shape == (2,) and np.array_equal(y, np.full((2,), 12.0, dt)),
                f"shape={y.shape} val={y}",
            )

    # ============ G. 空 Tensor 形态 ×3 dtype（b3/b6/b8/b8c + sum 类各分支） ============
    for tag, dt in DTYPE_OBJS:
        # b3: (0,4) 全空 × p=2 → 0（sum 单位元）
        y = lp_norm_reduce_golden(np.zeros((0, 4), dt), p=2, axes=[])
        check(
            f"I2-E_{tag}_b3_empty_full_p2",
            y.shape == () and y.dtype == dt and float(y) == 0.0,
            f"shape={y.shape} val={y}",
        )
        # sum 类各分支空输入 → 0（p0/p1/p3/p4/pm1；Empty pattern 填 0 语义）
        for pk in ("p0", "p1", "p3", "p4", "pm1"):
            y = lp_norm_reduce_golden(np.zeros((0, 4), dt), p=P_VALS[pk], axes=[])
            check(
                f"I2-E_{tag}_b3_empty_full_{pk}",
                y.shape == () and float(y) == 0.0,
                f"val={y}",
            )
        # b6: (2,0,3) 归约维空 × [1] × p=2 → 0
        y = lp_norm_reduce_golden(np.zeros((2, 0, 3), dt), p=2, axes=[1])
        check(
            f"I2-E_{tag}_b6_emptyred_p2",
            y.shape == (2, 3) and bool(np.all(y == 0.0)),
            f"shape={y.shape} val={y}",
        )
        # b8: (0,4) 非归约维空 × [-1] × p=2 → 输出空 Tensor
        y = lp_norm_reduce_golden(np.zeros((0, 4), dt), p=2, axes=[-1])
        check(
            f"I2-E_{tag}_b8_emptybatch_p2",
            y.shape == (0,) and y.dtype == dt,
            f"shape={y.shape}",
        )
        # b8c: 同 shape × ±inf → 输出空 Tensor 不报错（决议 Option 2）
        y1 = lp_norm_reduce_golden(np.zeros((0, 4), dt), p=INT_MAX, axes=[-1])
        y2 = lp_norm_reduce_golden(np.zeros((0, 4), dt), p=INT_MIN, axes=[-1])
        check(
            f"I2-E_{tag}_b8c_emptybatch_inf",
            y1.shape == (0,) and y2.shape == (0,),
            f"pinf shape={y1.shape} pninf shape={y2.shape}",
        )

    # ============ H. spec 锚定已知期望值 b12-b17 ×3 dtype ============
    # b12: pinf max|x|=2.5 / b13: pninf min|x|=2.5 / b14: p0 计数=4.0
    # b15: p1 Σ|x|=10.0 / b16: p3 Σ|x|³=16.0 / b17: pm1 Σ|x|^-1=2.0
    anchor_specs = [
        ("b12", INT_MAX, (4,), 2.5, 2.5),
        ("b13", INT_MIN, (4,), 2.5, 2.5),
        ("b14", 0, (4,), 1.5, 4.0),
        ("b15", 1, (4,), -2.5, 10.0),
        ("b16", 3, (2,), 2.0, 16.0),
        ("b17", -1, (4,), 2.0, 2.0),
    ]
    for tag, dt in DTYPE_OBJS:
        for bid, p, shape, fill, expect in anchor_specs:
            y = lp_norm_reduce_golden(np.full(shape, fill, dt), p=p, axes=[])
            check(
                f"I2-V_{tag}_{bid}",
                y.shape == () and y.dtype == dt and float(y) == expect,
                f"val={y} expect={expect}",
            )

    # ============ I. 极端输入 e1-e5 ×3 dtype ============
    for tag, dt in DTYPE_OBJS:
        # e1: NaN 传播（p=2 与 pinf）
        x_nan = np.array([1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0, 8.0], dt)
        y = lp_norm_reduce_golden(x_nan, p=2, axes=[])
        y2 = lp_norm_reduce_golden(x_nan, p=INT_MAX, axes=[])
        check(
            f"I2-X_{tag}_e1_nan",
            bool(np.isnan(y)) and bool(np.isnan(y2)),
            f"p2={y} pinf={y2}",
        )
        # e2: 全零 × p=2 → 0
        y = lp_norm_reduce_golden(np.zeros((8,), dt), p=2, axes=[])
        check(f"I2-X_{tag}_e2_allzero", float(y) == 0.0, f"val={y}")
        # e3: 负 p + 含 0 → +inf 不报错
        y = lp_norm_reduce_golden(np.zeros((4,), dt), p=-1, axes=[])
        check(
            f"I2-X_{tag}_e3_negp_zero",
            y.dtype == dt and float(y) == np.inf,
            f"dtype={y.dtype} val={y}",
        )
    # e4: fp16 上溢 60000 → +inf（仅 fp16）
    y = lp_norm_reduce_golden(np.full((4,), 60000.0, np.float16), p=2, axes=[])
    check(
        "I2-X_fp16_e4_overflow",
        y.dtype == np.float16 and float(y) == np.inf,
        f"dtype={y.dtype} val={y}",
    )
    # e5: 重复 axes [-1,1] 去重 → 12.0（已在 F 组全 dtype 覆盖，此处记录 spec 锚定编号）

    # ============ J. 0 维输入（b2）×3 dtype + 非 p2 分支 ============
    for tag, dt in DTYPE_OBJS:
        y = lp_norm_reduce_golden(np.array(3.0, dt), p=2, axes=[])
        check(
            f"I2-0d_{tag}_b2_p2",
            y.shape == () and y.dtype == dt and float(y) == 9.0,
            f"shape={y.shape} val={y}",
        )
        y = lp_norm_reduce_golden(np.array(3.0, dt), p=INT_MAX, axes=[])
        check(f"I2-0d_{tag}_pinf", y.shape == () and float(y) == 3.0, f"val={y}")
        y = lp_norm_reduce_golden(np.array(-3.0, dt), p=INT_MIN, axes=[])
        check(f"I2-0d_{tag}_pninf_abs", y.shape == () and float(y) == 3.0, f"val={y}")
        y = lp_norm_reduce_golden(np.array(2.0, dt), p=0, axes=[])
        check(f"I2-0d_{tag}_p0", y.shape == () and float(y) == 1.0, f"val={y}")

    # ============ K. 空×±inf 报错域（golden 防御性抛错，映射 L2 b4/b5/b7，TTK 侧禁用由 UT 看护） ============
    expect_raise(
        "I2-ERR_b4_empty_full_pinf",
        lambda: lp_norm_reduce_golden(np.zeros((0, 4), np.float32), p=INT_MAX),
    )
    expect_raise(
        "I2-ERR_b5_empty_full_pninf",
        lambda: lp_norm_reduce_golden(np.zeros((0, 4), np.float32), p=INT_MIN),
    )
    expect_raise(
        "I2-ERR_b7_emptyred_pinf",
        lambda: lp_norm_reduce_golden(
            np.zeros((2, 0, 3), np.float32), p=INT_MAX, axes=[1]
        ),
    )
    expect_raise(
        "I2-ERR_b7x_emptyred_pninf",
        lambda: lp_norm_reduce_golden(
            np.zeros((2, 0, 3), np.float32), p=INT_MIN, axes=[1]
        ),
    )

    # ============ 汇总 ============
    n_pass = sum(1 for _, ok, _ in RESULTS if ok)
    n_fail = len(RESULTS) - n_pass
    print("\n" + "=" * 72)
    print(
        f"lp_norm_reduce golden 迭代二批次自测汇总: PASS={n_pass} FAIL={n_fail} "
        f"TOTAL={len(RESULTS)}"
    )
    if n_fail:
        print("失败用例:")
        for name, ok, detail in RESULTS:
            if not ok:
                print(f"  - {name}: {detail}")
    print("=" * 72)
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
