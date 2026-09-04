#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software and you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You may refer to the License for details on how to use this file.
# You shall not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------
"""golden.py CPU 自测（迭代一开发期自测证据，保留机器输出）。

断言来源（已知期望值，非循环论证）:
- docs/spec.yaml boundary_conditions / extreme_inputs 各 case 的 machine_check 期望值
  （注释标注 spec case 编号 b1~b17 / e1~e5）
- 任务指定用例（如 [2,3] all_same(2.0) p=2 -> 24.0、p=0 计数、负 p 含 0 -> inf 等）
- 输出 dtype 恒等于输入（C-MAN-001）/ 输出 shape reduce 规则（C-MAN-002）

可选项: 有限 p 分支与 torch.linalg.vector_norm(x, ord=p)**p 交叉对拍
（spec reference_oracle；p=0/±inf/重复 axes 三类不以 torch 为 oracle，
TEST.md §9 关键约束 2 —— torch 对重复 dim 抛 RuntimeError，此处只拍非重复轴）。

用法:
    python3 golden_selftest.py            # 全量（torch 可用时含 oracle 交叉对拍）
    python3 golden_selftest.py --no-torch # 跳过 torch 对拍
退出码: 0 全部通过 / 1 存在失败
"""

import sys
import os
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from golden import lp_norm_reduce_golden, P_POS_INF, P_NEG_INF  # noqa: E402

INT_MAX = P_POS_INF
INT_MIN = P_NEG_INF

RESULTS = []  # (name, ok, detail)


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


def all_same(shape, value, dtype=np.float32):
    return np.full(shape, value, dtype=dtype)


def main():
    np.seterr(all="ignore")
    warnings.filterwarnings("ignore")

    # ================= P2 基础（正常 shape / axes 语义） =================
    # 任务指定: [2,3] all_same(2.0) p=2 -> 24.0（6 元素 × 2.0²）
    y = lp_norm_reduce_golden(all_same((2, 3), 2.0))
    check(
        "S01_p2_full_2d_fp32",
        y.shape == () and y.dtype == np.float32 and float(y) == 24.0,
        f"got shape={y.shape} dtype={y.dtype} val={y}",
    )

    y16 = lp_norm_reduce_golden(all_same((2, 3), 2.0, np.float16))
    check(
        "S02_p2_full_2d_fp16_dtype",
        y16.shape == () and y16.dtype == np.float16 and float(y16) == 24.0,
        f"got dtype={y16.dtype} val={y16}",
    )  # C-MAN-001

    y = lp_norm_reduce_golden(all_same((2, 3), 2.0), axes=[1])  # 内层轴 [1]
    check(
        "S03_p2_ax1_2d",
        y.shape == (2,) and np.array_equal(y, np.array([12.0, 12.0])),
        f"got shape={y.shape} val={y}",
    )

    y_neg = lp_norm_reduce_golden(all_same((2, 3), 2.0), axes=[-1])  # spec b9: 负轴归一
    check(
        "S04_p2_axneg_eq_ax1_b9",
        y_neg.shape == (2,) and np.array_equal(y_neg, y),
        f"axes=[-1]{y_neg} vs axes=[1]{y}",
    )

    x23 = np.array([[1.0, -2.0, 3.0], [-4.0, 5.0, -6.0]], dtype=np.float32)
    y_ref = np.sum(x23.astype(np.float32) ** 2, axis=1)
    y_kd = lp_norm_reduce_golden(x23, axes=[1], keepdim=True)  # spec b10: keepdim
    check(
        "S05_p2_ax1_keepdim_b10",
        y_kd.shape == (2, 1) and np.array_equal(y_kd.reshape(-1), y_ref),
        f"got shape={y_kd.shape} val={y_kd.reshape(-1)} ref={y_ref}",
    )

    y = lp_norm_reduce_golden(
        all_same((2, 3), 2.0), axes=[], keepdim=True
    )  # 全轴 keepdim
    check(
        "S06_p2_full_keepdim",
        y.shape == (1, 1) and float(y) == 24.0,
        f"got shape={y.shape} val={y}",
    )

    y = lp_norm_reduce_golden(all_same((2, 2, 2), 2.0), axes=[0, 1])  # 多轴
    check(
        "S07_p2_3d_ax01",
        y.shape == (2,) and np.array_equal(y, np.array([16.0, 16.0])),
        f"got shape={y.shape} val={y}",
    )

    y = lp_norm_reduce_golden(np.array(3.0, dtype=np.float32))  # spec b2: 0 维输入全轴
    check(
        "S08_p2_0d_scalar_b2",
        y.shape == () and float(y) == 9.0,
        f"got shape={y.shape} val={y}",
    )

    # epsilon 不敏感性（reduce 段红线: 不参与计算）
    base = lp_norm_reduce_golden(x23, axes=[1], epsilon=1e-12)
    same = all(
        np.array_equal(base, lp_norm_reduce_golden(x23, axes=[1], epsilon=e))
        for e in (0.0, 1e-7, 1.0)
    )
    check("S09_epsilon_insensitive", same, "epsilon 变体输出应与默认完全一致")

    # ================= 7 分支语义（spec b12~b17） =================
    y = lp_norm_reduce_golden(
        all_same((4,), 2.5), p=INT_MAX
    )  # spec b12: +inf -> max|x|
    check("S10a_pinf_b12", y.shape == () and float(y) == 2.5, f"val={y}")
    y = lp_norm_reduce_golden(all_same((4,), 2.5, np.float16), p=INT_MAX)
    check(
        "S10b_pinf_fp16_dtype",
        y.dtype == np.float16 and float(y) == 2.5,
        f"dtype={y.dtype} val={y}",
    )
    y = lp_norm_reduce_golden(np.array([-3.0, 1.0, 2.0], np.float32), p=INT_MAX)
    check("S10c_pinf_mixed", float(y) == 3.0, f"val={y}")

    y = lp_norm_reduce_golden(
        all_same((4,), 2.5), p=INT_MIN
    )  # spec b13: -inf -> min|x|
    check("S11a_pninf_b13", float(y) == 2.5, f"val={y}")
    y = lp_norm_reduce_golden(np.array([-3.0, 1.0, 2.0], np.float32), p=INT_MIN)
    check("S11b_pninf_mixed", float(y) == 1.0, f"val={y}")

    y = lp_norm_reduce_golden(all_same((4,), 1.5), p=0)  # spec b14: p=0 非零计数=4
    check("S12a_p0_b14", y.dtype == np.float32 and float(y) == 4.0, f"val={y}")
    y = lp_norm_reduce_golden(np.array([1.5, 0.0, 2.5, 0.0], np.float32), p=0)
    check("S12b_p0_mixed_count", float(y) == 2.0, f"val={y}")
    y = lp_norm_reduce_golden(
        np.zeros((4,), np.float16), p=0
    )  # 全零 -> 计数 0（0^0 记 0）
    check("S12c_p0_allzero", y.dtype == np.float16 and float(y) == 0.0, f"val={y}")

    y = lp_norm_reduce_golden(all_same((4,), -2.5), p=1)  # spec b15: Σ|x| = 10.0
    check("S13_p1_abs_sum_b15", float(y) == 10.0, f"val={y}")

    y = lp_norm_reduce_golden(all_same((2,), 2.0), p=3)  # spec b16: Σ|x|³ = 16.0
    check("S14_p3_cube_sum_b16", float(y) == 16.0, f"val={y}")

    y = lp_norm_reduce_golden(all_same((2,), 2.0), p=4)  # P_OTHER 正数代表值
    check("S15_p4_pother", float(y) == 32.0, f"val={y}")

    y = lp_norm_reduce_golden(all_same((4,), 2.0), p=-1)  # spec b17: 4×2^-1 = 2.0
    check("S16a_negp_b17", float(y) == 2.0, f"val={y}")
    y = lp_norm_reduce_golden(all_same((4,), 2.0), p=-2)
    check("S16b_negp_m2", float(y) == 1.0, f"val={y}")
    y = lp_norm_reduce_golden(np.array([2.0, 4.0], np.float32), p=-1)
    check("S17_negp_mixed", abs(float(y) - 0.75) < 1e-6, f"val={y}")

    # ================= axes 语义（重复/域外） =================
    y = lp_norm_reduce_golden(
        all_same((2, 3), 2.0), axes=[-1, 1]
    )  # spec e5: 去重 -> 12.0
    check(
        "S19a_dup_axes_e5",
        y.shape == (2,) and np.array_equal(y, np.array([12.0, 12.0])),
        f"shape={y.shape} val={y}",
    )
    y = lp_norm_reduce_golden(all_same((2, 3), 2.0), axes=[1, 1])  # 字面重复同语义
    check(
        "S19b_dup_axes_literal",
        y.shape == (2,) and np.array_equal(y, np.array([12.0, 12.0])),
        f"shape={y.shape} val={y}",
    )

    expect_raise(
        "S20a_axes_out_of_domain_high",
        lambda: lp_norm_reduce_golden(all_same((2, 3), 2.0), axes=[2]),
    )
    expect_raise(
        "S20b_axes_out_of_domain_low",
        lambda: lp_norm_reduce_golden(all_same((2, 3), 2.0), axes=[-3]),
    )
    expect_raise(
        "S21_axes_on_0d_invalid", lambda: lp_norm_reduce_golden(np.array(3.0), axes=[0])
    )

    # ================= 空输入边界（spec b3~b8c，决议 Option 2 口径） =================
    y = lp_norm_reduce_golden(np.zeros((0, 4), np.float32))  # spec b3: 全空+p=2 -> 0
    check(
        "S22_empty_full_p2_b3",
        y.shape == () and float(y) == 0.0,
        f"shape={y.shape} val={y}",
    )
    expect_raise(
        "S23_empty_full_pinf_b4",
        lambda: lp_norm_reduce_golden(np.zeros((0, 4), np.float32), p=INT_MAX),
    )
    expect_raise(
        "S24_empty_full_pninf_b5",
        lambda: lp_norm_reduce_golden(np.zeros((0, 4), np.float32), p=INT_MIN),
    )

    y = lp_norm_reduce_golden(
        np.zeros((2, 0, 3), np.float32), axes=[1]
    )  # spec b6: 归约维长 0 -> 0
    check(
        "S25_emptyred_p2_b6",
        y.shape == (2, 3) and bool(np.all(y == 0.0)),
        f"shape={y.shape} val={y}",
    )
    expect_raise(
        "S26_emptyred_pinf_b7",
        lambda: lp_norm_reduce_golden(
            np.zeros((2, 0, 3), np.float32), axes=[1], p=INT_MAX
        ),
    )

    y = lp_norm_reduce_golden(
        np.zeros((0, 4), np.float32), axes=[-1]
    )  # spec b8: 非归约维空
    check("S27_emptybatch_axneg_b8", y.shape == (0,), f"shape={y.shape}")
    y = lp_norm_reduce_golden(np.zeros((0, 4), np.float32), axes=[-1], p=INT_MAX)  # b8c
    check("S28a_emptybatch_axneg_pinf_b8c", y.shape == (0,), f"shape={y.shape}")
    y = lp_norm_reduce_golden(np.zeros((0, 4), np.float32), axes=[-1], p=INT_MIN)  # b8c
    check("S28b_emptybatch_axneg_pninf_b8c", y.shape == (0,), f"shape={y.shape}")

    # ================= 极端输入（spec e1~e5 / vinf） =================
    x_nan = np.array([1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0, 8.0], np.float32)
    y = lp_norm_reduce_golden(x_nan)  # spec e1: NaN 传播
    check("S29a_nan_propagate_e1", y.shape == () and bool(np.isnan(y)), f"val={y}")
    y = lp_norm_reduce_golden(x_nan, p=INT_MAX)
    check("S29b_nan_pinf", bool(np.isnan(y)), f"val={y}")

    y = lp_norm_reduce_golden(np.zeros((8,), np.float32))  # spec e2: 全零 p=2 -> 0
    check("S30_allzero_p2_e2", float(y) == 0.0, f"val={y}")

    y = lp_norm_reduce_golden(
        np.zeros((4,), np.float32), p=-1
    )  # spec e3: 负 p 含 0 -> +inf
    check("S31a_negp_zero_inf_e3", float(y) == np.inf, f"val={y}")
    y = lp_norm_reduce_golden(np.zeros((4,), np.float16), p=-1)
    check(
        "S31b_negp_zero_inf_fp16",
        y.dtype == np.float16 and float(y) == np.inf,
        f"dtype={y.dtype} val={y}",
    )

    y = lp_norm_reduce_golden(
        all_same((4,), 60000.0, np.float16)
    )  # spec e4: fp16 上溢 -> +inf
    check(
        "S32_fp16_overflow_e4",
        y.dtype == np.float16 and float(y) == np.inf,
        f"dtype={y.dtype} val={y}",
    )

    x_inf = np.array([np.inf, -np.inf], np.float32)  # vinf: 输入含 ±inf
    check("S33a_inf_input_p2", float(lp_norm_reduce_golden(x_inf)) == np.inf)
    check("S33b_inf_input_p1", float(lp_norm_reduce_golden(x_inf, p=1)) == np.inf)
    check(
        "S33c_inf_input_pinf", float(lp_norm_reduce_golden(x_inf, p=INT_MAX)) == np.inf
    )
    check(
        "S33d_inf_input_pninf", float(lp_norm_reduce_golden(x_inf, p=INT_MIN)) == np.inf
    )

    # ================= dtype 覆盖（bf16，ml_dtypes） =================
    try:
        from ml_dtypes import bfloat16 as bf16

        xb = np.full((4,), 2.0, dtype=bf16)
        y = lp_norm_reduce_golden(xb)  # 4 × 2² = 16.0
        check(
            "S34_bf16_roundtrip",
            "bfloat16" in str(y.dtype) and float(y) == 16.0,
            f"dtype={y.dtype} val={y}",
        )
        y = lp_norm_reduce_golden(xb, axes=[])  # 显式空 axes 同全轴
        check(
            "S34b_bf16_explicit_empty_axes",
            "bfloat16" in str(y.dtype) and float(y) == 16.0,
            f"dtype={y.dtype} val={y}",
        )
    except ImportError:
        print("[SKIP] S34_bf16_roundtrip (ml_dtypes 不可用)")

    # ================= 确定性（spec determinism: bitwise 可复现） =================
    rng = np.random.default_rng(42)
    x_det = rng.uniform(-100, 100, size=(2, 3)).astype(np.float16)
    y1 = lp_norm_reduce_golden(x_det, axes=[-1])
    y2 = lp_norm_reduce_golden(x_det, axes=[-1])
    check(
        "S35_determinism_bitwise",
        y1.tobytes() == y2.tobytes() and y1.dtype == np.float16,
    )

    # ================= torch oracle 交叉对拍（有限 p，非重复轴） =================
    if "--no-torch" not in sys.argv:
        try:
            import torch

            torch.manual_seed(42)
            n_checked = 0
            worst_rel = 0.0
            worst_case = ""
            for shape in [(4,), (2, 3), (2, 2, 2), (3, 7)]:
                for axes in [(), (1,), (-1,), (0, 1)]:
                    if axes and max(abs(a) for a in axes) >= len(shape):
                        continue
                    for kd in (False, True):
                        for p in (1, 2, 3, 4, -1, -2):
                            xt = (
                                torch.rand(shape, dtype=torch.float32) * 1.5 + 0.5
                            )  # 避开 0（负 p）
                            g = lp_norm_reduce_golden(
                                xt.numpy(),
                                p=p,
                                axes=list(axes) if axes else [],
                                keepdim=kd,
                            )
                            dim = list(axes) if axes else None
                            oracle = torch.linalg.vector_norm(
                                xt, ord=float(p), dim=dim, keepdim=kd
                            ) ** float(p)
                            # oracle 是 (Σ|x|^p)^(1/p) 再 ^p 的往返组合，自带 ~1e-7 量级
                            # 相对舍入噪声（绝对误差随 Σ 增大），故按相对误差判定
                            denom = np.maximum(np.abs(oracle.numpy()), 1e-30)
                            rel = float(
                                np.max(
                                    np.abs(
                                        g.astype(np.float64)
                                        - oracle.numpy().astype(np.float64)
                                    )
                                    / denom
                                )
                            )
                            if rel > worst_rel:
                                worst_rel, worst_case = (
                                    rel,
                                    f"shape={shape} axes={axes} kd={kd} p={p}",
                                )
                            n_checked += 1
            check(
                "S36_torch_oracle_finite_p",
                worst_rel < 1e-5,
                f"{n_checked} 组合对拍 worst_rel_err={worst_rel:.3e} @ {worst_case} (阈值 1e-5)",
            )
        except ImportError:
            print("[SKIP] S36_torch_oracle (torch 不可用)")
    else:
        print("[SKIP] S36_torch_oracle (--no-torch)")

    # ================= 汇总 =================
    n_pass = sum(1 for _, ok, _ in RESULTS if ok)
    n_fail = len(RESULTS) - n_pass
    print("\n" + "=" * 72)
    print(
        f"lp_norm_reduce golden 自测汇总: PASS={n_pass} FAIL={n_fail} TOTAL={len(RESULTS)}"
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
