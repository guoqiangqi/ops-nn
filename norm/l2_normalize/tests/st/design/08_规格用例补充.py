#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
# l2_normalize 规格用例补充脚本（08）
# ============================================================================
# 职责：在 ascendc-st-design 流水线（03→07→L0/L1 脚本基线）产出之上，补充
#       spec.yaml 锁定的规格用例并完成最终装配：
#   1. 精度容差填充：按输出 dtype 填 precision_tolerances / absolute_precision
#      （spec numerical_tolerance.per_dtype：fp16 rtol=atol=2^-9/limit 0.1；
#        fp32 rtol=2^-10, atol=2^-16/limit 0.01；matched_ratio 0.99 为运行期配置）
#   2. 规格用例构造：
#      - boundary_conditions 11 条（bc1-6 正向 golden；bc7/8/9/11 负向 L2；
#        bc10 空 Tensor 属 pending_device_probe → 探测用例）
#      - extreme_inputs 4 条（全零/fp16 上溢 60000/subnormal/min-max 交替）
#      - pending_device_probes 8 项 → 探测用例（is_enabled=0，禁止 golden 断言）
#   3. TilingKey 定向矩阵（DESIGN §3.2 六模板：ELEWISE/AR_FULLLOAD/AR_SPLIT_D/
#      ARA_STRIDED/MULTI_SEG/EMPTY）
#   4. L2 异常用例（axis 越界/rank 越界/dtype 不支持）
#   5. 已知 rank 动态 shape（GEIR 模式）+ 确定性复跑用例
#   6. 分支路由推断（复刻 DESIGN §3.4 判定表，典型 UB 口径）→ remark 留痕 +
#      分支覆盖统计回填覆盖度报告
#   7. 汇总生成仓内 arch35 TTK 执行 CSV（tests/st/arch35/ttk_kernel_l2_normalize_st.csv）
#
# 红线（spec math_semantics.applicability）：
#   - 锁定 Golden 域外（NaN/±Inf/零分母/空 Tensor）只生成探测用例，
#     automatic_golden_generation: forbidden —— 本脚本对所有正/负向断言用例
#     均已校验位于锁定域内。
# ============================================================================
import ast
import json
import math
import os
import re

import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
TESTCASE_DIR = os.path.join(BASE, "..", "testcases")
# probe 探测用例不进黑盒分级口径（validator 只认 L0/L1/L2 CSV），单独目录
PROBE_DIR = os.path.join(BASE, "..", "probe_cases")
ARCH35_DIR = os.path.join(BASE, "..", "arch35")
OP = "l2_normalize"
API = "l2_normalize"

# ── 精度标准（spec numerical_tolerance.per_dtype，真值源，不得改动）──────────
TOL = {
    "float16": {"rtol": 0.001953125, "atol": 0.001953125, "limit": 0.1},
    "float32": {"rtol": 0.0009765625, "atol": 0.0000152587890625, "limit": 0.01},
}
# spec/bfloat16 等 dtype 不支持，仅出现在 L2 负向用例（无精度断言）

# ── TilingKey 参考编码（DESIGN §3.2）─────────────────────────────────────────
TK_CODE = {
    "ELEWISE": 1000,
    "AR_FULLLOAD": 7000,
    "AR_SPLIT_D": 7010,
    "ARA_STRIDED": 7020,
    "MULTI_SEG": 7030,
    "EMPTY": 8000,
}

# ── 分支路由推断（DESIGN §3.4 判定表，典型 UB=248KB 口径；实际以运行时为准）──
UB_AVAIL = 253952 - 8192  # 248KB - UB_RESERVED 8KB（典型口径，仅用于 remark 推断）


def _ar_fullload_threshold(dtype):
    """AR 全载阈值：满足 U>=1 的最大 R（典型口径）。fp32≈12050，fp16≈20117。"""
    coef = 20 if dtype == "float32" else 12  # (2*es+2*es+4)
    return (UB_AVAIL - 4096 - 256) // coef


def _ara_rchunk_max(r_size, a0, dtype):
    """ARA rChunkMax 两步公式的典型口径近似（DESIGN §3.4 Step 4）。"""
    es = 4 if dtype == "float32" else 2
    c = max(8, math.ceil(a0 * 4 / 32) * 8)  # alignedCols（32B 对齐）
    denom = (4 * es + 4) * c
    r_ub = (UB_AVAIL - 4 * c - 4096) // denom
    return max(1, min(r_size, 255, r_ub)), c


def infer_branch(shape, axis, dtype):
    """复刻 DESIGN §3.4 判定表（典型口径），返回 (branch, detail)。

    仅用于 remark 留痕与覆盖统计；实际 TilingKey 由 Host 运行时按真实 UB 判定。
    """
    total = 1
    for d in shape:
        total *= d
    if total == 0:
        return "EMPTY", "totalNum=0"
    rank = len(shape)
    if rank == 0:
        return "INVALID_RANK0", "0D scalar not in support set"
    raw_axes = list(axis)
    if any(a < -rank or a >= rank for a in raw_axes):
        return "INVALID_AXIS_OOB", "axis outside [-rank, rank)"
    axes = sorted({a + rank if a < 0 else a for a in raw_axes})
    if not axes:
        return "ELEWISE", "axis-empty"
    # A/R 标记 → 消除 size=1 的 A 维 → 合并相邻同类型轴
    marks = ["R" if i in axes else "A" for i in range(rank)]
    dims = []
    for i, (m, d) in enumerate(zip(marks, shape)):
        if m == "A" and d == 1:
            continue  # size=1 冗余 A 维消除；size=1 的 R 维保留（DESIGN 消歧）
        dims.append([m, d])
    merged = []
    for m, d in dims:
        if merged and merged[-1][0] == m:
            merged[-1][1] *= d
        else:
            merged.append([m, d])
    seg_count = sum(1 for m, _ in merged if m == "R")
    if seg_count >= 2:
        return "MULTI_SEG", f"seg={seg_count}"
    # 单段：merged 形如 [A?, R, A?]（R 开头则前置 A[1] 已在合轴中处理）
    if merged and merged[0][0] == "R":
        merged = [["A", 1]] + merged
    r_size = merged[1][1]
    a0 = merged[2][1] if len(merged) > 2 else 1
    if a0 == 1:
        thr = _ar_fullload_threshold(dtype)
        if r_size <= thr:
            return "AR_FULLLOAD", f"R={r_size}"
        return "AR_SPLIT_D", f"R={r_size}>thr{thr}"
    rchunk, c = _ara_rchunk_max(r_size, a0, dtype)
    form = "fullload" if r_size <= rchunk else "rowsplit"
    return "ARA_STRIDED", f"R={r_size},C={c},rChunk={rchunk},{form}"


def fmt_shape_tuple(shape):
    """shape → skill CSV tensor_view_shapes 单 tensor 内层格式 (d0,d1,)；空 shape → ()"""
    if not shape:
        return "()"
    return "(" + ",".join(str(int(d)) for d in shape) + ",)"


def fmt_range(range_list):
    """值域 → skill CSV input_data_ranges 内层格式；支持 nan/inf 特殊串。"""
    parts = []
    for v in range_list:
        if isinstance(v, str):
            parts.append(v)
        elif isinstance(v, float) and v == int(v) and abs(v) < 1e15:
            parts.append(str(int(v)))
        else:
            parts.append(repr(v))
    return "(" + ",".join(parts) + ",)"


def make_case(
    name,
    shape,
    dtype,
    axis,
    eps,
    x_range,
    remark="",
    is_enabled=1,
    expect_error=None,
    is_probe=False,
    level="L1",
):
    """构造一条 skill 格式用例行（CSV 列与 generate_test_cases.py 输出一致 +
    扩展 is_enabled/remark 两列）。axis/eps 为 None 表示省略属性（走 REG_OP 默认）。
    """
    attrs = {}
    if axis is not None:
        attrs["axis"] = list(axis)
    if eps is not None:
        attrs["eps"] = eps
    tol = TOL.get(dtype)
    if expect_error or is_probe:
        prec, abs_prec = "", ""  # 负向断言/探测用例不挂 golden 精度断言
    else:
        prec = f"(({tol['rtol']!r},{tol['atol']!r},),)"
        abs_prec = str(tol["limit"])
    if expect_error:
        remark = (f"expect_error:{expect_error}; " + remark).strip()
    if is_probe:
        remark = (
            "PROBE pending_device_probe: no golden/no assertion, "
            "record observed behavior only; " + remark
        ).strip()
    return {
        "testcase_name": name,
        "api_name": API,
        "tensor_view_shapes": f"({fmt_shape_tuple(shape)},{fmt_shape_tuple(shape)},)",
        "tensor_dtypes": f"('{dtype}','{dtype}',)",
        "scalar_dtypes": "",
        "attributes": json.dumps(attrs, ensure_ascii=False) if attrs else "",
        "output_tensor_indexes": "(1,)",
        "precision_tolerances": prec,
        "absolute_precision": abs_prec,
        "input_data_ranges": f"({fmt_range(x_range)},)",
        "scalar_data_ranges": "",
        "tensor_list_distribution": "",
        "is_enabled": is_enabled,
        "remark": remark,
    }


SKILL_COLS = [
    "testcase_name",
    "api_name",
    "tensor_view_shapes",
    "tensor_dtypes",
    "scalar_dtypes",
    "attributes",
    "output_tensor_indexes",
    "precision_tolerances",
    "absolute_precision",
    "input_data_ranges",
    "scalar_data_ranges",
    "tensor_list_distribution",
    "is_enabled",
    "remark",
]


# ============================================================================
# 用例集定义
# ============================================================================
def l0_curated():
    """L0 门槛：6 TilingKey 分支直通矩阵（EMPTY 属探测，见 probe 集）+ 默认属性路径
    + canndev ST 基线形态 + PLAN 迭代一主线/穿刺 shape。"""
    cases = []

    def add(name, shape, dtype, axis, eps, rng, remark):
        br, detail = infer_branch(shape, axis if axis is not None else [], dtype)
        rm = f"{TK_CODE[br]} {br} {dtype} {detail}; {remark}"
        cases.append(make_case(f"{OP}_L0_{name}", shape, dtype, axis, eps, rng, rm))

    # 分区 A：ELEWISE（axis=[] / 默认 {}）
    add(
        "tk_elewise_default_4096",
        [4096],
        "float16",
        None,
        None,
        [-1, 1],
        "default-attrs axis={}/eps=1e-4; PLAN probe1 shape",
    )
    add(
        "tk_elewise_empty_2x3",
        [2, 3],
        "float16",
        [],
        1e-4,
        [-1, 1],
        "explicit empty axis",
    )
    add("tk_elewise_4096_fp32", [4096], "float32", [], 1e-4, [-1, 1], "elewise fp32")
    # 分区 B：AR_FULLLOAD（R 尾轴全载）
    add(
        "tk_ar_full_128x768",
        [128, 768],
        "float16",
        [-1],
        1e-4,
        [-1, 1],
        "PLAN iter1 mainline",
    )
    add(
        "tk_ar_full_128x768_fp32",
        [128, 768],
        "float32",
        [-1],
        1e-4,
        [-1, 1],
        "mainline fp32",
    )
    add(
        "tk_ar_full_2048x256",
        [2048, 256],
        "float32",
        [1],
        1e-4,
        [-1, 1],
        "multi-core+tail",
    )
    # AR_SPLIT_D（R 超全载阈值，两遍扫描）
    add(
        "tk_ar_split_8x65536",
        [8, 65536],
        "float16",
        [1],
        1e-4,
        [-1, 1],
        "PLAN probe2 shape large-D",
    )
    add(
        "tk_ar_split_8x65536_fp32",
        [8, 65536],
        "float32",
        [1],
        1e-4,
        [-1, 1],
        "large-D fp32",
    )
    # ARA_STRIDED（R 非尾轴）
    add(
        "tk_ara_4x64x128",
        [4, 64, 128],
        "float16",
        [1],
        1e-4,
        [-1, 1],
        "PLAN probe3 shape",
    )
    add(
        "tk_ara_4x64x128_fp32",
        [4, 64, 128],
        "float32",
        [1],
        1e-4,
        [-1, 1],
        "strided fp32",
    )
    # MULTI_SEG（非连续归约轴，R 段数>=2）
    add(
        "tk_mseg_2x3x4_ax02",
        [2, 3, 4],
        "float16",
        [0, 2],
        1e-4,
        [-1, 1],
        "PLAN probe4 / spec bc4 shape",
    )
    add(
        "tk_mseg_2x3x4_ax02_fp32",
        [2, 3, 4],
        "float32",
        [0, 2],
        1e-4,
        [-1, 1],
        "multi-seg fp32",
    )
    # canndev ST 基线形态（回归对标）
    add(
        "tk_canndev_1x16x32_ax01",
        [1, 16, 32],
        "float32",
        [0, 1],
        1e-4,
        [-1, 1],
        "canndev ST baseline form",
    )
    add(
        "tk_canndev_16x16_ax1",
        [16, 16],
        "float32",
        [1],
        1e-4,
        [-1, 1],
        "canndev ST baseline form",
    )
    add(
        "tk_ar_full_16x16_neg1",
        [16, 16],
        "float16",
        [-1],
        1e-4,
        [-1, 1],
        "negative-axis fullload fp16",
    )
    return cases


def l1_spec_boundary():
    """spec boundary_conditions bc1-bc6（正向 golden 比对，逐条对齐 synthesize）。
    bc7/8/9/11 负向 → L2；bc10 空 Tensor → probe。"""
    cases = []

    def add(name, shape, dtype, axis, eps, rng, spec_id, note):
        br, detail = infer_branch(shape, axis, dtype)
        rm = f"spec:{spec_id}; {TK_CODE[br]} {br} {detail}; {note}"
        cases.append(make_case(f"{OP}_L1_{name}", shape, dtype, axis, eps, rng, rm))

    for dt in ("float16", "float32"):
        sfx = "fp16" if dt == "float16" else "fp32"
        # bc1: axis={} 逐元素路径；x=[2,3], axis=[], eps=1e-4
        add(
            f"spec_bc1_axis_empty_2x3_{sfx}",
            [2, 3],
            dt,
            [],
            1e-4,
            [-1, 1],
            "boundary_conditions[1]",
            "shape_equal_no_broadcast",
        )
        # bc2: reduce 轴长度 1；x=[2,1,3], axis=[1]
        add(
            f"spec_bc2_reduce_len1_2x1x3_{sfx}",
            [2, 1, 3],
            dt,
            [1],
            1e-4,
            [-1, 1],
            "boundary_conditions[2]",
            "reduce_axis_size_1; R-dim size=1 kept",
        )
        # bc3: 单个负轴按 rank 转正；x=[2,3,4], axis=[-1]
        add(
            f"spec_bc3_neg_axis_2x3x4_{sfx}",
            [2, 3, 4],
            dt,
            [-1],
            1e-4,
            [-1, 1],
            "boundary_conditions[3]",
            "negative axis normalized",
        )
        # bc4: 多轴归约 keepdims 内部广播；x=[2,3,4], axis=[0,2]
        add(
            f"spec_bc4_multi_ax_2x3x4_{sfx}",
            [2, 3, 4],
            dt,
            [0, 2],
            1e-4,
            [-1, 1],
            "boundary_conditions[4]",
            "keepdims internal broadcast",
        )
        # bc5: eps=0 且归约平方和非零（数据域 [0.1,1.0] 保证非零和，锁定域内）
        add(
            f"spec_bc5_eps0_2x3_{sfx}",
            [2, 3],
            dt,
            [1],
            0.0,
            [0.1, 1.0],
            "boundary_conditions[5]",
            "no eps>0 validation; nonzero sum",
        )
        # bc6: eps<0 且归约平方和非零
        add(
            f"spec_bc6_epsneg_2x3_{sfx}",
            [2, 3],
            dt,
            [1],
            -1.0,
            [0.1, 1.0],
            "boundary_conditions[6]",
            "no eps value-range validation",
        )
    return cases


def l1_spec_extreme():
    """spec extreme_inputs xt1-xt4（锁定 Golden 域内极值）。"""
    cases = []

    def add(name, shape, dtype, axis, eps, rng, spec_id, note):
        br, detail = infer_branch(shape, axis, dtype)
        rm = f"spec:{spec_id}; {TK_CODE[br]} {br} {detail}; {note}"
        cases.append(make_case(f"{OP}_L1_{name}", shape, dtype, axis, eps, rng, rm))

    for dt in ("float16", "float32"):
        sfx = "fp16" if dt == "float16" else "fp32"
        # xt1: 全零输入 + eps 正 → 输出全零（machine_check: equals 0.0）
        add(
            f"spec_xt1_allzero_2x8_{sfx}",
            [2, 8],
            dt,
            [1],
            1e-4,
            [0, 0],
            "extreme_inputs[1]",
            "all_zero pattern; expect y==0",
        )
    # xt2: fp16 上溢边界 all_same(60000.0)（先上转 FP32 再平方）—— spec 锁定 float16
    add(
        "spec_xt2_fp16_overflow_60000",
        [2, 8],
        "float16",
        [1],
        1e-4,
        [60000.0, 60000.0],
        "extreme_inputs[2]",
        "fp16_overflow_boundary; all_same(60000); fp32-upcast before square",
    )
    # xt3: 仅 subnormal 有限值（fp16: [1e-7,1e-6]；fp32: [1e-40,1e-39]）
    add(
        "spec_xt3_subnormal_2x8_fp16",
        [2, 8],
        "float16",
        [1],
        1e-4,
        [1e-07, 1e-06],
        "extreme_inputs[3]",
        "subnormal_only fp16",
    )
    add(
        "spec_xt3_subnormal_2x8_fp32",
        [2, 8],
        "float32",
        [1],
        1e-4,
        [1e-40, 1e-39],
        "extreme_inputs[3]",
        "subnormal_only fp32",
    )
    # xt4: 有限最大/最小值交替（spec 锁定 float16；严格交替需 __input__ 插件，
    #      fallback 值域 [-65504,65504] 覆盖极值端点）
    add(
        "spec_xt4_minmax_alt_2x8_fp16",
        [2, 8],
        "float16",
        [1],
        1e-4,
        [-65504.0, 65504.0],
        "extreme_inputs[4]",
        "min_max_alternate pattern; STRICT alternation needs __input__ plugin "
        "(pattern:min_max_alternate); fallback extreme range",
    )
    return cases


def l1_functional():
    """功能矩阵：rank 1-8 / axis 模式 / eps 档位 / 对齐变体 / 分支变体 /
    动态 shape（GEIR）/ 确定性复跑。"""
    cases = []

    def add(name, shape, dtype, axis, eps, rng, note, enabled=1):
        ax = axis if axis is not None else []
        br, detail = infer_branch(shape, ax, dtype)
        rm = f"{TK_CODE[br]} {br} {detail}; {note}"
        cases.append(
            make_case(
                f"{OP}_L1_{name}", shape, dtype, axis, eps, rng, rm, is_enabled=enabled
            )
        )

    # ── rank 1-8 覆盖 ──
    add("fn_rank1_7_ax0_fp16", [7], "float16", [0], 1e-4, [-1, 1], "rank1 tiny")
    add("fn_rank1_7_ax0_fp32", [7], "float32", [0], 1e-4, [-1, 1], "rank1 tiny")
    add(
        "fn_rank1_1m_ax0",
        [1000000],
        "float16",
        [0],
        1e-4,
        [-1, 1],
        "rank1 1M full-reduction degenerate single row",
    )
    add(
        "fn_rank2_100x33_neg1",
        [100, 33],
        "float16",
        [-1],
        1e-4,
        [-1, 1],
        "rank2 tail-misalign R=33",
    )
    add(
        "fn_rank3_32x2x4x16_ax1",
        [32, 2, 4, 16],
        "float32",
        [1],
        1e-4,
        [-1, 1],
        "rank3 canndev form",
    )
    add(
        "fn_rank4_1x24x1x256_ax0123",
        [1, 24, 1, 256],
        "float32",
        [0, 1, 2, 3],
        1e-4,
        [-1, 1],
        "rank4 all-axis full-reduction degenerate",
    )
    add(
        "fn_rank5_2x3x4x5x6_ax02",
        [2, 3, 4, 5, 6],
        "float16",
        [0, 2],
        1e-4,
        [-1, 1],
        "rank5 multi-seg PadDimOne>=5d",
    )
    add(
        "fn_rank6_2x1x3x1x4x1_ax13",
        [2, 1, 3, 1, 4, 1],
        "float32",
        [1, 3],
        1e-4,
        [-1, 1],
        "rank6 with size-1 A dims",
    )
    add("fn_rank7_all2_ax6", [2] * 7, "float16", [6], 1e-4, [-1, 1], "rank7 last-axis")
    add(
        "fn_rank8_all2_ax7_fp16",
        [2] * 8,
        "float16",
        [7],
        1e-4,
        [-1, 1],
        "rank8 last-axis",
    )
    add(
        "fn_rank8_all2_ax7_fp32",
        [2] * 8,
        "float32",
        [7],
        1e-4,
        [-1, 1],
        "rank8 last-axis",
    )
    add(
        "fn_rank8_all2_axneg8",
        [2] * 8,
        "float32",
        [-8],
        1e-4,
        [-1, 1],
        "rank8 negative boundary -rank(=0)",
    )
    add(
        "fn_rank8_multiseg_ax1357",
        [2] * 8,
        "float16",
        [1, 3, 5, 7],
        1e-4,
        [-1, 1],
        "rank8 4-segment ARARARAR",
    )
    # ── axis 模式 ──
    add("fn_ax_first_2x3x4", [2, 3, 4], "float16", [0], 1e-4, [-1, 1], "first axis")
    add(
        "fn_ax_last_pos_2x3x4",
        [2, 3, 4],
        "float16",
        [2],
        1e-4,
        [-1, 1],
        "last positive index boundary rank-1",
    )
    add(
        "fn_ax_neg_boundary_2x3x4",
        [2, 3, 4],
        "float16",
        [-3],
        1e-4,
        [-1, 1],
        "negative boundary -rank valid",
    )
    add(
        "fn_ax_neg2_2x3x4", [2, 3, 4], "float32", [-2], 1e-4, [-1, 1], "middle negative"
    )
    add(
        "fn_ax_contig_01_4x6x8",
        [4, 6, 8],
        "float32",
        [0, 1],
        1e-4,
        [-1, 1],
        "contiguous multi-axis merges to single R",
    )
    add("fn_ax_all_2x3_fp16", [2, 3], "float16", [0, 1], 1e-4, [-1, 1], "all-axis 2D")
    add("fn_ax_all_2x3_fp32", [2, 3], "float32", [0, 1], 1e-4, [-1, 1], "all-axis 2D")
    add(
        "fn_ax_all_2x3x4", [2, 3, 4], "float32", [0, 1, 2], 1e-4, [-1, 1], "all-axis 3D"
    )
    add(
        "fn_ax_unordered_20_2x3x4",
        [2, 3, 4],
        "float16",
        [2, 0],
        1e-4,
        [-1, 1],
        "unordered axis set semantics",
    )
    add(
        "fn_ax_neg_multi_2x3x4",
        [2, 3, 4],
        "float16",
        [-1, -3],
        1e-4,
        [-1, 1],
        "multi negative axes",
    )
    # ── eps 档位 ──
    add("fn_eps_1e6_16x64", [16, 64], "float16", [1], 1e-06, [-1, 1], "eps tiny")
    add("fn_eps_1e3_16x64", [16, 64], "float32", [1], 0.001, [-1, 1], "eps 1e-3")
    add("fn_eps_1_16x64", [16, 64], "float16", [1], 1.0, [-1, 1], "eps large dominates")
    add("fn_eps_100_16x64", [16, 64], "float32", [1], 100.0, [-1, 1], "eps=100 sqrt=10")
    add(
        "fn_eps_default_64x128",
        [64, 128],
        "float32",
        [1],
        None,
        [-1, 1],
        "eps omitted -> default 1e-4",
    )
    # ── AR_FULLLOAD 变体（含阈值邻域与非对齐）──
    add(
        "fn_ar_full_r256_512x256",
        [512, 256],
        "float16",
        [-1],
        1e-4,
        [-1, 1],
        "R=256 aligned",
    )
    add("fn_ar_full_r4096_32x4096", [32, 4096], "float32", [1], 1e-4, [-1, 1], "R=4096")
    add(
        "fn_ar_full_r8192_16x8192",
        [16, 8192],
        "float16",
        [1],
        1e-4,
        [-1, 1],
        "R=8192 near threshold safe-fullload",
    )
    add(
        "fn_ar_misalign_100x33",
        [100, 33],
        "float16",
        [1],
        1e-4,
        [-1, 1],
        "R=33 non-2VL-aligned tail",
    )
    add(
        "fn_ar_misalign_48x100",
        [48, 100],
        "float32",
        [1],
        1e-4,
        [-1, 1],
        "R=100 misalign (grad-sibling form)",
    )
    add(
        "fn_ar_single_row_1x1024",
        [1, 1024],
        "float16",
        [1],
        1e-4,
        [-1, 1],
        "single row",
    )
    add(
        "fn_ar_thr_r16384_fp16",
        [4, 16384],
        "float16",
        [1],
        1e-4,
        [-1, 1],
        "R=16384 threshold-adjacent: fp16 typically FULLLOAD (runtime UB dependent)",
    )
    add(
        "fn_ar_thr_r16384_fp32",
        [4, 16384],
        "float32",
        [1],
        1e-4,
        [-1, 1],
        "R=16384 threshold-adjacent: fp32 typically SPLIT_D (runtime UB dependent)",
    )
    # ── AR_SPLIT_D 变体 ──
    add(
        "fn_ar_split_16x32768_fp16",
        [16, 32768],
        "float16",
        [1],
        1e-4,
        [-1, 1],
        "R=32768 two-pass scan",
    )
    add(
        "fn_ar_split_16x32768_fp32",
        [16, 32768],
        "float32",
        [1],
        1e-4,
        [-1, 1],
        "R=32768 two-pass scan",
    )
    add(
        "fn_ar_split_4x65536_neg1",
        [4, 65536],
        "float32",
        [-1],
        1e-4,
        [-1, 1],
        "negative-axis long-R",
    )
    # ── ARA_STRIDED 变体（全载/分载）──
    add(
        "fn_ara_rowsplit_4x4096x128_fp16",
        [4, 4096, 128],
        "float16",
        [1],
        1e-4,
        [-1, 1],
        "ARA rowsplit R=4096>rChunkMax",
    )
    add(
        "fn_ara_rowsplit_4x4096x128_fp32",
        [4, 4096, 128],
        "float32",
        [1],
        1e-4,
        [-1, 1],
        "ARA rowsplit R=4096>rChunkMax",
    )
    add(
        "fn_ara_col_65536x8",
        [65536, 8],
        "float32",
        [0],
        1e-4,
        [-1, 1],
        "2D column-reduce ARA rowsplit A1=1",
    )
    add(
        "fn_ara_col_100x33",
        [100, 33],
        "float16",
        [0],
        1e-4,
        [-1, 1],
        "2D column-reduce ARA fullload misalign",
    )
    add(
        "fn_ara_negmid_8x32x64",
        [8, 32, 64],
        "float16",
        [-2],
        1e-4,
        [-1, 1],
        "3D negative middle axis",
    )
    # ── MULTI_SEG 变体 ──
    add(
        "fn_mseg_2x3x4x5_ax13",
        [2, 3, 4, 5],
        "float16",
        [1, 3],
        1e-4,
        [-1, 1],
        "non-contiguous 2-seg 4D",
    )
    add(
        "fn_mseg_5d_ax024",
        [2, 3, 4, 5, 6],
        "float32",
        [0, 2, 4],
        1e-4,
        [-1, 1],
        "3-seg 5D",
    )
    # ── ELEWISE 变体 ──
    add("fn_elewise_min_1", [1], "float32", [], 1e-4, [-1, 1], "1-element")
    add("fn_elewise_3d_2x3x4", [2, 3, 4], "float16", [], 1e-4, [-1, 1], "3D flatten")
    add("fn_elewise_8d", [2] * 8, "float32", [], 1e-4, [-1, 1], "8D flatten")
    add("fn_elewise_1m", [1000000], "float16", [], 1e-4, [-1, 1], "1M multi-tile")
    # ── 确定性复跑（spec determinism: bitwise_reproducible）──
    add(
        "det_fullload_256x1000",
        [256, 1000],
        "float16",
        [1],
        1e-4,
        [-1, 1],
        "determinism:repeat_run_bitwise>=2 same tiling",
    )
    add(
        "det_mseg_2x3x4x5",
        [2, 3, 4, 5],
        "float16",
        [1, 3],
        1e-4,
        [-1, 1],
        "determinism:repeat_run_bitwise>=2 same tiling",
    )
    add(
        "det_split_thr_4x16384",
        [4, 16384],
        "float16",
        [1],
        1e-4,
        [-1, 1],
        "determinism:repeat_run_bitwise>=2 same tiling",
    )
    # ── 已知 rank 动态维（GEIR 模式专用；kernel 静态跑批默认禁用）──
    dyn = [
        ("dyn_4d_ax01", (-1, 2, 4, 16), (32, 2, 4, 16), [(1, 200)], [0, 1], "float32"),
        ("dyn_2d_ax01_fp16", (-1, 2), (1, 2), [(1, 300)], [0, 1], "float16"),
        ("dyn_2d_ax0", (-1, 300), (100, 300), [(1, 500)], [0], "float32"),
        ("dyn_3d_ax01", (1, 16, -1), (1, 16, 32), [(1, 600)], [0, 1], "float32"),
        (
            "dyn_4d_ax0123",
            (1, 24, 1, -1),
            (1, 24, 1, 256),
            [(1, 600)],
            [0, 1, 2, 3],
            "float32",
        ),
    ]
    for name, shape, typical, rng, axis, dt in dyn:
        br, detail = infer_branch(list(typical), axis, dt)
        rm = (
            f"geir_dynamic_shape only (kernel-mode disabled); typical={typical}; "
            f"shape_range={rng}; {TK_CODE[br]} {br} {detail} (typical-shape inference)"
        )
        cases.append(
            make_case(
                f"{OP}_L1_{name}",
                list(shape),
                dt,
                axis,
                1e-4,
                [-1, 1],
                rm,
                is_enabled=0,
            )
        )
    return cases


def l2_negative():
    """L2 异常：spec boundary bc7/8/9/11 负向断言 + dtype 不支持 + 越界边界值。
    断言语义：调用级失败（GRAPH_FAILED），错误码按 spec error_codes 公开契约。"""
    cases = []

    def add(name, shape, dtype, axis, eps, expect, note):
        br, _ = infer_branch(shape, axis if axis is not None else [], dtype)
        rm = f"L2 negative; {note}"
        cases.append(
            make_case(
                f"{OP}_L2_{name}",
                shape,
                dtype,
                axis,
                eps,
                [-1, 1] if shape and all(d > 0 for d in shape) else [-1, 1],
                rm,
                expect_error=expect,
            )
        )

    for dt, sfx in (("float16", "fp16"), ("float32", "fp32")):
        # bc7: axis 正向越界 x=[2,3], axis=[2] → attribute_value_out_of_range
        add(
            f"neg_bc7_axis_oob_pos_2x3_{sfx}",
            [2, 3],
            dt,
            [2],
            1e-4,
            "attribute_value_out_of_range",
            "spec boundary_conditions[7] axis=2 >= rank=2",
        )
        # bc8: axis 负向越界 x=[2,3], axis=[-3] → attribute_value_out_of_range
        add(
            f"neg_bc8_axis_oob_neg_2x3_{sfx}",
            [2, 3],
            dt,
            [-3],
            1e-4,
            "attribute_value_out_of_range",
            "spec boundary_conditions[8] axis=-3 < -rank=2",
        )
        # bc9: rank=0 标量 → shape_mismatch
        add(
            f"neg_bc9_rank0_scalar_{sfx}",
            [],
            dt,
            [],
            1e-4,
            "shape_mismatch",
            "spec boundary_conditions[9] 0D not in support set",
        )
        # bc11: rank=9 → shape_mismatch
        add(
            f"neg_bc11_rank9_{sfx}",
            [1] * 9,
            dt,
            [0],
            1e-4,
            "shape_mismatch",
            "spec boundary_conditions[11] rank>8",
        )
    # 多轴含越界
    add(
        "neg_axis_oob_multi_2x3x4",
        [2, 3, 4],
        "float16",
        [0, 3],
        1e-4,
        "attribute_value_out_of_range",
        "multi-axis with one OOB element",
    )
    # 越界边界值：axis=rank（第一个非法正轴）/ axis=-(rank+1)（第一个非法负轴）
    add(
        "neg_axis_eq_rank_2x3x4",
        [2, 3, 4],
        "float16",
        [3],
        1e-4,
        "attribute_value_out_of_range",
        "axis==rank first invalid positive",
    )
    add(
        "neg_axis_neg_rankm1_2x3x4",
        [2, 3, 4],
        "float32",
        [-4],
        1e-4,
        "attribute_value_out_of_range",
        "axis==-(rank+1) first invalid negative",
    )
    # dtype 不支持（spec dtype_policy：仅 float16/float32）
    add(
        "neg_dtype_bf16_16x16",
        [16, 16],
        "bfloat16",
        [1],
        1e-4,
        "dtype_not_supported",
        "bfloat16 not in REG_OP",
    )
    add(
        "neg_dtype_fp64_16x16",
        [16, 16],
        "float64",
        [1],
        1e-4,
        "dtype_not_supported",
        "float64 not in REG_OP",
    )
    add(
        "neg_dtype_int32_16x16",
        [16, 16],
        "int32",
        [1],
        1e-4,
        "dtype_not_supported",
        "int32 not in REG_OP",
    )
    return cases


def probe_cases():
    """pending_device_probes 8 项探测用例（spec math_semantics.pending_device_probes）。
    红线：normative_result=unset，禁止 golden/正负向断言；仅记录实测行为，
    结论经需求复审后回写 REQUIREMENTS 与 spec（completion_gate）。"""
    cases = []

    def add(name, shape, dtype, axis, eps, rng, probe_id, note):
        rm = f"{probe_id}; {note}"
        cases.append(
            make_case(
                f"{OP}_probe_{name}",
                shape,
                dtype,
                axis,
                eps,
                rng,
                rm,
                is_enabled=0,
                is_probe=True,
            )
        )

    # pd[0] empty_tensor: x=[0,4], axis=[1], eps=1e-4（baseline 910B 编译失败证据，
    #     非规范化；Ascend950 结果待探）
    add(
        "empty_tensor_0x4",
        [0, 4],
        "float16",
        [1],
        1e-4,
        [-1, 1],
        "pending_device_probes[0]",
        "stimulus [0,4]/ax[1]/eps1e-4; probe compile/accept + y.shape + return code; "
        "EMPTY branch is protection-only (no semantic commitment); fp32 variant advised",
    )
    # pd[1] input_nan: 有限 eps，x 含 NaN（全 NaN 探针；混合 NaN 见 supplement）
    add(
        "input_nan_4x64",
        [4, 64],
        "float32",
        [1],
        1e-4,
        ["nan", "nan"],
        "pending_device_probes[1]",
        "all-NaN input; probe NaN classification/propagation",
    )
    # pd[1] 补充：混合 NaN（有限值 + NaN）—— 需 __input__ 插件注入
    add(
        "input_nan_mixed_4x64",
        [4, 64],
        "float32",
        [1],
        1e-4,
        [-1, 1],
        "pending_device_probes[1] supplement",
        "pattern:partial_nan needs __input__ plugin; probe lane-level propagation",
    )
    # pd[2] input_pos_inf
    add(
        "input_pos_inf_4x64",
        [4, 64],
        "float32",
        [1],
        1e-4,
        ["inf", "inf"],
        "pending_device_probes[2]",
        "+Inf through square/max/sqrt/div; probe classification",
    )
    # pd[3] input_neg_inf
    add(
        "input_neg_inf_4x64",
        [4, 64],
        "float32",
        [1],
        1e-4,
        ["-inf", "-inf"],
        "pending_device_probes[3]",
        "-Inf through square/max/sqrt/div; probe classification",
    )
    # pd[4] eps_nan
    add(
        "eps_nan_4x64",
        [4, 64],
        "float32",
        [1],
        float("nan"),
        [-1, 1],
        "pending_device_probes[4]",
        "eps=NaN; probe device max instruction NaN selection/propagation",
    )
    # pd[5] eps_pos_inf
    add(
        "eps_pos_inf_4x64",
        [4, 64],
        "float32",
        [1],
        float("inf"),
        [-1, 1],
        "pending_device_probes[5]",
        "eps=+Inf; probe max/sqrt/div classification",
    )
    # pd[6] eps_neg_inf
    add(
        "eps_neg_inf_4x64",
        [4, 64],
        "float32",
        [1],
        float("-inf"),
        [-1, 1],
        "pending_device_probes[6]",
        "eps=-Inf; probe max/sqrt/div classification",
    )
    # pd[7] eps_nonpositive_zero_denominator: 平方和为 0 且 eps<=0（x 全零 + eps=0）
    add(
        "zero_denominator_4x64",
        [4, 64],
        "float32",
        [1],
        0.0,
        [0, 0],
        "pending_device_probes[7]",
        "all-zero x + eps=0 -> zero denominator; probe NaN/Inf classification & return",
    )
    return cases


# ============================================================================
# 装配与输出
# ============================================================================
def fill_precision(df):
    """按输出 dtype（tensor_dtypes 第 2 个元素）填充脚本生成用例的精度容差。"""
    prec_col, abs_col = [], []
    for _, row in df.iterrows():
        dtypes = [
            d.strip().strip("'")
            for d in str(row["tensor_dtypes"]).strip("()").split(",")
            if d.strip()
        ]
        out_dtype = dtypes[-1] if dtypes else None
        tol = TOL.get(out_dtype)
        if tol is None:
            prec_col.append("")
            abs_col.append("")
        else:
            prec_col.append(f"(({tol['rtol']!r},{tol['atol']!r},),)")
            abs_col.append(str(tol["limit"]))
    df["precision_tolerances"] = prec_col
    df["absolute_precision"] = abs_col
    return df


def add_remarks(df, level):
    """给脚本生成用例补 remark（分支推断留痕）与 is_enabled。"""
    remarks, enabled = [], []
    for _, row in df.iterrows():
        try:
            shapes = str(row["tensor_view_shapes"])
            parsed = ast.literal_eval(shapes)
            shape = list(parsed[0])
            dtypes = [
                d.strip().strip("'")
                for d in str(row["tensor_dtypes"]).strip("()").split(",")
                if d.strip()
            ]
            dtype = dtypes[0]
            attrs_raw = str(row["attributes"])
            attrs = (
                ast.literal_eval(attrs_raw)
                if attrs_raw not in ("", "nan", "None")
                else {}
            )
            axis = attrs.get("axis", [])
            br, detail = infer_branch(shape, axis, dtype)
            remarks.append(
                f"auto_bc; {TK_CODE[br]} {br} {detail} (typical-UB inference)"
            )
        except Exception:
            remarks.append("auto_bc")
        enabled.append(1)
    df["remark"] = remarks
    df["is_enabled"] = enabled
    return df


def _safe_literal(s):
    """容错解析：把裸 nan/inf/-inf token 转为字符串后再 literal_eval。"""
    if not isinstance(s, str) or s in ("", "nan", "None"):
        return None
    try:
        return ast.literal_eval(s)
    except (ValueError, SyntaxError):
        # 裸 nan/inf/-inf/+inf token → 引号字符串（跳过已带引号的）
        fixed = re.sub(r"(?<!['\w])(-inf|\+inf|nan|inf)\b", r"'\1'", s)
        return ast.literal_eval(fixed)


def to_arch35_row(case):
    """skill 格式行 → 仓内 arch35 TTK CSV 行（Python-repr 风格）。"""
    shapes = _safe_literal(case["tensor_view_shapes"])
    dtypes = [
        d.strip().strip("'")
        for d in case["tensor_dtypes"].strip("()").split(",")
        if d.strip()
    ]
    if shapes and shapes[0]:
        in_shape = "(" + ",".join(str(int(d)) for d in shapes[0]) + ",)"
    else:
        in_shape = "()"
    attrs_raw = case["attributes"]
    attrs = None
    if isinstance(attrs_raw, str) and attrs_raw.strip():
        try:
            attrs = json.loads(
                attrs_raw
            )  # JSON 含 NaN/Infinity 扩展值，json.loads 原生支持
        except json.JSONDecodeError:
            attrs = _safe_literal(attrs_raw)
    if not attrs:
        attrs_repr = ""
    else:
        attrs_repr = repr(attrs)
    rng = _safe_literal(case["input_data_ranges"])
    if rng:
        rng_list = [[v if isinstance(v, str) else float(v) for v in r] for r in rng]
    else:
        rng_list = [[-1.0, 1.0]]
    prec = (
        case["precision_tolerances"]
        if isinstance(case["precision_tolerances"], str)
        and case["precision_tolerances"]
        else ""
    )
    absprec = (
        case["absolute_precision"]
        if isinstance(case["absolute_precision"], str) and case["absolute_precision"]
        else ""
    )
    # 动态维（-1）在 shape 中的实际位置 → output_shape_unknown_indexes
    if shapes and shapes[0]:
        unknown = [i for i, d in enumerate(shapes[0]) if d < 0]
        unknown_idx = (
            "(" + ",".join(str(i) for i in unknown) + ",)" if unknown else "()"
        )
    else:
        unknown_idx = "()"
    return {
        "testcase_name": case["testcase_name"],
        "network_name": "UNKNOWN",
        "op_name": OP,
        "input_shapes": f"({in_shape},)",
        "input_dtypes": f"('{dtypes[0]}',)",
        "input_formats": "('ND',)",
        "output_shapes": f"({in_shape},)",
        "output_dtypes": f"('{dtypes[-1]}',)",
        "output_formats": "('ND',)",
        "input_ori_shapes": f"({in_shape},)",
        "input_ori_formats": "('ND',)",
        "output_ori_shapes": "",
        "output_ori_formats": "",
        "attributes": attrs_repr,
        "input_data_ranges": repr(rng_list),
        "precision_tolerances": prec,
        "absolute_precision": absprec,
        "output_inplace_indexes": "()",
        "output_shape_unknown_indexes": unknown_idx,
        "is_enabled": case["is_enabled"],
        "remark": case["remark"],
        "soc_series": "",
        "priority": "",
        "dump_file_prefix": "",
        "manual_input_binaries": "()",
        "manual_golden_binaries": "()",
    }


ARCH35_COLS = [
    "testcase_name",
    "network_name",
    "op_name",
    "input_shapes",
    "input_dtypes",
    "input_formats",
    "output_shapes",
    "output_dtypes",
    "output_formats",
    "input_ori_shapes",
    "input_ori_formats",
    "output_ori_shapes",
    "output_ori_formats",
    "attributes",
    "input_data_ranges",
    "precision_tolerances",
    "absolute_precision",
    "output_inplace_indexes",
    "output_shape_unknown_indexes",
    "is_enabled",
    "remark",
    "soc_series",
    "priority",
    "dump_file_prefix",
    "manual_input_binaries",
    "manual_golden_binaries",
]


def branch_stats(cases):
    stats = {}
    for c in cases:
        rm = c.get("remark", "")
        for br, code in TK_CODE.items():
            if f"{code} {br}" in rm:
                key = br
                stats[key] = stats.get(key, 0) + 1
                break
        else:
            if "expect_error" in rm:
                stats["L2_NEGATIVE"] = stats.get("L2_NEGATIVE", 0) + 1
            elif "PROBE" in rm:
                stats["PROBE"] = stats.get("PROBE", 0) + 1
            else:
                stats["UNROUTED"] = stats.get("UNROUTED", 0) + 1
    return stats


def main():
    os.makedirs(TESTCASE_DIR, exist_ok=True)
    os.makedirs(ARCH35_DIR, exist_ok=True)

    # ── 1. 载入脚本基线（design/07a/07b，ascendc-st-design 流水线产物）并补精度/remark ──
    l0 = pd.read_csv(os.path.join(BASE, "07a_脚本基线_L0.csv"))
    l1 = pd.read_csv(os.path.join(BASE, "07b_脚本基线_L1.csv"))
    l0 = fill_precision(add_remarks(l0, "L0"))
    l1 = fill_precision(add_remarks(l1, "L1"))

    # ── 2. 规格用例 ──
    cur_l0 = l0_curated()
    cur_l1 = l1_spec_boundary() + l1_spec_extreme() + l1_functional()
    cur_l2 = l2_negative()
    probes = probe_cases()

    # ── 3. 合并写出 skill 格式 CSV ──
    df_l0 = pd.concat([l0, pd.DataFrame(cur_l0)], ignore_index=True)[SKILL_COLS]
    df_l1 = pd.concat([l1, pd.DataFrame(cur_l1)], ignore_index=True)[SKILL_COLS]
    df_l2 = pd.DataFrame(cur_l2)[SKILL_COLS]
    df_probe = pd.DataFrame(probes)[SKILL_COLS]
    df_l0.to_csv(os.path.join(TESTCASE_DIR, f"{OP}_l0_test_cases.csv"), index=False)
    df_l1.to_csv(os.path.join(TESTCASE_DIR, f"{OP}_l1_test_cases.csv"), index=False)
    df_l2.to_csv(os.path.join(TESTCASE_DIR, f"{OP}_l2_test_cases.csv"), index=False)
    df_probe.to_csv(os.path.join(PROBE_DIR, f"{OP}_probe_test_cases.csv"), index=False)

    # ── 4. 覆盖度报告追加 spec_coverage 段 ──
    spec_coverage = {
        "spec_source": "docs/spec.yaml",
        "boundary_conditions": {
            "total": 11,
            "positive_matches_oracle": {
                "bc1_axis_empty": [
                    f"{OP}_L1_spec_bc1_axis_empty_2x3_fp16",
                    f"{OP}_L1_spec_bc1_axis_empty_2x3_fp32",
                ],
                "bc2_reduce_axis_size_1": [
                    f"{OP}_L1_spec_bc2_reduce_len1_2x1x3_fp16",
                    f"{OP}_L1_spec_bc2_reduce_len1_2x1x3_fp32",
                ],
                "bc3_negative_axis": [
                    f"{OP}_L1_spec_bc3_neg_axis_2x3x4_fp16",
                    f"{OP}_L1_spec_bc3_neg_axis_2x3x4_fp32",
                ],
                "bc4_multi_axis_keepdims_broadcast": [
                    f"{OP}_L1_spec_bc4_multi_ax_2x3x4_fp16",
                    f"{OP}_L1_spec_bc4_multi_ax_2x3x4_fp32",
                    f"{OP}_L0_tk_mseg_2x3x4_ax02",
                ],
                "bc5_eps_zero_nonzero_sum": [
                    f"{OP}_L1_spec_bc5_eps0_2x3_fp16",
                    f"{OP}_L1_spec_bc5_eps0_2x3_fp32",
                ],
                "bc6_eps_negative_nonzero_sum": [
                    f"{OP}_L1_spec_bc6_epsneg_2x3_fp16",
                    f"{OP}_L1_spec_bc6_epsneg_2x3_fp32",
                ],
            },
            "negative_raises_error": {
                "bc7_axis_positive_oob_attribute_value_out_of_range": [
                    f"{OP}_L2_neg_bc7_axis_oob_pos_2x3_fp16",
                    f"{OP}_L2_neg_bc7_axis_oob_pos_2x3_fp32",
                ],
                "bc8_axis_negative_oob_attribute_value_out_of_range": [
                    f"{OP}_L2_neg_bc8_axis_oob_neg_2x3_fp16",
                    f"{OP}_L2_neg_bc8_axis_oob_neg_2x3_fp32",
                ],
                "bc9_rank0_shape_mismatch": [
                    f"{OP}_L2_neg_bc9_rank0_scalar_fp16",
                    f"{OP}_L2_neg_bc9_rank0_scalar_fp32",
                ],
                "bc11_rank9_shape_mismatch": [
                    f"{OP}_L2_neg_bc11_rank9_fp16",
                    f"{OP}_L2_neg_bc11_rank9_fp32",
                ],
            },
            "pending_device_probe": {
                "bc10_empty_tensor": [f"{OP}_probe_empty_tensor_0x4"],
                "note": (
                    "pending_device_probe: probe-only, no golden/no assertion; "
                    "EMPTY branch is protection-only; conclusion gated by "
                    "spec completion_gate (device probe -> REQUIREMENTS review)"
                ),
            },
        },
        "extreme_inputs": {
            "total": 4,
            "xt1_all_zero_positive_eps_equals_zero": [
                f"{OP}_L1_spec_xt1_allzero_2x8_fp16",
                f"{OP}_L1_spec_xt1_allzero_2x8_fp32",
            ],
            "xt2_fp16_overflow_boundary_60000": [
                f"{OP}_L1_spec_xt2_fp16_overflow_60000"
            ],
            "xt3_subnormal_only_matches_oracle": [
                f"{OP}_L1_spec_xt3_subnormal_2x8_fp16",
                f"{OP}_L1_spec_xt3_subnormal_2x8_fp32",
            ],
            "xt4_min_max_alternate_fp16": [f"{OP}_L1_spec_xt4_minmax_alt_2x8_fp16"],
        },
        "pending_device_probes": {
            "total_spec_items": 8,
            "probe_cases_file": f"{OP}_probe_test_cases.csv",
            "governance": (
                "normative_result=unset; automatic_golden_generation=forbidden; "
                "is_enabled=0 (enable only in device probe campaign); "
                "conclusion writes back to REQUIREMENTS + spec review"
            ),
            "cases": {
                "empty_tensor": f"{OP}_probe_empty_tensor_0x4",
                "input_nan": [
                    f"{OP}_probe_input_nan_4x64",
                    f"{OP}_probe_input_nan_mixed_4x64",
                ],
                "input_pos_inf": f"{OP}_probe_input_pos_inf_4x64",
                "input_neg_inf": f"{OP}_probe_input_neg_inf_4x64",
                "eps_nan": f"{OP}_probe_eps_nan_4x64",
                "eps_pos_inf": f"{OP}_probe_eps_pos_inf_4x64",
                "eps_neg_inf": f"{OP}_probe_eps_neg_inf_4x64",
                "eps_nonpositive_zero_denominator": f"{OP}_probe_zero_denominator_4x64",
            },
        },
        "numerical_tolerance": {
            "source": "spec numerical_tolerance.per_dtype (truth source)",
            "comparison_rule": "abs(actual-golden) <= atol + rtol * abs(golden)",
            "float16": {
                "rtol": 0.001953125,
                "atol": 0.001953125,
                "required_matched_ratio": 0.99,
                "max_abs_error_limit": 0.1,
            },
            "float32": {
                "rtol": 0.0009765625,
                "atol": 0.0000152587890625,
                "required_matched_ratio": 0.99,
                "max_abs_error_limit": 0.01,
            },
            "golden": (
                "FP64 canndev formula: cast fp64 -> square -> sum(axis,keepdims) "
                "-> maximum(eps) -> sqrt -> divide; max BEFORE sqrt; "
                "PyTorch F.normalize is FORBIDDEN as golden"
            ),
        },
        "determinism": {
            "required": True,
            "bitwise_reproducible": True,
            "cases": [
                f"{OP}_L1_det_fullload_256x1000",
                f"{OP}_L1_det_mseg_2x3x4x5",
                f"{OP}_L1_det_split_thr_4x16384",
            ],
            "protocol": "repeat run >=2 with same input/attr/shape/tiling, bitwise compare",
        },
    }

    for lv, df, curated, base_rep in (
        ("L0", df_l0, cur_l0, "07c_脚本基线_L0覆盖报告.yaml"),
        ("L1", df_l1, cur_l1, "07d_脚本基线_L1覆盖报告.yaml"),
    ):
        # 最终覆盖报告 = 脚本基线报告（因子/组合覆盖）+ 规格覆盖追加段
        rep_path = os.path.join(TESTCASE_DIR, f"{OP}_{lv}_coverage_report.yaml")
        with open(os.path.join(BASE, base_rep), encoding="utf-8") as f:
            base_content = f.read()
        # 幂等保护：剥离基线报告中已存在的追加段，避免重复运行时叠加重复键
        _mark = "# ====== 规格用例补充（08_规格用例补充.py 追加）======"
        if _mark in base_content:
            base_content = base_content.split(_mark)[0].rstrip("\n") + "\n"
        with open(rep_path, "w", encoding="utf-8") as f:
            f.write(base_content.rstrip("\n") + "\n")
            f.write("\n# ====== 规格用例补充（08_规格用例补充.py 追加）======\n")
            import yaml

            section = {
                "curated_case_count": len(curated),
                "total_case_count": len(df),
                "enabled_case_count": int(df["is_enabled"].sum()),
                "branch_coverage_inference": branch_stats(curated),
                "spec_coverage": spec_coverage,
            }
            yaml.safe_dump(section, f, allow_unicode=True, sort_keys=False)

    # L2 / probe 覆盖报告（扩展件：负向与探测映射的机器可读留痕）
    import yaml

    with open(
        os.path.join(TESTCASE_DIR, f"{OP}_l2_coverage_report.yaml"),
        "w",
        encoding="utf-8",
    ) as f:
        yaml.safe_dump(
            {
                "level": "L2",
                "total_case_count": len(df_l2),
                "error_assertion_semantics": (
                    "call-level failure expected; "
                    "error codes per spec error_codes public contract; "
                    "null_input covered by op_host UT (not CSV-expressible)"
                ),
                "spec_boundary_negative_mapping": spec_coverage["boundary_conditions"][
                    "negative_raises_error"
                ],
                "dtype_not_supported_cases": [
                    f"{OP}_L2_neg_dtype_bf16_16x16",
                    f"{OP}_L2_neg_dtype_fp64_16x16",
                    f"{OP}_L2_neg_dtype_int32_16x16",
                ],
                "cases": [
                    {"name": c["testcase_name"], "remark": c["remark"]} for c in cur_l2
                ],
            },
            f,
            allow_unicode=True,
            sort_keys=False,
        )
    with open(
        os.path.join(PROBE_DIR, f"{OP}_probe_coverage_report.yaml"),
        "w",
        encoding="utf-8",
    ) as f:
        yaml.safe_dump(
            {
                "level": "probe",
                "total_case_count": len(df_probe),
                "governance": spec_coverage["pending_device_probes"]["governance"],
                "spec_probe_mapping": spec_coverage["pending_device_probes"]["cases"],
                "cases": [
                    {"name": c["testcase_name"], "remark": c["remark"]} for c in probes
                ],
            },
            f,
            allow_unicode=True,
            sort_keys=False,
        )

    # ── 5. 汇总 arch35 TTK 执行 CSV（L0+L1 启用用例 + L2/探测默认禁用）──
    all_rows = []
    for c in df_l0.to_dict("records"):
        all_rows.append(to_arch35_row(c))
    for c in df_l1.to_dict("records"):
        all_rows.append(to_arch35_row(c))
    for c in df_l2.to_dict("records"):
        r = to_arch35_row(c)
        r["is_enabled"] = 0  # kernel 模式不支持错误断言：错误断言运行期单独启用
        r["remark"] = (
            c["remark"] + "; kernel-mode disabled (enable in error-assertion runner)"
        )
        all_rows.append(r)
    for c in df_probe.to_dict("records"):
        all_rows.append(to_arch35_row(c))
    pd.DataFrame(all_rows)[ARCH35_COLS].to_csv(
        os.path.join(ARCH35_DIR, "ttk_kernel_l2_normalize_st.csv"), index=False
    )

    # ── 6. 摘要 ──
    print("=" * 70)
    print("l2_normalize 规格用例补充完成")
    print("=" * 70)
    print(f"L0  总数: {len(df_l0)}（脚本基线 {len(l0)} + 规格 {len(cur_l0)}）")
    print(f"L1  总数: {len(df_l1)}（脚本基线 {len(l1)} + 规格 {len(cur_l1)}）")
    print(f"L2  总数: {len(df_l2)}（负向断言）")
    print(f"探测 总数: {len(df_probe)}（pending_device_probe，is_enabled=0）")
    print(f"arch35 汇总 CSV: {len(all_rows)} 行")
    print("\n规格用例分支覆盖（典型口径推断）:")
    for k, v in sorted(branch_stats(cur_l0 + cur_l1).items()):
        print(f"  {k}: {v}")
    b_all = branch_stats(df_l0.to_dict("records") + df_l1.to_dict("records"))
    print("\n全量用例分支覆盖（含脚本基线，典型口径推断）:")
    for k, v in sorted(b_all.items()):
        print(f"  {k}: {v}")
    dyn_n = int(df_l1["remark"].str.contains("geir_dynamic").sum())
    det_n = int(df_l1["remark"].str.contains("determinism:").sum())
    print(f"\nGEIR 动态 shape 用例: {dyn_n}（is_enabled=0，GEIR 模式启用）")
    print(f"确定性复跑用例: {det_n}")


if __name__ == "__main__":
    main()
