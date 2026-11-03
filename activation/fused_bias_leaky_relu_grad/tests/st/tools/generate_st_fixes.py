# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""按 st-review 评审发现生成修改后的 FusedBiasLeakyReluGrad ST 套件。

原件只读：原始 CSV 逐行保留 testcase_name 与既有字段，仅按 dtype 补齐
precision_tolerances/absolute_precision；新增行使用独立 testcase_name 前缀。
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

SRC = Path("/mnt/workspace/gitCode/cann/st-cases/FusedBiasLeakyReluGrad/artifacts")
OUT = Path(__file__).resolve().parent / "out"

KERNEL_COLS = [
    "testcase_name",
    "op_name",
    "input_shapes",
    "input_dtypes",
    "input_formats",
    "output_shapes",
    "output_dtypes",
    "output_formats",
    "attributes",
    "input_data_ranges",
    "precision_tolerances",
    "absolute_precision",
    "is_enabled",
    "remark",
]
ACLNN_COLS = [
    "testcase_name",
    "api_name",
    "tensor_view_shapes",
    "tensor_dtypes",
    "tensor_formats",
    "scalar_dtypes",
    "attributes",
    "output_tensor_indexes",
    "precision_tolerances",
    "absolute_precision",
    "input_data_ranges",
    "scalar_data_ranges",
]

OP, API = "fused_bias_leaky_relu_grad", "aclnnFusedBiasLeakyReluGrad"
FP16, FP32 = "float16", "float32"
TOL = {FP16: "((0.001, 0.001),)", FP32: "((1e-05, 1e-05),)"}
ABS = "1e-08"
NS, SC = "0.2", "1.414213562373"

CROSS, FEAT_CROSS = "(-1, 1)", "(-10, 10)"
ALL_POS, ALL_NEG = "(0.01, 10)", "(-10, -0.01)"
ZERO, NZERO = "(0, 0)", "(-0.0, -0.0)"
NAN, INF, NINF = (
    '(float("nan"), float("nan"))',
    '(float("inf"), float("inf"))',
    '(float("-inf"), float("-inf"))',
)
F16_MAX, F16_60000 = "(65504.0, 65504.0)", "(60000.0, 60000.0)"
F16_MINNORM, F16_SUBN = (
    "(6.103515625e-05, 6.103515625e-05)",
    "(5.960464477539063e-08, 5.960464477539063e-08)",
)
F32_MAX, F32_MINNORM = (
    "(3.4028235e+38, 3.4028235e+38)",
    "(1.1754943508e-38, 1.1754943508e-38)",
)
F32_SUBN = "(1.4e-45, 1.4e-45)"
BOUND_MAX, BOUND_MIN = "(1e+38, 1e+38)", "(-1e+38, -1e+38)"


def kt(dim):
    return "(" + ", ".join(str(d) for d in dim) + ("," if len(dim) == 1 else "") + ")"


def kt_list(*dims):
    return "(" + ", ".join(kt(d) for d in dims) + ("," if len(dims) == 1 else "") + ")"


def at(dim):
    return "(" + "".join(f"{d}," for d in dim) + "),"


def at_list(*dims):
    return "(" + "".join(at(d) for d in dims) + ")"


def kdt(*names):
    return "(" + ", ".join(f"'{n}'" for n in names) + ")"


def adt(*names):
    return "(" + "".join(f"'{n}'," for n in names) + ")"


def fmt(count, kind="ND"):
    return "(" + ", ".join(f"'{kind}'" for _ in range(count)) + ")"


def afmt(count, kind="ND"):
    return "(" + "".join(f"'{kind}'," for _ in range(count)) + ")"


def kranges(*items):
    return "(" + ", ".join(items) + ")"


def aranges(*items):
    return "(" + "".join(f"{item}," for item in items) + ")"


def kattrs(negative_slope=NS, scale=SC):
    return "{'negative_slope': %s, 'scale': %s}" % (negative_slope, scale)


def aattrs(negative_slope=NS, scale=SC):
    return json.dumps({"negativeSlope": float(negative_slope), "scale": float(scale)})


def kernel(
    name,
    y,
    f,
    dtype,
    y_range,
    f_range,
    remark,
    attrs=None,
    out=None,
    in_fmt=None,
    in_dtypes=None,
    out_dtypes=None,
    inputs=None,
    ranges=None,
):
    dims = inputs if inputs is not None else (y, f)
    value_ranges = ranges if ranges is not None else [y_range, f_range]
    return {
        "testcase_name": name,
        "op_name": OP,
        "input_shapes": kt_list(*dims),
        "input_dtypes": kdt(*(in_dtypes or [dtype] * len(dims))),
        "input_formats": in_fmt or fmt(len(dims)),
        "output_shapes": kt_list(out if out is not None else f),
        "output_dtypes": out_dtypes or kdt(dtype),
        "output_formats": fmt(1),
        "attributes": kattrs() if attrs is None else attrs,
        "input_data_ranges": kranges(*value_ranges),
        "precision_tolerances": TOL[dtype],
        "absolute_precision": ABS,
        "is_enabled": "True",
        "remark": remark,
    }


def aclnn(
    name,
    y,
    f,
    dtype,
    y_range,
    f_range,
    remark,
    attrs=None,
    out=None,
    tensor_fmt=None,
    tensor_dtypes=None,
):
    return {
        "testcase_name": name,
        "api_name": API,
        "tensor_view_shapes": at_list(y, f, out if out is not None else f),
        "tensor_dtypes": tensor_dtypes or adt(dtype, dtype, dtype),
        "tensor_formats": tensor_fmt if tensor_fmt is not None else "",
        "scalar_dtypes": "",
        "attributes": aattrs() if attrs is None else attrs,
        "output_tensor_indexes": "(2,)",
        "precision_tolerances": TOL[dtype],
        "absolute_precision": ABS,
        "input_data_ranges": aranges(y_range, f_range),
        "scalar_data_ranges": "",
    }


RANK_DIMS = [
    (7,),
    (4, 8),
    (2, 3, 4),
    (2, 3, 4, 5),
    (2, 3, 4, 5, 6),
    (1, 2, 4, 1, 2, 4),
    (2, 1, 2, 1, 2, 1, 2),
    (1, 2, 1, 1, 2, 1, 2, 2),
]


def bcast(y, f):
    import numpy

    return tuple(numpy.broadcast_shapes(y, f))


def kernel_l0():
    rows, n = [], 0

    def add(*args, **kwargs):
        nonlocal n
        n += 1
        rows.append(kernel(f"fblrg_l0_{n:03d}", *args, **kwargs))

    add((4, 8), (4, 8), FP16, CROSS, FEAT_CROSS, "L0 门槛：fp16 同 shape 基础路径")
    add((4, 8), (4, 8), FP32, CROSS, FEAT_CROSS, "L0 门槛：fp32 同 shape 基础路径")
    add((), (2, 3), FP16, CROSS, FEAT_CROSS, "L0 边界：0D y_grad 标量广播")
    add(
        (2, 3), (), FP32, CROSS, FEAT_CROSS, "L0 边界：0D features 标量广播", out=(2, 3)
    )
    add(
        (0, 3),
        (0, 3),
        FP32,
        CROSS,
        FEAT_CROSS,
        "L0 边界：空 Tensor 输出空（HandleEmptyTensor）",
    )
    add(
        (4, 8),
        (4, 8),
        FP16,
        CROSS,
        ALL_POS,
        "L0 分支：features 全正，x_grad=scale*y_grad",
    )
    add(
        (4, 8),
        (4, 8),
        FP16,
        CROSS,
        ALL_NEG,
        "L0 分支：features 全负，x_grad=scale*negative_slope*y_grad",
    )
    add((4, 8), (4, 8), FP32, CROSS, ZERO, "L0 分支：features 精确 +0.0 归负半轴")
    add((4, 8), (4, 8), FP32, CROSS, NZERO, "L0 分支：features 精确 -0.0 符号位边界")
    add(
        (4, 8),
        (4, 8),
        FP16,
        CROSS,
        FEAT_CROSS,
        "L0 退化：negative_slope=0 等价 ReLU 反向",
        attrs=kattrs("0.0", "1.0"),
    )
    add(
        (4, 8),
        (4, 8),
        FP16,
        CROSS,
        FEAT_CROSS,
        "L0 退化：negative_slope=1 等价线性反向",
        attrs=kattrs("1.0", "1.0"),
    )
    add(
        (4, 8),
        (4, 8),
        FP32,
        CROSS,
        FEAT_CROSS,
        "L0 退化：scale=0 输出全零",
        attrs=kattrs(NS, "0.0"),
    )
    add(
        (4, 8),
        (4, 8),
        FP32,
        CROSS,
        FEAT_CROSS,
        "L0 默认属性：attributes 省略走 OpDef 默认 0.2/sqrt(2)",
        attrs="",
    )
    for i, dim in enumerate(RANK_DIMS, start=1):
        add(
            dim,
            dim,
            FP32,
            CROSS,
            FEAT_CROSS,
            f"L0 维度边界：rank {i}（spec rank_range=[0,8]）",
        )
    add(
        (4, 8),
        (4, 8),
        FP16,
        F16_60000,
        FEAT_CROSS,
        "L0 极端：fp16 上溢边界 60000.0（spec E6）",
    )
    add((4, 8), (4, 8), FP16, F16_MINNORM, FEAT_CROSS, "L0 极端：fp16 最小正规数 2^-14")
    add((4, 8), (4, 8), FP16, F16_SUBN, FEAT_CROSS, "L0 极端：fp16 次正规数 2^-24")
    add((4, 8), (4, 8), FP32, CROSS, NAN, "L0 极端：features 含 NaN（spec E2）")
    add((4, 8), (4, 8), FP16, INF, FEAT_CROSS, "L0 极端：y_grad 含 +Inf（spec E3）")
    return rows


def kernel_l1_extra():
    rows = []
    broadcasts = [
        ((1, 4), (3, 4), FP16),
        ((1, 4), (3, 4), FP32),
        ((5,), (3, 5), FP32),
        ((2, 1, 4, 1), (2, 3, 4, 5), FP16),
        ((1, 1, 5), (2, 4, 5), FP32),
        ((), (4, 8), FP16),
        ((4, 8), (), FP32),
        ((1, 1, 7), (3, 4, 7), FP32),
        ((1, 1, 4), (2, 5, 4), FP16),
        ((2, 3, 4, 5, 6), (1, 1, 1, 1, 6), FP32),
        ((4096, 1), (4096, 256), FP16),
        ((1, 8192), (1024, 8192), FP32),
    ]
    for i, (y, f, dtype) in enumerate(broadcasts, start=1):
        rows.append(
            kernel(
                f"fblrg_bcast_{i:03d}",
                y,
                f,
                dtype,
                CROSS,
                FEAT_CROSS,
                f"L1 广播：y_grad{y} × features{f}，覆盖 ComputeStrides stride=0 与 CopyInBrc 随路广播分支",
                out=bcast(y, f),
            )
        )
    for i, dim in enumerate(RANK_DIMS[5:], start=1):
        rows.append(
            kernel(
                f"fblrg_rank_{i:03d}",
                dim,
                dim,
                FP32 if i % 2 else FP16,
                CROSS,
                FEAT_CROSS,
                f"L1 维度：rank {len(dim)} 高维模板与 NDDMA 逐段搬运分支",
            )
        )
    for i, (y, f) in enumerate(
        [((0, 3), (0, 3)), ((0,), (0,)), ((2, 0, 4), (2, 1, 4))], start=1
    ):
        rows.append(
            kernel(
                f"fblrg_empty_{i:03d}",
                y,
                f,
                FP32,
                CROSS,
                FEAT_CROSS,
                "L1 边界：含 0 维度 shape，覆盖 isEmpty→HandleEmptyTensor 分支",
                out=bcast(y, f),
            )
        )
    bigs = [
        (
            (4096, 4096),
            FP32,
            "16.7M 元素 fp32，超过 per_buf_elems，触发 MultiCoreSplit 多核分派",
        ),
        ((4097, 4095), FP32, "非整除元素数，触发核间均分余数与尾核分支"),
        ((8192, 8192), FP16, "67M 元素 fp16，多核多轮整轮/尾轮分支"),
        ((16, 1024, 1024), FP32, "三维大 shape，outer×inner 切分"),
        ((1000, 1000, 11), FP32, "inner=11 余数切分，尾块长度非整块"),
        ((8388608,), FP32, "1D 大 shape，单轴切分与尾块搬运"),
        ((1048577,), FP16, "刚过 1M 元素，切分阈值两侧取样"),
        ((4096, 4096), FP16, "16.7M 元素 fp16，dtype×多核交叉"),
    ]
    for i, (dim, dtype, why) in enumerate(bigs, start=1):
        rows.append(
            kernel(
                f"fblrg_big_{i:03d}",
                dim,
                dim,
                dtype,
                CROSS,
                FEAT_CROSS,
                f"L1 大 shape：{why}",
            )
        )
    values = [
        (FP16, F16_MAX, FEAT_CROSS, "L1 值域：fp16 类型最大值 65504.0"),
        (FP16, F16_MINNORM, FEAT_CROSS, "L1 值域：fp16 最小正规数"),
        (FP16, F16_SUBN, FEAT_CROSS, "L1 值域：fp16 次正规数 (0, 2^-14)"),
        (FP32, F32_MAX, FEAT_CROSS, "L1 值域：fp32 类型最大值"),
        (FP32, F32_MINNORM, FEAT_CROSS, "L1 值域：fp32 最小正规数"),
        (FP32, F32_SUBN, FEAT_CROSS, "L1 值域：fp32 次正规数"),
        (FP32, ZERO, FEAT_CROSS, "L1 值域：y_grad 精确 0（spec E4 输出全零）"),
        (FP32, NZERO, ZERO, "L1 值域：y_grad -0.0 且 features +0.0 符号位组合"),
        (FP16, NAN, CROSS, "L1 值域：y_grad 含 NaN（spec E1）"),
        (FP32, INF, ALL_NEG, "L1 值域：y_grad +Inf × features 全负"),
        (FP32, NINF, ALL_POS, "L1 值域：y_grad -Inf × features 全正"),
        (FP16, CROSS, NAN, "L1 值域：features 含 NaN 仅影响 mask 选择"),
        (FP32, ALL_POS, ALL_NEG, "L1 值域：y_grad 全正 × features 全负"),
    ]
    for i, (dtype, y_range, f_range, why) in enumerate(values, start=1):
        rows.append(
            kernel(f"fblrg_val_{i:03d}", (4, 8), (4, 8), dtype, y_range, f_range, why)
        )
    rows.append(
        kernel(
            "fblrg_attr_001",
            (4, 8),
            (4, 8),
            FP32,
            CROSS,
            FEAT_CROSS,
            "L1 属性边界：negative_slope=+1e38 落在声明域内上界",
            attrs=kattrs("1e+38", "1.0"),
        )
    )
    rows.append(
        kernel(
            "fblrg_attr_002",
            (4, 8),
            (4, 8),
            FP32,
            CROSS,
            FEAT_CROSS,
            "L1 属性边界：scale=-1e38 落在声明域内下界",
            attrs=kattrs("0.2", "-1e+38"),
        )
    )
    rows.append(
        kernel(
            "fblrg_attr_003",
            (4, 8),
            (4, 8),
            FP16,
            CROSS,
            FEAT_CROSS,
            "L1 默认属性等价：attributes 省略，结果应与显式 0.2/sqrt(2) 一致",
            attrs="",
        )
    )
    rows.append(
        kernel(
            "fblrg_attr_004",
            (4, 8),
            (4, 8),
            FP32,
            CROSS,
            FEAT_CROSS,
            "L1 属性退化：negative_slope=0 且 scale=0 同时退化",
            attrs=kattrs("0.0", "0.0"),
        )
    )
    return rows


def kernel_l2():
    return [
        kernel(
            "fblrg_l2_001",
            (2, 3),
            (2, 3),
            FP32,
            CROSS,
            CROSS,
            "L2 拒绝：y_grad float16 与 features float32 dtype 不一致，预期 dtype_not_supported",
            in_dtypes=[FP16, FP32],
        ),
        kernel(
            "fblrg_l2_002",
            (2, 3),
            (2, 3),
            FP32,
            CROSS,
            CROSS,
            "L2 能力探测：fp64 在 spec.yaml dtype_set 中但 REQUIREMENTS §4.3 声明 kernel 不实现，预期按 dtype_not_supported 拒绝",
            in_dtypes=["float64", "float64"],
            out_dtypes=kdt("float64"),
        ),
        kernel(
            "fblrg_l2_003",
            (2, 3),
            (2, 3),
            FP32,
            CROSS,
            CROSS,
            "L2 能力探测：bfloat16 支持状态资料冲突（spec 列入、OpDef 未注册），预期拒绝或按实现能力记录",
            in_dtypes=["bfloat16", "bfloat16"],
            out_dtypes=kdt("bfloat16"),
        ),
        kernel(
            "fblrg_l2_004",
            (1, 1, 1, 1, 1, 1, 1, 1, 1),
            (1, 1, 1, 1, 1, 1, 1, 1, 1),
            FP32,
            CROSS,
            CROSS,
            "L2 拒绝：rank 9 超出公开契约 rank_range=[0,8]",
        ),
        kernel(
            "fblrg_l2_005",
            (2, 3),
            (2, 4),
            FP32,
            CROSS,
            CROSS,
            "L2 拒绝：shape 不满足 numpy 广播，预期 shape_mismatch",
            out=(2, 4),
        ),
        kernel(
            "fblrg_l2_006",
            (0, 3),
            (2, 3),
            FP32,
            CROSS,
            CROSS,
            "L2 拒绝：0 维与 2 维不可广播，预期 shape_mismatch",
            out=(2, 3),
        ),
        kernel(
            "fblrg_l2_007",
            (2, 3),
            (2, 3),
            FP32,
            CROSS,
            CROSS,
            "L2 拒绝：输出 shape 与广播结果不一致（合法输入但声明 x_grad=(4,5)），预期 InferShape shape_mismatch",
            out=(4, 5),
        ),
        kernel(
            "fblrg_l2_008",
            (2, 3),
            (2, 3),
            FP32,
            CROSS,
            CROSS,
            "L2 拒绝：非 ND 存储格式 FRACTAL_NZ 不在公开契约声明内",
            in_fmt=fmt(2, kind="FRACTAL_NZ"),
        ),
        kernel(
            "fblrg_l2_009",
            (2, 3),
            (2, 3),
            FP32,
            CROSS,
            CROSS,
            "L2 拒绝：negative_slope=1e39 超出 float_in_range [-1e38, 1e38]",
            attrs=kattrs("1e+39", "1.0"),
        ),
        kernel(
            "fblrg_l2_010",
            (2, 3),
            (2, 3),
            FP32,
            CROSS,
            CROSS,
            "L2 拒绝：scale=+Inf 超出 float_in_range 声明域",
            attrs=kattrs(NS, 'float("inf")'),
        ),
        kernel(
            "fblrg_l2_011",
            (2, 3),
            (2, 3),
            FP32,
            CROSS,
            CROSS,
            "L2 拒绝：negative_slope=NaN 属声明域外，预期拒绝或按实现诊断记录",
            attrs=kattrs('float("nan")', "1.0"),
        ),
        kernel(
            "fblrg_l2_012",
            (2, 3),
            (2, 3),
            FP32,
            CROSS,
            CROSS,
            "L2 拒绝：输出 dtype 与 y_grad 不一致，违反 x_grad.dtype=y_grad.dtype 约束",
            out_dtypes=kdt(FP16),
        ),
    ]


def aclnn_l0():
    rows, n = [], 0

    def add(*args, **kwargs):
        nonlocal n
        n += 1
        rows.append(aclnn(f"aclnnFusedBiasLeakyReluGrad_L0_{n:03d}", *args, **kwargs))

    add((4, 8), (4, 8), FP16, CROSS, FEAT_CROSS, "L0 门槛：fp16 同 shape 基础路径")
    add((4, 8), (4, 8), FP32, CROSS, FEAT_CROSS, "L0 门槛：fp32 同 shape 基础路径")
    add((), (2, 3), FP16, CROSS, FEAT_CROSS, "L0 边界：0D y_grad 标量广播（B2）")
    add(
        (2, 3), (), FP32, CROSS, FEAT_CROSS, "L0 边界：0D features 标量广播", out=(2, 3)
    )
    add((1, 4), (3, 4), FP32, CROSS, FEAT_CROSS, "L0 广播：含 size=1 维度（B3）")
    add((1, 5), (2, 3, 5), FP16, CROSS, FEAT_CROSS, "L0 广播：ndim 不同（S3）")
    add((0, 3), (0, 3), FP32, CROSS, FEAT_CROSS, "L0 边界：空 Tensor 输出空（B4）")
    add((4, 8), (4, 8), FP16, CROSS, ALL_POS, "L0 分支：features 全正（B6）")
    add((4, 8), (4, 8), FP16, CROSS, ALL_NEG, "L0 分支：features 全负（B7）")
    add((4, 8), (4, 8), FP32, CROSS, ZERO, "L0 分支：features 精确 +0.0 归负半轴（B8）")
    add((4, 8), (4, 8), FP32, CROSS, NZERO, "L0 分支：features 精确 -0.0 符号位边界")
    add(
        (4, 8),
        (4, 8),
        FP16,
        CROSS,
        FEAT_CROSS,
        "L0 退化：negative_slope=0（B9）",
        attrs=aattrs("0.0", "1.0"),
    )
    add(
        (4, 8),
        (4, 8),
        FP16,
        CROSS,
        FEAT_CROSS,
        "L0 退化：negative_slope=1（B10）",
        attrs=aattrs("1.0", "1.0"),
    )
    add(
        (4, 8),
        (4, 8),
        FP32,
        CROSS,
        FEAT_CROSS,
        "L0 退化：scale=0 输出全零（B11）",
        attrs=aattrs(NS, "0.0"),
    )
    add(
        (4, 8),
        (4, 8),
        FP32,
        CROSS,
        FEAT_CROSS,
        "L0 默认属性：attributes 省略走接口默认 0.2/sqrt(2)",
        attrs="{}",
    )
    for i, dim in enumerate(RANK_DIMS, start=1):
        add(
            dim,
            dim,
            FP32,
            CROSS,
            FEAT_CROSS,
            f"L0 维度边界：rank {i}（spec rank_range=[0,8]）",
        )
    add(
        (4, 8),
        (4, 8),
        FP16,
        F16_60000,
        FEAT_CROSS,
        "L0 极端：fp16 上溢边界 60000.0（E6）",
    )
    add((4, 8), (4, 8), FP16, F16_SUBN, FEAT_CROSS, "L0 极端：fp16 次正规数 2^-24")
    add((4, 8), (4, 8), FP32, CROSS, NAN, "L0 极端：features 含 NaN（E2）")
    add((4, 8), (4, 8), FP16, INF, FEAT_CROSS, "L0 极端：y_grad 含 +Inf（E3）")
    return rows


def aclnn_l1_extra():
    rows = [
        aclnn(
            "aclnnFusedBiasLeakyReluGrad_L1_FIX_001",
            (4, 8),
            (4, 8),
            FP32,
            NZERO,
            NZERO,
            "补齐 -0.0：y_grad 与 features 同时取精确 -0.0，验证符号位与负半轴分支（评审 F2）",
        ),
        aclnn(
            "aclnnFusedBiasLeakyReluGrad_L1_FIX_002",
            (4, 8),
            (4, 8),
            FP32,
            CROSS,
            NZERO,
            "补齐 -0.0：features 精确 -0.0 归入负半轴，y_grad 跨零（评审 F2）",
        ),
        aclnn(
            "aclnnFusedBiasLeakyReluGrad_L1_FIX_003",
            (4, 8),
            (4, 8),
            FP16,
            F16_SUBN,
            FEAT_CROSS,
            "补齐次正规：fp16 2^-24 落在 (0, 最小正规数) 区间（评审 F4）",
        ),
        aclnn(
            "aclnnFusedBiasLeakyReluGrad_L1_FIX_004",
            (4, 8),
            (4, 8),
            FP32,
            F32_SUBN,
            FEAT_CROSS,
            "补齐次正规：fp32 1.4e-45 最小次正规数（评审 F4）",
        ),
        aclnn(
            "aclnnFusedBiasLeakyReluGrad_L1_FIX_005",
            (4, 8),
            (4, 8),
            FP16,
            F16_SUBN,
            ALL_POS,
            "补齐次正规：fp16 最小次正规 2^-24 × features 全正分支交叉（评审 F4）",
        ),
        aclnn(
            "aclnnFusedBiasLeakyReluGrad_L1_FIX_006",
            (4, 8),
            (4, 8),
            FP32,
            CROSS,
            FEAT_CROSS,
            "补齐属性边界：negative_slope=+1e38 声明域内上界（评审 SCALAR_BOUNDS）",
            attrs=aattrs("1e+38", "1.0"),
        ),
        aclnn(
            "aclnnFusedBiasLeakyReluGrad_L1_FIX_007",
            (4, 8),
            (4, 8),
            FP32,
            CROSS,
            FEAT_CROSS,
            "补齐属性边界：scale=-1e38 声明域内下界（评审 SCALAR_BOUNDS）",
            attrs=aattrs("0.2", "-1e+38"),
        ),
        aclnn(
            "aclnnFusedBiasLeakyReluGrad_L1_FIX_008",
            (4, 8),
            (4, 8),
            FP32,
            CROSS,
            FEAT_CROSS,
            "补齐默认属性等价：attributes 省略，应与显式 0.2/sqrt(2) 结果一致（评审 ATTR_DEFAULT）",
            attrs="{}",
        ),
        aclnn(
            "aclnnFusedBiasLeakyReluGrad_L1_FIX_009",
            (1, 2, 1, 1, 2, 1, 1, 1),
            (3, 2, 5, 6, 2, 1, 3, 4),
            FP32,
            CROSS,
            FEAT_CROSS,
            "补齐 rank8 广播组合：aclnn 通路 rank 上限与 ndim 不同交叉",
            out=bcast((1, 2, 1, 1, 2, 1, 1, 1), (3, 2, 5, 6, 2, 1, 3, 4)),
        ),
        aclnn(
            "aclnnFusedBiasLeakyReluGrad_L1_FIX_010",
            (0, 3),
            (2, 0, 3),
            FP32,
            CROSS,
            FEAT_CROSS,
            "补齐空张量广播：含 0 维度与 ndim 不同交叉，输出仍为空",
            out=bcast((0, 3), (2, 0, 3)),
        ),
        aclnn(
            "aclnnFusedBiasLeakyReluGrad_L1_FIX_011",
            (4096, 4096),
            (1, 4096),
            FP32,
            CROSS,
            FEAT_CROSS,
            "补齐大 shape 广播：16.7M 元素输出，覆盖多核与广播交叉",
            out=bcast((4096, 4096), (1, 4096)),
        ),
        aclnn(
            "aclnnFusedBiasLeakyReluGrad_L1_FIX_012",
            (8388608,),
            (8388608,),
            FP16,
            CROSS,
            FEAT_CROSS,
            "补齐大 shape：1D 8.4M 元素 fp16，超出单核 UB 容量",
        ),
    ]
    return rows


def aclnn_l2():
    return [
        aclnn(
            "aclnnFusedBiasLeakyReluGrad_L2_001",
            (2, 3),
            (2, 4),
            FP32,
            CROSS,
            CROSS,
            "L2 拒绝：shape 不满足 numpy 广播，预期 shape_mismatch",
        ),
        aclnn(
            "aclnnFusedBiasLeakyReluGrad_L2_002",
            (3, 4),
            (2, 3, 4),
            FP32,
            CROSS,
            CROSS,
            "L2 拒绝：ndim 不同且尾轴冲突（3,4 与 2,3,4 不可广播），预期 shape_mismatch",
            out=(2, 3, 4),
        ),
        aclnn(
            "aclnnFusedBiasLeakyReluGrad_L2_003",
            (0, 3),
            (2, 3),
            FP32,
            CROSS,
            CROSS,
            "L2 拒绝：0 维与 2 维不可广播，预期 shape_mismatch",
        ),
        aclnn(
            "aclnnFusedBiasLeakyReluGrad_L2_004",
            (2, 3),
            (2, 3),
            FP32,
            CROSS,
            CROSS,
            "L2 拒绝：y_grad fp16 与 features fp32 dtype 不一致，预期 dtype_not_supported",
            tensor_dtypes=adt(FP16, FP32, FP32),
        ),
        aclnn(
            "aclnnFusedBiasLeakyReluGrad_L2_005",
            (2, 3),
            (2, 3),
            FP32,
            CROSS,
            CROSS,
            "L2 能力探测：fp64 资料冲突（spec 列入 dtype_set，REQUIREMENTS §4.3 声明不实现）",
            tensor_dtypes=adt("float64", "float64", "float64"),
        ),
        aclnn(
            "aclnnFusedBiasLeakyReluGrad_L2_006",
            (2, 3),
            (2, 3),
            FP32,
            CROSS,
            CROSS,
            "L2 能力探测：bfloat16 资料冲突（spec 列入 dtype_set，OpDef 未注册）",
            tensor_dtypes=adt("bfloat16", "bfloat16", "bfloat16"),
        ),
        aclnn(
            "aclnnFusedBiasLeakyReluGrad_L2_007",
            (1, 1, 1, 1, 1, 1, 1, 1, 1),
            (1, 1, 1, 1, 1, 1, 1, 1, 1),
            FP32,
            CROSS,
            CROSS,
            "L2 拒绝：rank 9 超出 rank_range=[0,8]",
        ),
        aclnn(
            "aclnnFusedBiasLeakyReluGrad_L2_008",
            (2, 3),
            (2, 3),
            FP32,
            CROSS,
            CROSS,
            "L2 拒绝：非 ND format（NCHW）不在公开契约声明内",
            tensor_fmt=afmt(3, kind="NCHW"),
        ),
        aclnn(
            "aclnnFusedBiasLeakyReluGrad_L2_009",
            (2, 3),
            (2, 3),
            FP32,
            CROSS,
            CROSS,
            "L2 拒绝：negative_slope=1e39 超出 float_in_range [-1e38, 1e38]",
            attrs=aattrs("1e+39", "1.0"),
        ),
        aclnn(
            "aclnnFusedBiasLeakyReluGrad_L2_010",
            (2, 3),
            (2, 3),
            FP32,
            CROSS,
            CROSS,
            "L2 拒绝：scale=-1e39 超出声明域",
            attrs=aattrs("0.2", "-1e+39"),
        ),
        # L2_011/L2_012 保留编号不生成：aclnn attributes 列按严格 JSON 解析，
        # Infinity/NaN 无法声明（ValueError: Invalid value ... for dict），
        # 该两个特殊值由 kernel 通路 fblrg_l2_010/fblrg_l2_011 覆盖。
        aclnn(
            "aclnnFusedBiasLeakyReluGrad_L2_013",
            (2, 3),
            (2, 3),
            FP32,
            CROSS,
            CROSS,
            "L2 拒绝：输出 tensor_dtypes[2] 与输入不一致，违反 x_grad.dtype=y_grad.dtype",
            tensor_dtypes=adt(FP32, FP32, FP16),
        ),
        aclnn(
            "aclnnFusedBiasLeakyReluGrad_L2_014",
            (2, 3),
            (2, 3),
            FP32,
            CROSS,
            CROSS,
            "L2 拒绝：输出视图 (4,5) 与广播结果 (2,3) 不一致，预期 InferShape shape_mismatch",
            out=(4, 5),
        ),
    ]


def write(name, cols, rows):
    path = OUT / name
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)
    return path, len(rows)


def fill_aclnn_tolerances(rows):
    """按 dtype 补齐 aclnn 套件的逐例容差（评审 values-oracle:F3）。"""
    fixed = 0
    for row in rows:
        dtype = row["tensor_dtypes"].split(",")[0].strip("'() ")
        if not row["precision_tolerances"]:
            row["precision_tolerances"] = TOL[dtype]
            row["absolute_precision"] = ABS
            fixed += 1
    return fixed


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    receipts = []

    l1_rows, l1_cols = read_source("aclnnFusedBiasLeakyReluGrad_l1_functional.csv")
    wb_rows, wb_cols = read_source("aclnnFusedBiasLeakyReluGrad_whitebox.csv")
    k_rows, k_cols = read_source("fused_bias_leaky_relu_grad_kernel_100.csv")
    assert l1_cols == wb_cols == ACLNN_COLS, f"aclnn 原件列变化: {l1_cols}"
    assert k_cols == KERNEL_COLS, f"kernel 原件列变化: {k_cols}"
    fixed_l1 = fill_aclnn_tolerances(l1_rows)
    fixed_wb = fill_aclnn_tolerances(wb_rows)

    receipts.append(
        write("aclnnFusedBiasLeakyReluGrad_l0_functional.csv", ACLNN_COLS, aclnn_l0())
    )
    receipts.append(
        write(
            "aclnnFusedBiasLeakyReluGrad_l1_functional.csv",
            ACLNN_COLS,
            l1_rows + aclnn_l1_extra(),
        )
    )
    receipts.append(
        write("aclnnFusedBiasLeakyReluGrad_whitebox.csv", ACLNN_COLS, wb_rows)
    )
    receipts.append(
        write("aclnnFusedBiasLeakyReluGrad_l2_exception.csv", ACLNN_COLS, aclnn_l2())
    )
    receipts.append(
        write("fused_bias_leaky_relu_grad_kernel_l0.csv", KERNEL_COLS, kernel_l0())
    )
    receipts.append(
        write(
            "fused_bias_leaky_relu_grad_kernel_l1.csv",
            KERNEL_COLS,
            k_rows + kernel_l1_extra(),
        )
    )
    receipts.append(
        write(
            "fused_bias_leaky_relu_grad_kernel_l2_exception.csv",
            KERNEL_COLS,
            kernel_l2(),
        )
    )

    for path, count in receipts:
        print(f"{path.name}: {count} rows")
    print(
        f"tolerance filled: aclnn L1 {fixed_l1}/{len(l1_rows)}, whitebox {fixed_wb}/{len(wb_rows)}"
    )


def read_source(name):
    with open(SRC / name, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        return list(reader), reader.fieldnames


if __name__ == "__main__":
    main()
