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
"""AddLayerNormQuantV2 (arch35/ascend950) TTK 用例生成器。

生成 kernel 泛化集 / aclnn 集 / geir 集（同一覆盖画像），列为 TTK 标准 26 列。
覆盖画像：dtype(fp16/bf16/fp32) × quant_mode(static-dynamic) × div_mode
          × bias(none/elewise/broadcast) × scales(单/双) × shape(rank/cols 跨 full-load-welford)。
"""

import ast
import csv
import os

HDR = [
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

ND9 = "['ND', 'ND', 'ND', 'ND', 'ND', 'ND', 'ND', 'ND', 'ND']"
ND6 = "['ND', 'ND', 'ND', 'ND', 'ND', 'ND']"


def shape_product(shape):
    p = 1
    for d in shape:
        p *= d
    return p


def make_case(
    idx,
    dtype,
    quant_mode,
    div_mode,
    bias_mode,
    scales_mode,
    x_shape,
    gamma_shape,
    enabled=True,
    remark="",
):
    """bias_mode: none|elewise|broadcast ; scales_mode: none|one|gamma|dual"""
    lead = x_shape[:-1]
    assert shape_product(gamma_shape) == x_shape[-1] or gamma_shape == [1]

    bias = (
        x_shape
        if bias_mode == "elewise"
        else ([x_shape[-1]] if bias_mode == "broadcast" else None)
    )
    s1 = None
    s2 = None
    if scales_mode in ("one",):
        s1 = [1]
    elif scales_mode in ("gamma", "dual"):
        s1 = list(gamma_shape)
    if scales_mode == "dual":
        s2 = list(gamma_shape if scales_mode == "dual" else [1])

    zp1 = list(s1) if (quant_mode == "static" and s1 is not None) else None
    zp2 = list(s2) if (quant_mode == "static" and s2 is not None) else None

    inputs = [
        list(x_shape),
        list(x_shape),
        list(gamma_shape),
        list(gamma_shape),
        bias,
        s1,
        s2,
        zp1,
        zp2,
    ]
    in_dtypes = [dtype] * 9

    is_dyn = quant_mode == "dynamic"
    if is_dyn:
        out_scale_shape = list(lead)
        if not out_scale_shape:
            out_scale_shape = [1]
        y2 = list(x_shape) if s2 is not None else [1]
        os2 = list(out_scale_shape) if s2 is not None else [1]
    else:
        out_scale_shape = [1]
        y2 = list(x_shape) if s2 is not None else [1]
        os2 = [1]

    outputs = [
        list(x_shape),
        y2,
        list(x_shape),
        list(x_shape),
        list(out_scale_shape),
        os2,
    ]
    out_dtypes = ["int8", "int8", dtype, dtype, "float32", "float32"]

    attrs = (
        "{'quant_mode': '%s', 'epsilon': 1e-05, 'additional_output': True, 'div_mode': %s}"
        % (quant_mode, "True" if div_mode else "False")
    )
    # 逐输入取值域：scales 需远离 0（static div 模式下 y/scale 会被近零 scale 放大，产生无意义的
    # 1 LSB 级量化抖动，属测试取值域问题而非内核缺陷）；gamma 同理避免近零。
    RNG = {
        0: "[-1, 1]",
        1: "[-1, 1]",
        2: "[0.5, 2]",
        3: "[0, 1]",
        4: "[0, 1]",
        5: "[0.5, 2]",
        6: "[0.5, 2]",
        7: "[-1, 1]",
        8: "[-1, 1]",
    }
    ranges = (
        "["
        + ", ".join([RNG[i] if inputs[i] is not None else "[0, 1]" for i in range(9)])
        + "]"
    )
    # 逐输出绝对容差：契约上 undefined 的输出（static 的 out_scales1/2；dynamic 无 scales2 时的 out_scales2）
    # 放宽；int8 给 1 LSB；浮点按输入 dtype 取 ~1 ULP 量级。
    ftol = {"float16": 3e-3, "bfloat16": 2e-2, "float32": 1e-4}[dtype]
    ap = []
    for i, d in enumerate(out_dtypes):
        undef = (i == 5 and is_dyn and s2 is None) or (not is_dyn and i in (4, 5))
        ap.append(1e9 if undef else (1.0 if d == "int8" else ftol))
    abs_prec = "(" + ",".join(repr(x) for x in ap) + ")"
    name = "alnqv2_%04d_%s_%s_%s_%s_%s_%s" % (
        idx,
        dtype,
        quant_mode,
        ("div" if div_mode else "mul"),
        bias_mode,
        scales_mode,
        "x".join(str(d) for d in x_shape),
    )
    row = [
        name,
        "UNKNOWN",
        "add_layer_norm_quant_v2",
        str(inputs),
        str(in_dtypes),
        ND9,
        str(outputs),
        str(out_dtypes),
        ND6,
        str(inputs),
        ND9,
        str(outputs),
        ND6,
        attrs,
        ranges,
        "",
        abs_prec,
        "()",
        "()",
        (1 if enabled else 0),
        remark,
        "",
        0,
        "",
        "()",
        "()",
    ]
    return row


def build_kernel_cases():
    cases = []
    idx = 0
    # dtype × mode × div
    dtypes = ["float16", "bfloat16", "float32"]
    for dtype in dtypes:
        modes = [("static", True), ("static", False)]
        if dtype != "float32":  # dynamic 不支持 fp32
            modes.append(("dynamic", True))
        for quant_mode, div_mode in modes:
            for bias_mode in ("none", "elewise", "broadcast"):
                # 注：per-tensor（scales shape [1]）在 arch35 上被共享 tiling 拒绝（与兄弟算子 V1 一致），
                # 属 A5 已知差异，故本集只覆盖 per-channel(gamma) / dual。
                for scales_mode in ("gamma", "dual"):
                    # 只有 shapes 的一小撮代表形状，避免组合爆炸
                    for lead, cols in [((8,), 256), ((2, 4), 1024)]:
                        cols = 512 if dtype == "float32" else cols
                        x_shape = list(lead) + [cols]
                        gamma_shape = [cols]
                        cases.append(
                            make_case(
                                idx,
                                dtype,
                                quant_mode,
                                div_mode,
                                bias_mode,
                                scales_mode,
                                x_shape,
                                gamma_shape,
                            )
                        )
                        idx += 1
    return cases


def build_shape_cases():
    """跨 full-load / welford 的列长与 rank 画像。"""
    cases = []
    idx = 100000
    for dtype, quant_mode in [
        ("float16", "static"),
        ("float16", "dynamic"),
        ("bfloat16", "dynamic"),
        ("bfloat16", "static"),
    ]:
        for lead, cols in [
            ((16,), 64),
            ((16,), 128),
            ((16,), 512),
            ((16,), 4096),
            ((16,), 16384),
            ((16,), 32768),
            ((4, 2), 8192),
            ((2, 3, 5), 1024),
            ((2, 2, 2, 8), 768),
            ((1,), 8192),
            ((64,), 2048),
        ]:
            for scales_mode in ("gamma",):
                cases.append(
                    make_case(
                        idx,
                        dtype,
                        quant_mode,
                        True,
                        "none",
                        scales_mode,
                        list(lead) + [cols],
                        [cols],
                    )
                )
                idx += 1
    return cases


def write_csv(path, rows, extra=None):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HDR if extra is None else HDR + extra)
        for r in rows:
            w.writerow(r)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    rows = build_kernel_cases() + build_shape_cases()
    write_csv(os.path.join(here, "ttk_kernel_add_layer_norm_quant_v2_full.csv"), rows)
    print("kernel cases:", len(rows))

    # aclnn：需要 tensor_* 列（15 个 aclTensor：9 入 + 6 出）+ output_tensor_indexes；
    # scalar 参数不进 scalar_dtypes（TTK 的 aclnn interface 视为 0 scalar），属性经 attributes 传。
    A_EXT = [
        "api_name",
        "tensor_view_shapes",
        "tensor_dtypes",
        "tensor_formats",
        "output_tensor_indexes",
        "scalar_dtypes",
        "scalar_data_ranges",
        "tensor_view_strides",
        "tensor_view_offsets",
        "tensor_storage_shapes",
    ]
    i_sh = HDR.index("input_shapes")
    i_os = HDR.index("output_shapes")
    i_id = HDR.index("input_dtypes")
    i_od = HDR.index("output_dtypes")
    i_at = HDR.index("attributes")
    aclnn_rows = []
    for r in rows[:120]:
        r = list(r)
        ins = ast.literal_eval(r[i_sh])
        outs = ast.literal_eval(r[i_os])
        idt = ast.literal_eval(r[i_id])
        odt = ast.literal_eval(r[i_od])
        a = ast.literal_eval(r[i_at])
        r[0] = "aclnn_" + r[0]
        r[i_at] = str(
            {
                "quantMode": a["quant_mode"],
                "epsilon": a["epsilon"],
                "additionalOutput": a["additional_output"],
                "divMode": a["div_mode"],
                "quant_mode": a["quant_mode"],
                "additional_output": a["additional_output"],
                "div_mode": a["div_mode"],
            }
        )
        aclnn_rows.append(
            r
            + [
                "aclnnAddLayerNormQuantV2",
                str(tuple(ins) + tuple(outs)),
                str(tuple(idt) + tuple(odt)),
                "('ND',)",
                "(9,10,11,12,13,14)",
                None,
                None,
                None,
                None,
                None,
            ]
        )
    with open(
        os.path.join(here, "ttk_aclnn_add_layer_norm_quant_v2_full.csv"),
        "w",
        newline="",
    ) as f:
        w = csv.writer(f)
        w.writerow(HDR + A_EXT)
        for r in aclnn_rows:
            w.writerow(r)
    print("aclnn cases:", len(aclnn_rows))

    # geir
    write_csv(
        os.path.join(here, "ttk_geir_add_layer_norm_quant_v2_full.csv"), rows[:120]
    )
    print("geir cases:", 120)


if __name__ == "__main__":
    main()
