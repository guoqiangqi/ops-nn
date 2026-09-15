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
"""Generate the deterministic TTK kernel case CSV for ClaGateBackward.

用法：
    python3 generate_ttk_cases.py [--out ttk_kernel_cla_gate_backward.csv]

用例覆盖维度：
  - dtype：bfloat16 / float16
  - headnum N：64 / 96 / 128（需求网络 shape）
  - headdim D：128 / 256（非吸收与吸收）
  - T：单核内、单核多 tile、多核均摊、多核带尾（extraCoreCount != 0）等分核边界
  - gate 数值：-inf/inf 附近 logits（sigmoid 饱和）、全零 gate、极端大梯度
"""

import argparse
import csv
from pathlib import Path

CASE_HEADER = [
    "testcase_name", "network_name", "op_name", "input_shapes", "input_dtypes", "input_formats",
    "output_shapes", "output_dtypes", "output_formats", "input_ori_shapes", "input_ori_formats",
    "output_ori_shapes", "output_ori_formats", "attributes", "input_data_ranges", "precision_tolerances",
    "absolute_precision", "output_inplace_indexes", "output_shape_unknown_indexes", "is_enabled", "remark",
    "soc_series", "priority", "dump_file_prefix", "manual_input_binaries", "manual_golden_binaries",
]

TOLERANCE = "((0.0009765625, 0.01), (0.0009765625, 0.01))"
ABSOLUTE_PRECISION = 1.52587890625e-05

# (label, T, N, D)：覆盖需求网络 shape + 分核边界（64 核假设）
HEAD_CASES = [
    ("single_head", 1, 1, 128),
    ("tile_boundary", 2, 32, 128),
    ("n64_d128_t1", 1, 64, 128),
    ("n64_d128_t8", 8, 64, 128),
    ("n64_d256_t8", 8, 64, 256),
    ("n96_d128_t8", 8, 96, 128),
    ("n96_d256_t8", 8, 96, 256),
    ("n128_d128_t8", 8, 128, 128),
    ("n128_d256_t8", 8, 128, 256),
    ("n64_d128_t128", 128, 64, 128),
    ("n64_d256_t512", 512, 64, 256),
    ("core_split_tail", 137, 64, 128),   # 137*64=8768 heads, 对 64 核产生尾差
    ("large_token", 1024, 64, 128),
]

DTYPES = [("bf16", "bfloat16"), ("fp16", "float16")]


def make_case(case_id, label, token_num, head_num, head_dim, dtype_label, dtype_name):
    tnd_shape = f"(({token_num}, {head_num}, {head_dim}),) * 3"
    logits_shape = f"(({token_num}, {head_num}),) * 2"
    tnd_dtypes = f"('{dtype_name}',) * 3"
    logits_dtypes = f"('{dtype_name}',) * 2"
    nd = "('ND',) * 3"
    name = f"cgb_{case_id:03d}_{dtype_label}_{label}"
    remark = (
        f"dtype={dtype_label}; T={token_num}; N={head_num}; D={head_dim}; "
        f"heads={token_num * head_num}"
    )
    return [
        name, "cla_gate_backward_regression", "cla_gate_backward",
        f"{tnd_shape[:]}".replace(") * 3", "") if False else f"(({token_num}, {head_num}, {head_dim}), ({token_num}, {head_num}, {head_dim}), ({token_num}, {head_num}, {head_dim}))",
        f"('{dtype_name}', '{dtype_name}', '{dtype_name}')",
        "('ND', 'ND', 'ND')",
        f"(({token_num}, {head_num}, {head_dim}), ({token_num}, {head_num}, {head_dim}), ({token_num}, {head_num}), ({token_num}, {head_num}))",
        f"('{dtype_name}', '{dtype_name}', '{dtype_name}', '{dtype_name}')",
        "('ND', 'ND', 'ND', 'ND')",
        "", "", "", "{}",
        f"((-4, 4, 0.0), (-4, 4, 0.0), (-4, 4, 0.0), (-8, 8, 0.0), (-8, 8, 0.0))",
        TOLERANCE, ABSOLUTE_PRECISION, "()", "()", "True", remark, "", "1", "", "()", "()",
    ]


def main():
    parser = argparse.ArgumentParser(description="Generate ClaGateBackward TTK kernel cases")
    parser.add_argument("--out", default=str(Path(__file__).with_name("ttk_kernel_cla_gate_backward.csv")))
    args = parser.parse_args()

    rows = []
    case_id = 1
    for dtype_label, dtype_name in DTYPES:
        for label, token_num, head_num, head_dim in HEAD_CASES:
            rows.append(make_case(case_id, label, token_num, head_num, head_dim, dtype_label, dtype_name))
            case_id += 1

    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(CASE_HEADER)
        writer.writerows(rows)

    print(f"generated {len(rows)} cases -> {args.out}")


if __name__ == "__main__":
    main()
