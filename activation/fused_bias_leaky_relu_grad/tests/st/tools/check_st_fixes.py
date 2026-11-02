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
"""自检修改后的 ST 套件：原件保留、用例名唯一、正向用例的广播与 dtype 关系成立。"""

from __future__ import annotations

import ast
import csv
from pathlib import Path

import numpy

SRC = Path("/mnt/workspace/gitCode/cann/st-cases/FusedBiasLeakyReluGrad/artifacts")
OUT = Path(__file__).resolve().parent / "out"
TOLERANCE_COLS = {"precision_tolerances", "absolute_precision"}


def load(path):
    with open(path, newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def main():
    problems = []
    pairs = [
        (
            "aclnnFusedBiasLeakyReluGrad_l1_functional.csv",
            "aclnnFusedBiasLeakyReluGrad_l1_functional.csv",
        ),
        (
            "aclnnFusedBiasLeakyReluGrad_whitebox.csv",
            "aclnnFusedBiasLeakyReluGrad_whitebox.csv",
        ),
        (
            "fused_bias_leaky_relu_grad_kernel_100.csv",
            "fused_bias_leaky_relu_grad_kernel_l1.csv",
        ),
    ]
    for original_name, new_name in pairs:
        originals, modified = load(SRC / original_name), load(OUT / new_name)
        index = {row["testcase_name"]: row for row in modified}
        for old in originals:
            new = index.get(old["testcase_name"])
            if new is None:
                problems.append(f"{new_name}: 原始用例丢失 {old['testcase_name']}")
                continue
            for key, value in old.items():
                if key in TOLERANCE_COLS:
                    continue
                if (new.get(key) or "") != (value or ""):
                    problems.append(
                        f"{new_name}/{old['testcase_name']}: 字段 {key} 被改写"
                    )
        names = [row["testcase_name"] for row in modified]
        if len(names) != len(set(names)):
            problems.append(f"{new_name}: 用例名重复")

    for path in sorted(OUT.glob("*.csv")):
        for row in load(path):
            if "_l2" in path.name or "_L2" in path.name:
                continue
            if "api_name" in row:
                views = ast.literal_eval(row["tensor_view_shapes"])
                if tuple(views[2]) != tuple(numpy.broadcast_shapes(views[0], views[1])):
                    problems.append(
                        f"{path.name}/{row['testcase_name']}: 输出视图 {views[2]} 不等于广播结果"
                    )
                dtypes = [part for part in ast.literal_eval(row["tensor_dtypes"])]
                if len(set(dtypes)) != 1:
                    problems.append(
                        f"{path.name}/{row['testcase_name']}: 正向用例 dtype 不一致 {dtypes}"
                    )
            else:
                shapes = ast.literal_eval(row["input_shapes"])
                outs = ast.literal_eval(row["output_shapes"])
                if tuple(outs[0]) != tuple(numpy.broadcast_shapes(*shapes)):
                    problems.append(
                        f"{path.name}/{row['testcase_name']}: 输出 {outs[0]} 不等于广播 {tuple(shapes)}"
                    )
    print(f"检查完成：{len(problems)} 个问题")
    for problem in problems[:20]:
        print(" -", problem)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
