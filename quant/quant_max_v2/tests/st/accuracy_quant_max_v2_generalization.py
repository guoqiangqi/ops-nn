#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Generalized six-scenario accuracy matrix for QuantMaxV2.

Each case compares a CPU FP64 golden, an NPU small-op chain, and the fused op.
The HIFLOAT8 reference conversion is postponed until every NPU call finishes.
"""

import argparse
import json
from pathlib import Path

import torch

from accuracy_quant_max_v2 import finalize_hifloat8, run_case


SCENARIOS = (
    ("dynamic_tensor", False, False),
    ("static_tensor", True, False),
    ("dynamic_group", False, True),
    ("static_group", True, True),
)

OUTPUTS = (
    ("e4m3fn", 36, (12, 256), torch.float16),
    ("e5m2", 35, (17, 128), torch.float32),
    ("hifloat8", 34, (64, 256), torch.bfloat16),
)


def make_cases():
    cases = []
    for scenario, static, grouped in SCENARIOS:
        for output_name, dst_type, shape, dtype in OUTPUTS:
            rows = shape[0]
            boundaries = [0, rows // 4, rows // 4, rows] if grouped else None
            scales = (
                ([0.125, 0.25, 0.5, 1.0] if grouped else [0.125]) if static else None
            )
            name = f"{scenario}_{output_name}"
            cases.append((scenario, dst_type, (name, shape, dtype, scales, boundaries)))

    # Boundary conditions beyond the six-mode cross product: one explicit group,
    # a nonempty all-zero group, a high-rank tensor, and the customer group count.
    cases.extend(
        (
            (
                "dynamic_group",
                36,
                ("dynamic_group_one_explicit", (7, 64), torch.bfloat16, None, [7]),
            ),
            (
                "dynamic_group",
                36,
                (
                    "dynamic_group_zero_and_empty",
                    (12, 256),
                    torch.float16,
                    None,
                    [0, 1, 1, 12],
                ),
            ),
            (
                "static_tensor",
                35,
                (
                    "static_tensor_rank8",
                    (4, 2, 2, 2, 2, 2, 2, 64),
                    torch.float32,
                    [0.25],
                    None,
                ),
            ),
            (
                "dynamic_group",
                34,
                (
                    "dynamic_group_48",
                    (96, 256),
                    torch.bfloat16,
                    None,
                    [2 * i for i in range(1, 49)],
                ),
            ),
            (
                "dynamic_tensor",
                36,
                ("dynamic_tensor_rank3", (8, 4, 64), torch.bfloat16, None, None),
            ),
            (
                "static_group",
                35,
                (
                    "static_group_rank4",
                    (8, 2, 2, 64),
                    torch.float16,
                    [0.125, 0.25, 0.5, 1.0],
                    [0, 2, 2, 8],
                ),
            ),
            (
                "dynamic_group",
                36,
                (
                    "dynamic_group_rank5",
                    (8, 2, 2, 2, 64),
                    torch.float32,
                    None,
                    [0, 2, 2, 8],
                ),
            ),
            (
                "static_tensor",
                35,
                (
                    "static_tensor_rank6",
                    (4, 2, 2, 2, 2, 64),
                    torch.float16,
                    [0.25],
                    None,
                ),
            ),
            (
                "static_group",
                34,
                (
                    "static_group_rank7",
                    (4, 2, 2, 2, 2, 2, 64),
                    torch.bfloat16,
                    [0.125, 0.25],
                    [1, 4],
                ),
            ),
            (
                "dynamic_group",
                36,
                (
                    "dynamic_group_384",
                    (384, 64),
                    torch.bfloat16,
                    None,
                    list(range(1, 385)),
                ),
            ),
        )
    )

    # 分层归并覆盖：静态分组 G>=64 且实际参战核数落在 9~56（终归并读 ceil(cores/ceil(cores/8))
    # 行、片段阶段读 ceil(cores/8) 行，两者不等，是归并队列容量的边界区间）。行数取 8*核数，
    # 使 workCores = ceil(rows*2048/16384) 恰为目标核数：rows = 8N 时 shape/16384 = N。
    for cores in (9, 16, 24, 40, 48, 56):
        rows = 8 * cores
        cases.append(
            (
                "static_group",
                36,
                (
                    f"static_group_slab_cores{cores}",
                    (rows, 2048),
                    torch.bfloat16,
                    [0.125] * 64,
                    [((index + 1) * rows) // 64 for index in range(64)],
                ),
            )
        )
    # fp32 变体：同一分层归并路径的另一种输入类型（覆盖 fp32 的 VF 归并分支）。
    for cores in (9, 40):
        rows = 8 * cores
        cases.append(
            (
                "static_group",
                36,
                (
                    f"static_group_slab_fp32_cores{cores}",
                    (rows, 2048),
                    torch.float32,
                    [0.25] * 64,
                    [((index + 1) * rows) // 64 for index in range(64)],
                ),
            )
        )

    return cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    results = []
    for scenario, dst_type, case in make_cases():
        name, shape, dtype, scales, boundaries = case
        try:
            result = run_case(case, dst_type)
            result.update(scenario=scenario, scale=scales, group_list=boundaries)
        except Exception as exc:
            result = {
                "case": name,
                "scenario": scenario,
                "dst_type": dst_type,
                "shape": list(shape),
                "dtype": str(dtype),
                "error": repr(exc),
                "amax_pass": False,
                "y_scale_pass": False,
                "y_pass": False,
            }
        results.append(result)

    for result in results:
        if "_hifloat8_buffers" in result:
            try:
                finalize_hifloat8(result)
            except Exception as exc:
                result["error"] = repr(exc)
                result["y_pass"] = False
        print(json.dumps(result, ensure_ascii=False), flush=True)

    summary = {
        "case_count": len(results),
        "passed": sum(
            bool(r["amax_pass"] and r["y_scale_pass"] and r["y_pass"]) for r in results
        ),
        "scenarios": {
            name: {
                "total": sum(r["scenario"] == name for r in results),
                "passed": sum(
                    r["scenario"] == name
                    and r["amax_pass"]
                    and r["y_scale_pass"]
                    and r["y_pass"]
                    for r in results
                ),
            }
            for name, _, _ in SCENARIOS
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {"summary": summary, "results": results}, indent=2, ensure_ascii=False
        ),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if summary["passed"] != summary["case_count"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
