#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import argparse
import csv
import math


SHAPE_GROUPS = (
    (23743, 23744, 23745, 23746),
    (83103, 83104, 83105),
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("result_csv")
    parser.add_argument("--lane", choices=("dyn", "cst", "bin"), default="bin")
    parser.add_argument("--max-ratio", type=float, default=10.0)
    return parser.parse_args()


def main():
    args = parse_args()
    expected = {shape for group in SHAPE_GROUPS for shape in group}
    rows = {}
    with open(args.result_csv, newline="", encoding="utf-8") as result_file:
        for row in csv.DictReader(result_file):
            name = row["testcase_name"]
            if not name.startswith("review_f5_group_sum_fp32_"):
                continue
            shape = int(name.rsplit("_", 1)[1])
            if shape in expected:
                rows[shape] = row

    missing = sorted(expected - rows.keys())
    if missing:
        raise RuntimeError(f"missing F5 cases: {missing}")

    perf_field = f"{args.lane}_perf_us"
    timings = {}
    for shape, row in rows.items():
        if row.get("precision_status") != "PASS":
            raise RuntimeError(f"shape {shape} precision did not pass")
        try:
            timing = float(row[perf_field])
        except (KeyError, TypeError, ValueError) as error:
            raise RuntimeError(f"shape {shape} has no numeric {perf_field}") from error
        if not math.isfinite(timing) or timing <= 0.0:
            raise RuntimeError(f"shape {shape} has invalid {perf_field}: {timing}")
        timings[shape] = timing

    for group in SHAPE_GROUPS:
        group_timings = [timings[shape] for shape in group]
        ratio = max(group_timings) / min(group_timings)
        if ratio >= args.max_ratio:
            raise RuntimeError(
                f"shapes {group} performance ratio {ratio:.3f} exceeds {args.max_ratio}"
            )
        print(f"shapes {group}: ratio={ratio:.3f}, timings_us={group_timings}")


if __name__ == "__main__":
    main()
