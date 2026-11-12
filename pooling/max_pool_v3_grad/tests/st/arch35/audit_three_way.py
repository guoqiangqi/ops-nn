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

"""Fail unless all CSV cases pass three independent pair comparisons and path guards."""

import argparse
import ast
import collections
import csv
import hashlib
import json
import re
from pathlib import Path

from analyze_tiling import classify


def read_csv(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    result = {r["testcase_name"]: r for r in rows}
    assert len(rows) == len(result), "duplicate testcase names"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases",
        type=Path,
        default=Path(__file__).with_name(
            "ttk_kernel_max_pool_v3_grad_generalization.csv"
        ),
    )
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases, results = read_csv(args.cases), read_csv(args.results)
    failures = []
    if cases.keys() != results.keys():
        failures.append(
            dict(
                missing=list(cases.keys() - results.keys()),
                unexpected=list(results.keys() - cases.keys()),
            )
        )
    definition = (
        Path(__file__).resolve().parents[3] / "op_host/max_pool_v3_grad_def.cpp"
    )
    declared = re.search(r"\.DataType\(\{([^}]+)", definition.read_text()).group(1)
    aliases = {"FLOAT": "float32", "FLOAT16": "float16", "BF16": "bfloat16"}
    declared_dtypes = {
        aliases.get(dt, dt.lower()) for dt in re.findall(r"ge::DT_(\w+)", declared)
    }
    actual_dtypes = {ast.literal_eval(row["input_dtypes"])[0] for row in cases.values()}
    if declared_dtypes != actual_dtypes:
        failures.append(
            [
                "dtype coverage differs from operator definition",
                sorted(declared_dtypes),
                sorted(actual_dtypes),
            ]
        )
    coverage = collections.defaultdict(lambda: collections.defaultdict(list))
    keys = collections.defaultdict(collections.Counter)
    mismatch_counts = collections.Counter()
    dtype_counts = collections.Counter()
    checked_elements = 0
    for name, case in cases.items():
        if name not in results:
            continue
        row = results[name]
        dtype = ast.literal_eval(case["input_dtypes"])[0]
        dtype_counts[dtype] += 1
        for field in (
            "input_shapes",
            "output_shapes",
            "input_dtypes",
            "output_dtypes",
            "input_formats",
            "output_formats",
            "attributes",
            "input_data_ranges",
        ):
            if case[field] != row[field]:
                failures.append([name, "CSV field mismatch", field])
        for field in ("precision_status", "perf_status", "memory_oob_status"):
            if row[field] != "PASS":
                failures.append([name, field, row[field]])
        pair_path = args.pairs / (name + ".json")
        if not pair_path.exists():
            failures.append([name, "missing independent pair comparison"])
            continue
        pair = json.loads(pair_path.read_text())
        if not pair["pass"] or pair["dtype"] != dtype:
            failures.append([name, "three-way comparison failed", pair])
        mismatch_counts.update(pair["pair_mismatches"])
        checked_elements += pair["elements"]
        try:
            labels, _ = classify(row)
            key = int(row["bin_tiling_key"].split()[0])
        except (ValueError, SyntaxError, KeyError, AssertionError) as exc:
            failures.append([name, "missing/invalid real tiling", str(exc)])
            continue
        keys[dtype][key] += 1
        attrs = ast.literal_eval(case["attributes"])
        labels.add("layout_" + attrs["data_format"])
        labels.add("padding_" + attrs["padding_mode"])
        if attrs["global_pooling"]:
            labels.add("global_pooling")
        if attrs["ceil_mode"]:
            labels.add("ceil_" + attrs["padding_mode"])
        for label in labels:
            coverage[dtype][label].append(name)
        remark = case["remark"]
        expected = re.search(r"expected_key=(\d+)", remark)
        if expected and key != int(expected.group(1)):
            failures.append(
                [name, "unexpected tiling key", key, int(expected.group(1))]
            )
        if name.startswith(("general_cov_", "general_dtype_cov_")):
            for guard in filter(None, remark.split(",")):
                if guard not in labels:
                    failures.append([name, "unmet path guard", guard, sorted(labels)])
    float_paths = {
        "chunk_c",
        "multi_nc",
        "multi_nc_main_loop",
        "multi_row_full",
        "multi_row_tail",
        "single_row_full",
        "single_row_main_loop",
        "big_no_split",
        "big_split_h",
        "big_split_w",
        "nhwc_check",
        "nhwc_no_check",
        "split_cOutput",
        "split_wOutput",
    }
    common_paths = {
        "layout_NCHW",
        "layout_NHWC",
        "padding_VALID",
        "padding_SAME",
        "padding_CALCULATED",
        "global_pooling",
        "ceil_CALCULATED",
        "ceil_VALID",
        "indices32",
        "indices64",
        "simt_nchw",
        "simt_nhwc",
    }
    for dtype, counts in dtype_counts.items():
        required = common_paths | (
            float_paths if dtype in ("float32", "float16", "bfloat16") else set()
        )
        if dtype == "float32":
            required |= {"multiple_line_w", "multiple_line_hw", "compensated"}
        missing = required - coverage[dtype].keys()
        if missing:
            failures.append([dtype, "missing path coverage", sorted(missing)])
        if counts < 64:
            failures.append([dtype, "insufficient dtype cases", counts])
    if len(dtype_counts) != 9 or len(cases) < 300 or any(mismatch_counts.values()):
        failures.append(["incomplete dtype/count coverage or pair mismatches"])
    summary = dict(
        cases=len(cases),
        executed=len(results),
        dtype_counts=dtype_counts,
        checked_output_elements=checked_elements,
        pair_mismatches=mismatch_counts,
        tiling_keys={dt: dict(value) for dt, value in keys.items()},
        failures=failures,
        csv_sha256=hashlib.sha256(args.cases.read_bytes()).hexdigest(),
        evidence="Real Ascend950PR NPU, independent NumPy and native PyTorch CPU; "
        "path guards evaluated from executed binary tiling data. Empty index64 "
        "cases cover selection/early return, not nonempty uint64 loops.",
        path_cases={dt: dict(value) for dt, value in coverage.items()},
    )
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "path_cases"}, indent=2))
    raise SystemExit(bool(failures))


if __name__ == "__main__":
    main()
