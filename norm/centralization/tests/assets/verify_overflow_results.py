#!/usr/bin/env python3
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Verify actual NPU dumps; a TTK PASS without device execution is not sufficient."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def verify(results, cases, dumps):
    with cases.open() as stream:
        expected_names = {row["testcase_name"] for row in csv.DictReader(stream)}
    reports = []
    with results.open() as stream:
        for row in csv.DictReader(stream):
            name = row["testcase_name"]
            report = {
                "case": name,
                "tiling_key": row["dyn_tiling_key"],
                "blocks": row["dyn_block_dim"],
            }
            try:
                report["duration_us"] = float(row["dyn_perf_us"])
                assert (
                    np.isfinite(report["duration_us"]) and report["duration_us"] > 0
                ), "no valid device timing"
                actual = np.load(dumps / (name + "_dyn_output_0.npy"))
                reference = np.load(cases.parent / (name + "_golden.npy"))
                input_data = np.load(dumps / (name + "_dyn_input_0.npy"))
                expected_input = np.load(cases.parent / (name + "_input.npy"))
                assert np.array_equal(
                    input_data.reshape(-1), expected_input.reshape(-1), equal_nan=True
                ), "wrong device input"
                assert actual.size == reference.size, "wrong output size"
                assert actual.dtype == reference.dtype, "wrong output dtype"
                actual = actual.reshape(reference.shape)
                tolerance = 1e-4 if reference.dtype == np.float32 else 1e-3
                good = np.isclose(
                    actual.astype(np.float64),
                    reference.astype(np.float64),
                    rtol=tolerance,
                    atol=tolerance,
                    equal_nan=True,
                )
                report.update(
                    passed=bool(good.all()),
                    elements=int(actual.size),
                    nan=int(np.isnan(actual).sum()),
                    inf=int(np.isinf(actual).sum()),
                    mismatches=int((~good).sum()),
                )
                finite = np.isfinite(actual) & np.isfinite(reference)
                report["max_finite_error"] = (
                    float(
                        np.max(
                            np.abs(
                                actual[finite].astype(np.float64)
                                - reference[finite].astype(np.float64)
                            )
                        )
                    )
                    if finite.any()
                    else None
                )
            except (ValueError, OSError, AssertionError) as error:
                report.update(passed=False, error=str(error))
            reports.append(report)
    present = {item["case"] for item in reports}
    for name in sorted(expected_names - present):
        reports.append(
            {"case": name, "passed": False, "error": "missing execution result"}
        )
    print(json.dumps(reports, indent=2, allow_nan=False))
    return all(item["passed"] for item in reports) and present == expected_names


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("cases", type=Path)
    parser.add_argument("dumps", type=Path)
    args = parser.parse_args()
    raise SystemExit(0 if verify(args.results, args.cases, args.dumps) else 1)
