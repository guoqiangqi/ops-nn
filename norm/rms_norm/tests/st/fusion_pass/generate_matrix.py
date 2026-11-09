# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Generate the reproducible device subset of the shared GE fusion matrix."""

import argparse
import csv
import json
from pathlib import Path
import subprocess


def generate(runner, destination, catalog_path, low_precision=False):
    result = subprocess.run(
        [str(runner.resolve()), "--list"], check=True, capture_output=True, text=True
    )
    cases = json.loads(result.stdout)
    catalog_path.write_text(json.dumps(cases, indent=2))
    names = {0: "float32", 1: "float16", 27: "bfloat16"}
    rows = []
    for case in cases:
        if not case["device"]:
            continue
        if case["name"].startswith("compat_") != low_precision:
            continue
        rows.append(
            {
                "testcase_name": case["name"],
                "api_name": "ge_rms_norm_matrix.fused",
                "tensor_view_shapes": repr(
                    (tuple(case["shape"]), tuple(case["gamma_shape"]))
                ),
                "tensor_dtypes": repr(
                    (names[case["dtype"]], names[case["gamma_dtype"]])
                ),
                "attributes": repr(
                    {"case_name": case["name"], "values": "epsilon_sensitive"}
                    if case["name"].startswith("epsilon_exact_")
                    else {"case_name": case["name"]}
                ),
                "golden_api": "ge_rms_norm_matrix.baseline",
            }
        )
    distributions = (
        "tail_d0k0g0",
        "tail_d1k0g0",
        "tail_d27k0g0",
        "fp16_t1_q0a0r0",
        "bf16_t1_q0a0r0",
        "fp16_t1_typical_epsilon",
        "bf16_t1_typical_epsilon",
    )
    if low_precision:
        distributions = tuple(
            "compat_" + name for name in distributions if "_t1_" in name
        )
    for name in distributions:
        original = next(row for row in rows if row["testcase_name"] == name)
        for values in ("zeros", "ones", "small", "large"):
            row = dict(
                original,
                testcase_name=name + "_" + values,
                attributes=repr({"case_name": name, "values": values}),
            )
            rows.append(row)
    frozen = (
        ("fp16_t1_q0a0r0", "frozen_t1_small"),
        ("residual_d1v0s1c1", "frozen_fp16_t2_residual"),
        ("residual_d27v0s1c1", "frozen_bf16_t2_residual"),
    )
    if low_precision:
        frozen = (("compat_fp16_t1_q0a0r0", "frozen_t1_small"),)
    for name, prefix in frozen:
        original = next(row for row in rows if row["testcase_name"] == name)
        for repeat in range(3):
            value = prefix + "_r" + str(repeat)
            rows.append(
                dict(
                    original,
                    testcase_name=value,
                    attributes=repr({"case_name": name, "values": value}),
                )
            )
    with destination.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(
        json.dumps(
            {
                "graph_cases": len(cases),
                "device_cases": len(rows),
                "csv": str(destination),
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument(
        "--low-precision",
        action="store_true",
        help="Validate that unsupported T1 preserves the original graph, even with the legacy opt-in attribute",
    )
    arguments = parser.parse_args()
    generate(
        arguments.runner, arguments.csv, arguments.catalog, arguments.low_precision
    )
