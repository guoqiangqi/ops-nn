#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check precision and zero workspace in the matching TTK empty ACLNN results."""

import argparse
import ast
import csv
from pathlib import Path


def check_results(result_path):
    cases_path = Path(__file__).with_name(
        "ttk_aclnn_add_rms_norm_dynamic_mx_quant_empty.csv"
    )
    with cases_path.open(newline="", encoding="utf-8") as stream:
        cases = list(csv.DictReader(stream))
    with result_path.open(newline="", encoding="utf-8") as stream:
        results = {row["testcase_name"]: row for row in csv.DictReader(stream)}

    errors = []
    for case in cases:
        name = case["testcase_name"]
        result = results.get(name)
        if result is None:
            errors.append(f"{name}: missing TTK result")
            continue
        if result.get("precision_status") != "PASS":
            errors.append(f"{name}: precision did not pass")
        shape = ast.literal_eval(case["tensor_view_shapes"])[0]
        output_rstd = ast.literal_eval(case["attributes"])["outputRstd"]
        all_outputs_empty = 0 in shape[:-1] or (0 in shape and not output_rstd)
        if all_outputs_empty:
            # TTK reports GetWorkspaceSize in MB, including when profiling is disabled.
            try:
                workspace = float(result["npu_memory"])
            except (KeyError, TypeError, ValueError):
                errors.append(f"{name}: missing workspace measurement")
                continue
            if workspace != 0:
                errors.append(f"{name}: expected zero workspace, got {workspace} MB")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"PASS: {len(cases)} empty ACLNN cases, including zero-workspace checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "result_csv",
        type=Path,
        help="TTK result CSV for the matching empty ACLNN cases",
    )
    check_results(parser.parse_args().result_csv)
