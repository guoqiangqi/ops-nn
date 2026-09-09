#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Extract actual JIT template arguments from TTK 3.0.0 compiler artifacts."""

import argparse
import csv
import json
from pathlib import Path
import re


def extract(result_csv, kernel_meta):
    evidence = []
    latest_logs = {}
    for path in kernel_meta.glob("cst_op_mixnd_*.log"):
        match = re.fullmatch(r"(cst_op_mixnd_S\d+_[0-9a-f]+_\d+)_\d+", path.stem)
        if match:
            candidate = (path.stat().st_mtime, path)
            previous = latest_logs.get(match[1])
            if previous is None or candidate[0] > previous[0]:
                latest_logs[match[1]] = candidate
    for row in csv.DictReader(result_csv.open(encoding="utf-8")):
        name = row["cst_kernel_name"]
        if not re.fullmatch(r"cst_op_mixnd_S\d+_[0-9a-f]+_\d+", name):
            continue
        if name not in latest_logs:
            continue
        log = latest_logs[name][1]
        keys = set(
            re.findall(r"-DTILING_KEY_VAR=(\d+)", log.read_text(errors="replace"))
        )
        source = log.with_name(log.stem + "_kernel.cpp")
        if len(keys) != 1 or not source.is_file():
            continue
        key = keys.pop()
        match = re.search(
            rf"#if TILING_KEY_VAR == {key}UL\s+#undef TEMPLATE_PARAMS\s+"
            r"#define TEMPLATE_PARAMS ([\d, ]+)",
            source.read_text(errors="replace"),
        )
        if not match:
            continue
        params = [int(x) for x in match[1].split(",")]
        if len(params) != 5:
            continue
        ta, tb, batch, kind, api = params
        evidence.append(
            dict(
                case_id=row["testcase_name"],
                precision_status=row["precision_status"],
                memory_oob_status=row["memory_oob_status"],
                tiling_key=int(key),
                transpose_a=ta,
                transpose_b=tb,
                api_level=api,
                kernel_type=kind,
                batch_mode=batch,
                log_path=str(log.resolve()),
                source_path=str(source.resolve()),
            )
        )
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_csv", type=Path)
    parser.add_argument("kernel_meta", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    records = extract(args.result_csv, args.kernel_meta)
    args.output.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    print(
        f"Extracted {len(records)} actual JIT routes; missing artifacts are not passes"
    )
