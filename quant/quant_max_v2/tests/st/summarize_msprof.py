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
"""Extract 20 QuantMaxV2 kernel durations from msprof CSV exports."""

import argparse
import csv
import json
from pathlib import Path


NAME_COLUMNS = ("OP Type", "Op Name")
DURATION_COLUMNS = ("Task Duration(us)",)


def first_present(row, candidates):
    for key in candidates:
        if key in row:
            return row[key]
    return None


def collect(profile_dir):
    matches = []
    for path in profile_dir.rglob("op_summary_*.csv"):
        try:
            with path.open(encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    name = first_present(row, NAME_COLUMNS)
                    duration = first_present(row, DURATION_COLUMNS)
                    if (
                        name
                        and duration
                        and (
                            "quantmaxv2" in name.lower().replace("_", "")
                            or "groupedquantmax" in name.lower().replace("_", "")
                        )
                    ):
                        matches.append((float(duration), str(path)))
        except (UnicodeError, ValueError, OSError):
            continue
    return matches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("profile_dir", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    matches = collect(args.profile_dir)
    if len(matches) not in range(20, 31):
        raise SystemExit(
            f"Expected 20~30 kernel rows (20 measured or 30 with warmup), found {len(matches)}. "
            "Inspect msprof CSV schema/filters before reporting a mean."
        )
    values = [value for value, _ in matches]
    best10 = sorted(values)[:10]
    report = {
        "source": str(args.profile_dir),
        "calls": 20,
        "durations_us": values,
        "best10_mean_us": sum(best10) / 10,
        "csv_files": sorted({path for _, path in matches}),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
