#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Merge the [CoreKSplit] fields of one case into run_meta.json.

Used by run_determinism.sh after collect_path.py has produced path_<case>.csv
(from the tiling-data dump, with the log as an optional supplement).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys

KEYS = ("enableCoreKSplit", "coreKSplitMode", "coreKSplitNum", "coreKSplitRounds",
        "coreKSplitUsedCore", "coreKSplitTailBlocks", "coreKSplitSliceCout",
        "coreKSplitWspOffset", "complete", "source")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--path-csv", required=True)
    ap.add_argument("--meta-json", required=True)
    ap.add_argument("--case", required=True)
    args = ap.parse_args(argv)
    try:
        with open(args.path_csv, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
    except OSError as exc:
        print(f"[det_meta] cannot read {args.path_csv}: {exc}", file=sys.stderr)
        return 1
    if not rows:
        return 0
    row = rows[0]
    with open(args.meta_json, encoding="utf-8") as fh:
        data = json.load(fh)
    merged = False
    for case in data.get("cases", []):
        if case.get("id") == args.case:
            case["coreKSplit"] = {k: row.get(k, "") for k in KEYS}
            merged = True
    if merged:
        with open(args.meta_json, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
