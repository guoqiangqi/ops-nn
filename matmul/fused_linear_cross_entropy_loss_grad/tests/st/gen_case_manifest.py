#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Generate tests/st/case_manifest.json from TTK blackbox case CSVs.

四方对账锚点（工作流黑盒门禁 cp2/cp3）：
  TEST.md blackbox_case_targets <-> TTK CSV 行数 <-> case_manifest.json 用例数
  <-> st_dev_result.json passed 数，全部相等。

Usage:
    python3 tests/st/gen_case_manifest.py            # 写 tests/st/case_manifest.json
    python3 tests/st/gen_case_manifest.py --check    # 只校验不写（CI 幂等检查）
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

ST_DIR = Path(__file__).resolve().parent
TESTCASES_DIR = ST_DIR / "testcases"
MANIFEST_PATH = ST_DIR / "case_manifest.json"
LEVEL_PATTERN = re.compile(r"(?:^|[_/])(L[0-2])(?:[_./-]|$)", re.I)
ACCEPTED_ROUTES = ["st_cpp", "st_real"]


def level_from_name(name: str) -> str:
    match = LEVEL_PATTERN.search(name)
    return match.group(1).upper() if match else ""


def load_csv_cases() -> list[dict]:
    cases: list[dict] = []
    files = sorted(
        p for p in TESTCASES_DIR.glob("*.csv") if level_from_name(p.name) in ("L0", "L1", "L2")
    )
    if not files:
        raise SystemExit(f"no TTK L0/L1/L2 CSV files found under {TESTCASES_DIR}")
    for path in files:
        level = level_from_name(path.name)
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                raise SystemExit(f"CSV lacks header: {path}")
            for row in reader:
                case_id = str(row.get("case_id") or row.get("testcase_name") or "").strip()
                if not case_id:
                    raise SystemExit(f"CSV row lacks case id: {path}")
                cases.append(
                    {
                        "case_id": case_id,
                        "level": level,
                        "required": True,
                        "accepted_routes": list(ACCEPTED_ROUTES),
                    }
                )
    return cases


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="only validate, do not write")
    args = parser.parse_args()

    cases = load_csv_cases()
    counts = {lvl: sum(1 for c in cases if c["level"] == lvl) for lvl in ("L0", "L1", "L2")}
    print(f"loaded {len(cases)} cases: {counts}")

    manifest = {"cases": cases}
    if args.check:
        if not MANIFEST_PATH.is_file():
            print(f"CHECK FAILED: {MANIFEST_PATH} does not exist")
            return 1
        current = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        if current != manifest:
            print(f"CHECK FAILED: {MANIFEST_PATH} is stale (regenerate with this script)")
            return 1
        print(f"CHECK PASSED: {MANIFEST_PATH} is up to date")
        return 0

    MANIFEST_PATH.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {MANIFEST_PATH} ({len(cases)} cases)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
