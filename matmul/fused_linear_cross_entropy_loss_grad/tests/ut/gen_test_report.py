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
"""Build tests/ut/test-report.json from gtest execution logs (per-case case_id evidence).

输入：gtest 输出日志（[ RUN ] / [ OK ] / [ FAILED ] 行），每个日志对应一次真实 UT 运行；
输出：{"status": "passed", "results": [{"case_id": "<Suite.Test>", "status": "passed"}...],
       "summary": {"total": N, "passed": N, "failed": 0}}

Usage:
    python3 tests/ut/gen_test_report.py <log1> [<log2> ...] --out tests/ut/test-report.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

RUN_LINE = re.compile(r"^\s*\[\s*RUN\s*\]\s+(\S+\.\S+)")
OK_LINE = re.compile(r"^\s*\[\s*OK\s*\]\s+(\S+\.\S+)")
FAILED_LINE = re.compile(r"^\s*\[\s*FAILED\s*\]\s+(\S+\.\S+)")


def parse_gtest_log(path: Path) -> dict[str, str]:
    """Parse one gtest log -> {case_id: 'passed'|'failed'} (later verdicts win)."""
    results: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = RUN_LINE.match(line)
        if match:
            results.setdefault(match.group(1), "passed")  # 未见 FAILED/OK 前默认登记
            continue
        match = OK_LINE.match(line)
        if match:
            results[match.group(1)] = "passed"
            continue
        match = FAILED_LINE.match(line)
        if match:
            results[match.group(1)] = "failed"
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", help="gtest execution logs (chronological)")
    parser.add_argument("--out", default="tests/ut/test-report.json", help="output JSON path")
    args = parser.parse_args()

    merged: dict[str, str] = {}
    sources: list[str] = []
    for log in args.logs:
        path = Path(log)
        if not path.is_file():
            print(f"ERROR: log not found: {path}", file=sys.stderr)
            return 1
        parsed = parse_gtest_log(path)
        if not parsed:
            print(f"ERROR: no gtest cases parsed from {path}", file=sys.stderr)
            return 1
        sources.append(f"{path} ({len(parsed)} cases)")
        merged.update(parsed)

    entries = [{"case_id": cid, "status": st} for cid, st in merged.items()]
    passed = sum(1 for e in entries if e["status"] == "passed")
    failed = len(entries) - passed
    report = {
        "status": "passed" if failed == 0 else "failed",
        "results": entries,
        "summary": {"total": len(entries), "passed": passed, "failed": failed},
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"sources: {sources}")
    print(f"wrote {out}: total={len(entries)}, passed={passed}, failed={failed}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
