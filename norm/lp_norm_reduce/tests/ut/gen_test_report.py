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

# Copyright (c) 2026 Huawei Technologies Co., Ltd.
#
# 将 gtest --gtest_output=json 的原始输出转换为 wave2 门禁要求的 tests/ut/test-report.json：
#   {"status": "passed", "results": [{"case_id": ..., "status": "passed", ...}],
#    "summary": {"total": N, "passed": N, "failed": 0}}
# 用法：python3 gen_test_report.py <gtest_json> <out_json> [<run_log>]

import json
import sys


def main() -> int:
    if len(sys.argv) < 3:
        print("usage: gen_test_report.py <gtest_json> <out_json>", file=sys.stderr)
        return 2
    gtest_json, out_json = sys.argv[1], sys.argv[2]

    with open(gtest_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = []
    for suite in data.get("testsuites", []):
        suite_name = suite.get("name", "Suite")
        for case in suite.get("testsuite", []):
            case_name = case.get("name", "Case")
            ok = (
                case.get("status") == "RUN"
                and case.get("result", "COMPLETED") == "COMPLETED"
                and not case.get("failures")
                and not case.get("errors")
            )
            results.append(
                {
                    "case_id": f"{suite_name}.{case_name}",
                    "status": "passed" if ok else "failed",
                    "time_ms": case.get("time", ""),
                    "classname": case.get("classname", suite_name),
                }
            )

    passed = sum(1 for r in results if r["status"] == "passed")
    failed = len(results) - passed
    all_passed = (
        failed == 0
        and len(results) > 0
        and int(data.get("failures", 1)) == 0
        and int(data.get("errors", 1)) == 0
    )

    report = {
        "status": "passed" if all_passed else "failed",
        "op": "lp_norm_reduce",
        "test_target": "test_lp_norm_reduce_infershape",
        "iteration": 1,
        "scope": "InferShape/InferDataType core paths (axes empty -> all axes, negative axes, keepdim, dtype identity)",
        "results": results,
        "summary": {"total": len(results), "passed": passed, "failed": failed},
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(
        f"report written: {out_json} (total={len(results)}, passed={passed}, failed={failed})"
    )
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
