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
"""Require per-case numerical results and observed route evidence before acceptance."""

import argparse
import json
from pathlib import Path


def assess(manifest, evidence):
    by_id = {}
    for item in evidence:
        if item["case_id"] in by_id:
            raise ValueError("Duplicate result: " + item["case_id"])
        by_id[item["case_id"]] = item
    failures = []
    covered = {}
    for case in manifest["cases"]:
        item = by_id.get(case["case_id"])
        if item is None:
            failures.append(
                {
                    "case_id": case["case_id"],
                    "reason": "not executed / missing evidence",
                }
            )
            continue
        if (
            item.get("precision_status") != "PASS"
            or item.get("memory_oob_status") != "PASS"
            or not item.get("log_path")
        ):
            failures.append(
                {
                    "case_id": case["case_id"],
                    "reason": "precision/OOB failed or missing source log",
                }
            )
            continue
        # Normalized fields must come from actual tiling/profiler logs, not expected names.
        batch = item.get("batch_mode")
        kind = item.get("kernel_type")
        api = item.get("api_level")
        route = (
            "N1"
            if batch == 1 and kind == 3
            else "N0"
            if batch == 1 and kind == 2
            else "N2"
            if batch == 0 and kind == 2
            else None
        )
        if api != 2 or route not in case["expected_routes"]:
            failures.append(
                {
                    "case_id": case["case_id"],
                    "reason": "not the required tensor-api path",
                    "observed": item,
                }
            )
            continue
        covered.setdefault(case["scene"], set()).add(route)
    gaps = {
        sid: sorted({"N0", "N1", "N2"} - covered.get(sid, set()))
        for sid in {c["scene"] for c in manifest["cases"]}
    }
    gaps = {sid: missing for sid, missing in gaps.items() if missing}
    pending = []
    if not manifest.get("network_supplied"):
        pending.append("NET01: real network signatures not supplied")
    if not manifest.get("feedback_supplied"):
        pending.append("RG07: actual tiling feedback not supplied")
    pending += [
        "NET02: full model validation requires separate report",
        "negative and adjacent-Cube suites require separate review",
    ]
    return dict(
        functional_routes_passed=not failures and not gaps,
        failures=failures,
        route_gaps=gaps,
        pending=pending,
        full_acceptance=False,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("evidence", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = assess(
        json.loads(a.manifest.read_text(encoding="utf-8")),
        json.loads(a.evidence.read_text(encoding="utf-8")),
    )
    a.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        f"Functional/path acceptance: {result['functional_routes_passed']}; missing/failed cases: {len(result['failures'])}"
    )
    raise SystemExit(0 if result["functional_routes_passed"] else 1)
