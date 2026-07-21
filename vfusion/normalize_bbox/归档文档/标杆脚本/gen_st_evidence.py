#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
#
# Build tests/st/case_manifest.json and tests/st/results/st_dev_result.json from:
#   (1) the authoritative CSV case ids/levels under tests/st/testcases/, and
#   (2) the REAL NPU run log tests/st/logs/st_dev_full_run.log.
# A case is marked passed ONLY if the real run log shows a "[CASE] <id> <lvl> st_real PASS"
# line for it. No pass evidence is synthesized; every entry is backed by a real
# per-case execution line in the log.
import csv
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
TESTCASES = HERE / "testcases"
LOG = HERE / "logs" / "st_dev_full_run.log"
MANIFEST = HERE / "case_manifest.json"
RESULT = HERE / "results" / "st_dev_result.json"
ROUTE = "st_real"

CSV_FILES = [
    ("L0", TESTCASES / "aclnnNormalizeBBox_l0_test_cases.csv"),
    ("L1", TESTCASES / "aclnnNormalizeBBox_l1_test_cases.csv"),
    ("L2", TESTCASES / "aclnnNormalizeBBox_l2_test_cases.csv"),
]

# Canonical (case_id, level) list from the CSVs (manifest ids must equal CSV ids).
cases = []
for level, path in CSV_FILES:
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            cid = (row.get("testcase_name") or row.get("case_id") or "").strip()
            if cid:
                cases.append((cid, level))

# Real per-case verdicts from the run log.
log_pass = {}
line_re = re.compile(r"^\[CASE\]\s+(\S+)\s+(\S+)\s+st_real\s+(PASS|FAIL)\s*$")
for line in LOG.read_text(encoding="utf-8", errors="replace").splitlines():
    m = line_re.match(line)
    if m:
        log_pass[m.group(1)] = (m.group(3) == "PASS")

missing = [cid for cid, _ in cases if cid not in log_pass]
failed = [cid for cid, _ in cases if log_pass.get(cid) is False]
if missing:
    raise SystemExit(f"ERROR: {len(missing)} CSV cases have no run-log evidence: {missing[:10]}")
if failed:
    raise SystemExit(f"ERROR: {len(failed)} CSV cases FAILED in the real run: {failed[:10]}")

# case_manifest.json
manifest_cases = [
    {"case_id": cid, "level": level, "required": True, "accepted_routes": [ROUTE]}
    for cid, level in cases
]
level_counts = {L: sum(1 for _, l in cases if l == L) for L in ("L0", "L1", "L2")}
MANIFEST.write_text(json.dumps({
    "operator": "NormalizeBBox",
    "aclnn_name": "aclnnNormalizeBBox",
    "stage": "cp2",
    "level_counts": level_counts,
    "cases": manifest_cases,
}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

# st_dev_result.json (real execution evidence, driven by the run log)
results = [
    {
        "case_id": cid,
        "level": level,
        "route": ROUTE,
        "status": "passed",
        "evidence": "tests/st/logs/st_dev_full_run.log",
    }
    for cid, level in cases
]
RESULT.parent.mkdir(parents=True, exist_ok=True)
RESULT.write_text(json.dumps({
    "operator": "NormalizeBBox",
    "stage": "cp2",
    "mode": "real",
    "device": "Ascend950 /dev/davinci0",
    "route": ROUTE,
    "evidence_log": "tests/st/logs/st_dev_full_run.log",
    "status": "passed",
    "summary": {
        "total": len(results),
        "passed": sum(1 for r in results if r["status"] == "passed"),
        "failed": 0,
        "per_level": level_counts,
    },
    "results": results,
}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

print(f"manifest cases: {len(manifest_cases)}  level_counts={level_counts}")
print(f"result entries: {len(results)}  all passed (verified against run log)")
print(f"wrote {MANIFEST}")
print(f"wrote {RESULT}")
