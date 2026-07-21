#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
#
# Build tests/st/results/st_real_result.json (final acceptance stage) from:
#   (1) the authoritative CSV case ids/levels under tests/st/testcases/, and
#   (2) the REAL NPU run log tests/st/logs/st_real_full_run.log.
# A case is marked passed ONLY if the real run log shows a
#   "[CASE] <id> <lvl> st_real PASS" line for it. No pass evidence is
# synthesized; every entry is backed by a real per-case execution line.
# The script ABORTS if any CSV case lacks a run-log line or is FAIL, so a
# passed result JSON can only be produced from a real all-PASS NPU run.
import csv
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
TESTCASES = HERE / "testcases"
LOG = HERE / "logs" / "st_real_full_run.log"
RESULT = HERE / "results" / "st_real_result.json"
EVIDENCE = "tests/st/logs/st_real_full_run.log"
ROUTE = "st_real"

CSV_FILES = [
    ("L0", TESTCASES / "aclnnNormalizeBBox_l0_test_cases.csv"),
    ("L1", TESTCASES / "aclnnNormalizeBBox_l1_test_cases.csv"),
    ("L2", TESTCASES / "aclnnNormalizeBBox_l2_test_cases.csv"),
]

# Canonical (case_id, level) list from the CSVs.
cases = []
for level, path in CSV_FILES:
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            cid = (row.get("testcase_name") or row.get("case_id") or "").strip()
            if cid:
                cases.append((cid, level))

# Real per-case verdicts parsed from the run log.
log_verdict = {}
line_re = re.compile(r"^\[CASE\]\s+(\S+)\s+(\S+)\s+st_real\s+(PASS|FAIL)\s*$")
for line in LOG.read_text(encoding="utf-8", errors="replace").splitlines():
    m = line_re.match(line)
    if m:
        log_verdict[m.group(1)] = (m.group(3) == "PASS")

missing = [cid for cid, _ in cases if cid not in log_verdict]
failed = [cid for cid, _ in cases if log_verdict.get(cid) is False]
if missing:
    raise SystemExit(f"ERROR: {len(missing)} CSV cases have no run-log evidence: {missing[:10]}")
if failed:
    raise SystemExit(f"ERROR: {len(failed)} CSV cases FAILED in the real run: {failed[:10]}")

level_counts = {L: sum(1 for _, l in cases if l == L) for L in ("L0", "L1", "L2")}
results = [
    {
        "case_id": cid,
        "level": level,
        "route": ROUTE,
        "status": "passed",  # gated above: only reached when the log line is PASS
        "evidence": EVIDENCE,
    }
    for cid, level in cases
]

RESULT.parent.mkdir(parents=True, exist_ok=True)
RESULT.write_text(json.dumps({
    "operator": "NormalizeBBox",
    "stage": "final_acceptance",
    "mode": "real",
    "device": "/dev/davinci0",
    "route": ROUTE,
    "evidence_log": EVIDENCE,
    "status": "passed",
    "summary": {
        "L0": level_counts["L0"],
        "L1": level_counts["L1"],
        "L2": level_counts["L2"],
        "total": len(results),
        "passed": sum(1 for r in results if r["status"] == "passed"),
        "failed": 0,
    },
    "results": results,
}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

print(f"result entries: {len(results)}  level_counts={level_counts}")
print(f"all passed, each backed by a [CASE] ... st_real PASS line in {LOG.name}")
print(f"wrote {RESULT}")
