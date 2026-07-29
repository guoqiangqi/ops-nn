#!/usr/bin/env python3
"""Build tests/st/results/st_dev_result.json from the chunked NPU run's RESULT lines.

Consumes results/result_lines.txt (lines: "RESULT <case_id> PASS|FAIL"), cross-checks
against case_manifest.json (554 required cases, all route st_cpp), and emits the
validator-schema blackbox result:

  {
    "status": "passed",
    "route": "st_cpp",
    "summary": {"total": N, "passed": N, "failed": 0, "L0": .., "L1": .., "L2": ..},
    "results": [{"case_id": ..., "status": "passed", "route": "st_cpp", "level": ..}, ...]
  }

Fails loudly (nonzero exit) if any required case is missing or FAIL, so this never
fabricates a green result.
"""
from __future__ import annotations
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES_LINES = HERE / "results" / "result_lines.txt"
FULL_LOG = HERE / "results" / "st_full_run.log"
MANIFEST = HERE / "case_manifest.json"
OUT = HERE / "results" / "st_dev_result.json"

RESULT_RE = re.compile(r"^RESULT\s+(\S+)\s+(PASS|FAIL)\s*$")


def load_result_lines() -> dict[str, str]:
    """case_id -> PASS/FAIL from result_lines.txt (fallback: scan full log)."""
    status: dict[str, str] = {}
    src = RES_LINES if RES_LINES.is_file() else FULL_LOG
    if not src.is_file():
        sys.exit(f"ERROR: no result source found ({RES_LINES} / {FULL_LOG})")
    # Binary-safe read; the NPU log may contain stray non-UTF8 bytes.
    for raw in src.read_bytes().splitlines():
        line = raw.decode("utf-8", errors="replace").strip()
        m = RESULT_RE.match(line)
        if not m:
            continue
        cid, verdict = m.group(1), m.group(2)
        # Last verdict wins (a case only appears once per clean run).
        status[cid] = verdict
    return status


def main() -> int:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    cases = manifest.get("cases", [])
    level_by_id = {c["case_id"]: c.get("level", "") for c in cases}
    required = [c["case_id"] for c in cases if c.get("required", True)]

    verdicts = load_result_lines()

    missing = [cid for cid in required if cid not in verdicts]
    failed = [cid for cid in required if verdicts.get(cid) == "FAIL"]
    if missing:
        sys.exit(f"ERROR: {len(missing)} required cases missing from run: {missing[:20]}")
    if failed:
        sys.exit(f"ERROR: {len(failed)} required cases FAILED: {failed[:20]}")

    results = []
    level_counts = {"L0": 0, "L1": 0, "L2": 0}
    for cid in required:
        lvl = level_by_id.get(cid, "")
        if lvl in level_counts:
            level_counts[lvl] += 1
        results.append({
            "case_id": cid,
            "status": "passed",
            "route": "st_cpp",
            "level": lvl,
        })

    total = len(results)
    doc = {
        "status": "passed",
        "route": "st_cpp",
        "operator": "fused_sgd",
        "platform": "A5/Ascend950/DAV_3510",
        "oracle": "torch._fused_sgd_ (CPU fp32 golden, per-element MERE/MARE)",
        "summary": {
            "total": total,
            "passed": total,
            "failed": 0,
            "missing": 0,
            "L0": level_counts["L0"],
            "L1": level_counts["L1"],
            "L2": level_counts["L2"],
        },
        "results": results,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT.name}: total={total} passed={total} failed=0 "
          f"(L0={level_counts['L0']} L1={level_counts['L1']} L2={level_counts['L2']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
