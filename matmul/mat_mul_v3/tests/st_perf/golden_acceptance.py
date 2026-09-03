# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

#!/usr/bin/env python3
"""Functional acceptance runner: per-case independent process protocol.

Background: CANN 9.1.0 native aclnnTransMatmulWeight corrupts NZ conversion
non-deterministically on the 2nd+ call within one process (environment defect,
see functional-hunt/hunt-report.md). Running each case in its own process keeps
"first conversion in process" semantics and is proven clean.

Usage:
  python3 golden_acceptance.py --cases <csv> --out-dir <dir> [--golden-bin <path>]
"""
import argparse
import csv
import json
import subprocess
import tempfile
import time
from pathlib import Path

HARNESS = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--golden-bin", default=str(HARNESS / "mmv3_golden"))
    args = ap.parse_args()

    cases_path = Path(args.cases)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with cases_path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows or "case_id" not in rows[0]:
        raise SystemExit("cases CSV must have case_id column")

    results = []
    for row in rows:
        case_id = row["case_id"]
        per_case_out = out_dir / f"{case_id}.json"
        with tempfile.NamedTemporaryFile(
            "w", suffix=".csv", delete=False, dir=out_dir, prefix=f"case_{case_id}_"
        ) as tmp:
            writer = csv.DictWriter(tmp, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerow(row)
            tmp_csv = tmp.name
        started = time.time()
        proc = subprocess.run(
            [args.golden_bin, "--cases", tmp_csv, "--out", str(per_case_out)],
            capture_output=True, text=True, timeout=600,
        )
        elapsed = round(time.time() - started, 3)
        Path(tmp_csv).unlink(missing_ok=True)
        entry = {
            "case_id": case_id,
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "",
            "elapsed_s": elapsed,
        }
        if per_case_out.is_file():
            payload = json.loads(per_case_out.read_text())
            per_case = payload.get("cases", payload) if isinstance(payload, dict) else payload
            if isinstance(per_case, list) and per_case:
                item = per_case[0]
                entry.update({
                    "pass": bool(item.get("pass")),
                    "mere": item.get("mere"),
                    "mare": item.get("mare"),
                    "elem_violations": item.get("elem_violations"),
                    "seed": item.get("input_seed"),
                })
            elif isinstance(per_case, dict):
                entry.update({
                    "pass": bool(per_case.get("pass")),
                    "mere": per_case.get("mere"),
                    "mare": per_case.get("mare"),
                    "elem_violations": per_case.get("elem_violations"),
                    "seed": per_case.get("input_seed"),
                })
        if proc.returncode != 0:
            entry["stderr_tail"] = proc.stderr.strip().splitlines()[-5:]
        results.append(entry)
        print(f"{case_id}: pass={entry.get('pass')} mere={entry.get('mere')} mare={entry.get('mare')} rc={proc.returncode}")

    all_pass = all(r.get("pass") for r in results) and len(results) == len(rows)
    manifest = {
        "protocol": "per_case_independent_process",
        "rationale": "CANN 9.1.0 aclnnTransMatmulWeight in-process 2nd+ call corruption (environment defect, functional-hunt/hunt-report.md); single conversion per process is clean",
        "cases_csv": str(cases_path),
        "case_count": len(results),
        "all_pass": all_pass,
        "results": results,
    }
    (out_dir / "golden-acceptance.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"ALL_PASS={all_pass}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
