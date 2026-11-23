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
"""Assertion checker for the negative / edge ST cases (L2-01, L2-06..09).

ttk CSV has no "expect failure" column, so the negative rows are run through the
normal ST entry and this script validates the *log/result* afterwards:

  * the process must not crash (no SIGSEGV/SIGABRT/SIGBUS, no timeout);
  * an explicit parameter-check error must be present and mention the offending
    attribute (groups / strides / pads / dtype);
  * L2-01 (Di=0) has no pre-declared expectation: first execution *freezes* the
    behaviour (clear error code or empty output, never a crash).  The observed
    behaviour is written to the report so it can be back-filled into the plan
    (2.1 §4.3 E-5).

Usage:
    python3 check_negative.py --log run.log --result ttk_..._result.csv --out negative_check.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import sys

#: case -> (must-match keyword regex, human description)
EXPECT = {
    "L2-06": (r"(?i)group", "illegal groups (Cin=64, groups=3)"),
    "L2-07": (r"(?i)stride", "illegal strides N dim = 2"),
    "L2-08": (r"(?i)pad", "illegal negative pads"),
    "L2-09": (r"(?i)(dtype|data ?type)", "mixed filter/out_backprop dtype"),
}
FREEZE_CASES = {"L2-01": "Di=0 empty tensor: freeze observed behaviour (E-5)"}
CRASH = re.compile(r"(?i)(segmentation fault|sigsegv|sigabrt|sigbus|core dumped|"
                   r"terminate called|Aborted)")


def load_log(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        return fh.read()


def case_blocks(text):
    """Split a ttk/UT log into per-testcase blocks (best effort)."""
    lines = text.splitlines()
    blocks = {}
    cur = None
    for ln in lines:
        m = re.search(r"(L2-0[1-9])", ln)
        if m:
            cur = m.group(1)
            blocks.setdefault(cur, [])
        if cur is not None:
            blocks[cur].append(ln)
    # a single-case log (no case ids in lines): attribute everything to `--case`
    return blocks


def result_rows(path):
    rows = {}
    if not path or not os.path.isfile(path):
        return rows
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            name = r.get("testcase_name") or r.get("case") or ""
            for cid in list(EXPECT) + list(FREEZE_CASES):
                if cid in name:
                    rows[cid] = r
    return rows


def check(text, case_filter=None):
    blocks = case_blocks(text)
    out = []
    ids = [case_filter] if case_filter else (list(EXPECT) + list(FREEZE_CASES))
    for cid in ids:
        body = "\n".join(blocks.get(cid, [])) if blocks else text
        crashed = bool(CRASH.search(body))
        timeout = bool(re.search(r"(?i)timeout|timed out", body))
        if cid in FREEZE_CASES:
            # no pass/fail: freeze whatever the operator does, as long as it does not crash
            verdict = "PASS" if not crashed and not timeout else "FAIL"
            out.append(dict(case=cid, expectation=FREEZE_CASES[cid],
                            observed_keyword=("crash" if crashed else "no-crash"),
                            verdict=verdict,
                            note="record observed behaviour for 2.1 §4.3 E-5"))
            continue
        pat, desc = EXPECT[cid]
        hit = re.search(pat, body) is not None
        verdict = "PASS" if (hit and not crashed and not timeout) else "FAIL"
        out.append(dict(case=cid, expectation=desc,
                        observed_keyword=("keyword-found" if hit else "keyword-missing"),
                        verdict=verdict,
                        note=("crash detected" if crashed else "timeout" if timeout else "")))
    return out


def write(rows, out):
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["case", "expectation", "observed_keyword",
                                           "verdict", "note"])
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", required=True)
    ap.add_argument("--result")
    ap.add_argument("--case")
    ap.add_argument("--out", default="negative_check.csv")
    args = ap.parse_args(argv)
    text = load_log(args.log)
    rows = check(text, args.case)
    for r in rows:
        print(f"{r['case']}: {r['verdict']} ({r['observed_keyword']}) {r['note']}")
    write(rows, args.out)
    return 0 if all(r["verdict"] == "PASS" for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
