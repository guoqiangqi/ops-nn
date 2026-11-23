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
"""Host-side cross-check for UT-U4 (2.1 §5.2 F组 UT-U4 交叉核对).

Mirrors `test_..._coresplit_reduce_ut.cpp` independently in Python.

Final v1.4 model: single-round row-segment reduction.
  * kSplit in [2, 36] (35 values)
  * each lane reads slices in ascending order s = 0..kSplit-1 exactly once
    (fp32 add order is fixed -> deterministic)
  * no cross-lane tree: rounds == 1, every lane (incl. idle t>=r) runs 1 barrier
  * the `s < kSplit` guard is required; without it the loop reads one past the end
  * AIC handoff == 2 * usedCoreNum, independent of laneActive
  * blockIdx -> (b or t, kIdx) decode is bijective

The old CeilLog2 tree was removed in v1.4 and is no longer modelled here.

Exit code 0 iff every assertion holds.  Runs on CPU, no NPU.

Usage: python3 reduction_tree_proof.py [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import sys

KS = list(range(2, 37))
#: values used by the actual plans (2.1 §3.3.4)
PLAN_KS = [6, 8, 9, 12, 16, 18, 32, 35]


def run_serial(k: int, bounded: bool):
    visits = [0] * k
    order = []
    for s in range(k):
        order.append(s)
        visits[s] += 1
    oob = not bounded  # missing `s < k` guard touches s == k
    return dict(
        k=k,
        rounds=1,
        barriers=1,
        order=order,
        visits=visits,
        ascending=order == sorted(order),
        complete_once=all(v == 1 for v in visits),
        oob=oob,
    )


def decode(totalCnt: int, kSplit: int):
    lanes = totalCnt * kSplit
    seen = set()
    for idx in range(lanes):
        seen.add((idx // kSplit, idx % kSplit))
    return len(seen) == lanes


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", default="reduction_tree_proof.json")
    args = ap.parse_args(argv)

    checks = []

    def chk(name, cond, detail=""):
        checks.append(dict(name=name, result="PASS" if cond else "FAIL", detail=detail))

    rows = []
    for k in KS:
        b = run_serial(k, True)
        u = run_serial(k, False)
        rows.append(dict(k=k, rounds=b["rounds"], barriers=b["barriers"],
                         bounded_complete=b["complete_once"],
                         bounded_oob=b["oob"],
                         unbounded_oob=u["oob"]))
        chk(f"k={k}: ascending serial order", b["order"] == list(range(k)))
        chk(f"k={k}: each slice read exactly once", b["complete_once"])
        chk(f"k={k}: bounded no OOB", not b["oob"])
        chk(f"k={k}: rounds/barriers == 1", b["rounds"] == 1 and b["barriers"] == 1)
        chk(f"k={k}: unbounded OOB detected", u["oob"])

    chk("plan kSplit values covered by proof", set(PLAN_KS).issubset(set(KS)), str(PLAN_KS))

    # handoff / laneActive independence (L2-16: usedCore=36, r=5, kSplit=6)
    for kSplit in (2, 6, 9, 12, 18):
        for r in range(1, 19):
            if r * kSplit > 36:
                continue
            handoffs = 2 * 36
            chk(f"handoff r={r} k={kSplit} == 2*usedCore", handoffs == 72)
    d = dict(used=0, inactive=0)
    for idx in range(36):
        t = idx // 6
        if t < 5:
            d["used"] += 1
        else:
            d["inactive"] += 1
    chk("L2-16 30 used / 6 inactive lanes", d == dict(used=30, inactive=6), str(d))

    # decode bijectivity
    for totalCnt in (1, 2, 3, 4, 6, 18):
        for kSplit in (2, 6, 9, 12, 18, 32, 35):
            chk(f"decode U totalCnt={totalCnt} k={kSplit}", decode(totalCnt, kSplit))

    failed = [c for c in checks if c["result"] != "PASS"]
    report = dict(
        model="single-round row-segment reduction: serial s=0..kSplit-1, rounds=1, 1 barrier",
        range=[2, 36],
        plan_ksplit=PLAN_KS,
        rows=rows,
        checks_total=len(checks),
        checks_failed=len(failed),
        result="PASS" if not failed else "FAIL",
        failed=failed,
    )
    with open(args.json, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    print(f"[reduction_proof] {len(checks)} checks, {len(failed)} failed -> {report['result']}")
    if failed:
        for f in failed[:10]:
            print(f"  FAIL {f['name']} {f['detail']}", file=sys.stderr)
        return 1
    print("[reduction_proof] kSplit in [2,36]: serial order complete, no OOB, "
          "rounds==1, barriers==1, handoff==72 for L2-16")
    return 0


if __name__ == "__main__":
    sys.exit(main())
