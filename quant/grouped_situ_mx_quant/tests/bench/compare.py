# -----------------------------------------------------------------------------------------------------------
# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bit-compare the bench outputs of two GroupedSituMxQuant packages.

Compares, per case:
  - y.bin      and mxscale.bin byte-by-byte inside validRows (both sides must agree)
  - padding rows must be the 0xA5 sentinel on BOTH sides (the do-not-write contract)

Usage:
    python3 compare.py --gold out_recipes --test out_opsnn [--cases cases] [--report report.md]
"""

import argparse
import json
import os

import numpy as np

SENTINEL = 0xA5


def read_meta(out_dir, case_id):
    meta = {}
    with open(os.path.join(out_dir, case_id, "meta.txt")) as f:
        for line in f:
            if "=" not in line:
                continue
            k, v = line.strip().split("=", 1)
            meta[k] = v
    meta["validRows"] = int(meta["validRows"])
    meta["epr"] = int(meta["epr"])
    meta["scaleColNum"] = int(meta["scaleColNum"])
    meta["padTouched"] = int(meta["padTouched"])
    return meta


def list_cases(d):
    return sorted(
        x
        for x in os.listdir(d)
        if x.startswith("c") and os.path.isdir(os.path.join(d, x))
    )


def compare_case(gold_dir, test_dir, case_id):
    gm = read_meta(gold_dir, case_id)
    tm = read_meta(test_dir, case_id)
    if (gm["validRows"], gm["epr"], gm["scaleColNum"]) != (
        tm["validRows"],
        tm["epr"],
        tm["scaleColNum"],
    ):
        return "FAIL", "meta mismatch: gold %s vs test %s" % (gm, tm)

    epr = gm["epr"]
    scn = gm["scaleColNum"]
    valid = gm["validRows"]

    gy = np.fromfile(os.path.join(gold_dir, case_id, "y.bin"), dtype=np.uint8)
    ty = np.fromfile(os.path.join(test_dir, case_id, "y.bin"), dtype=np.uint8)
    gs = np.fromfile(os.path.join(gold_dir, case_id, "mxscale.bin"), dtype=np.uint8)
    ts = np.fromfile(os.path.join(test_dir, case_id, "mxscale.bin"), dtype=np.uint8)

    # y: compare valid rows byte-wise
    n_rows_y = min(len(gy), len(ty)) // epr
    if n_rows_y < valid:
        return "FAIL", "y.bin too small: gold %d bytes, test %d bytes" % (
            len(gy),
            len(ty),
        )
    for r in range(valid):
        g, t = gy[r * epr : (r + 1) * epr], ty[r * epr : (r + 1) * epr]
        if not np.array_equal(g, t):
            idx = int(np.flatnonzero(g != t)[0])
            return "FAIL", "y mismatch at row %d col %d: gold=0x%02x test=0x%02x" % (
                r,
                idx,
                g[idx],
                t[idx],
            )
    # mxscale: compare valid rows byte-wise
    n_rows_s = min(len(gs), len(ts)) // scn
    if n_rows_s < valid:
        return "FAIL", "mxscale.bin too small: gold %d bytes, test %d bytes" % (
            len(gs),
            len(ts),
        )
    for r in range(valid):
        g, t = gs[r * scn : (r + 1) * scn], ts[r * scn : (r + 1) * scn]
        if not np.array_equal(g, t):
            idx = int(np.flatnonzero(g != t)[0])
            return (
                "FAIL",
                "mxscale mismatch at row %d col %d: gold=0x%02x test=0x%02x"
                % (r, idx, g[idx], t[idx]),
            )

    # padding rows: sentinel contract on both sides
    pad_bad = []
    if gm["padTouched"] != 0:
        pad_bad.append("gold padTouched=%d" % gm["padTouched"])
    if tm["padTouched"] != 0:
        pad_bad.append("test padTouched=%d" % tm["padTouched"])
    if pad_bad:
        return "FAIL", "padding rows written: %s" % ", ".join(pad_bad)

    return "PASS", "validRows=%d, y/mxscale byte-identical, padding untouched" % valid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gold", required=True, help="output dir of the reference run (recipes)"
    )
    parser.add_argument(
        "--test", required=True, help="output dir of the ported run (ops-nn)"
    )
    parser.add_argument(
        "--cases", default=None, help="cases dir (only used to cross-check input md5)"
    )
    parser.add_argument("--report", default="compare_report.md")
    args = parser.parse_args()

    gold_cases = set(list_cases(args.gold))
    test_cases = set(list_cases(args.test))
    if gold_cases != test_cases:
        print(
            "[ERROR] case sets differ: only-gold=%s only-test=%s"
            % (gold_cases - test_cases, test_cases - gold_cases)
        )
        raise SystemExit(2)

    results = {}
    for cid in sorted(gold_cases):
        status, detail = compare_case(args.gold, args.test, cid)
        results[cid] = (status, detail)
        print("%-32s %-4s %s" % (cid, status, detail))

    n_pass = sum(1 for s, _ in results.values() if s == "PASS")
    n_fail = len(results) - n_pass

    with open(args.report, "w") as f:
        f.write("# GroupedSituMxQuant bit-compare report\n\n")
        f.write(
            "- gold: `%s`\n- test: `%s`\n- total: %d, PASS: %d, FAIL: %d\n\n"
            % (args.gold, args.test, len(results), n_pass, n_fail)
        )
        f.write("| case | result | detail |\n|---|---|---|\n")
        for cid in sorted(results):
            s, d = results[cid]
            f.write("| %s | %s | %s |\n" % (cid, s, d.replace("|", "\\|")))
        if args.cases and os.path.exists(os.path.join(args.cases, "manifest.json")):
            manifest = json.load(open(os.path.join(args.cases, "manifest.json")))
            f.write("\n## input fingerprint\n\n")
            for cid, fp in manifest.items():
                f.write("- %s: x=%s tokens=%s\n" % (cid, fp["x"], fp["tokens"]))

    print(
        "\n=== %d/%d PASS, %d FAIL (report: %s) ==="
        % (n_pass, len(results), n_fail, args.report)
    )
    raise SystemExit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()
