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
"""304B tiling blob patcher for the test-only core-K split injection (2.1 v1.8 §5.5).

The baseline blob is a normal product tiling dump for the same shape (``enable=0``).
After rebasing onto the latest upstream master the polyphase fields moved to the
tail, so the core-K-split block starts at 280 (no padding byte) and the total is
304B. The patch keeps the payload ``[0,280)`` untouched and writes, little-endian:

    [280] enable=1   [281] mode   [282] kSplit   [283] rounds
    [284..287] usedCore   [288..291] tailBlocks   [292..295] sliceCout
    [296..299] wspOffset  [300..303] reservedK=0     total 304, %8==0

Only the harness tiling buffer is modified — the product ``CalcCoreKSplit`` /
``GetWorkspaceSize`` are not touched (the same shape still yields enable=0/wspK=0
when run normally).

Usage:
    python3 patch_tiling.py --check
    python3 patch_tiling.py --selftest
    python3 patch_tiling.py --base-dir DIR --out-dir DIR [--all] [--case INJ-1]
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = os.path.join(HERE, "cases.json")

BLOB_BYTES = 304
OFF = dict(enable=280, mode=281, num=282, rounds=283,
           used=284, tail=288, slice=292, wsp=296, reserved=300)
EXPECTED_REQUIRED = 4            # INJ-1..4; INJ-5 optional -> 4/5 allowed
EXPECTED_TOTAL = 5


def load_cases(path=CASES):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def check():
    errs = []
    data = load_cases()
    cases = data.get("cases", [])
    if data.get("blob_bytes") != BLOB_BYTES:
        errs.append("blob_bytes must be 304")
    ids = [c["id"] for c in cases]
    if len(ids) != len(set(ids)):
        errs.append("duplicate case ids")
    req = [c for c in cases if c.get("required")]
    if len(req) != EXPECTED_REQUIRED:
        errs.append(f"required injection cases {len(req)} != {EXPECTED_REQUIRED}")
    if len(cases) != EXPECTED_TOTAL:
        errs.append(f"injection cases {len(cases)} != {EXPECTED_TOTAL}")
    for c in cases:
        p = c.get("patch", {})
        for k in ("enable", "mode", "kSplit", "rounds", "usedCore", "tailBlocks",
                  "sliceCout", "wspOffset"):
            if k not in p:
                errs.append(f"{c['id']}: patch missing {k}")
        if p.get("enable") != 1:
            errs.append(f"{c['id']}: patch enable must be 1")
        if p.get("rounds") != 1:
            errs.append(f"{c['id']}: v1.4 rounds must be 1")
        if p.get("wspOffset") != 0:
            errs.append(f"{c['id']}: wspOffset must be 0 for the injection set")
        if p.get("reservedK", 0) != 0:
            errs.append(f"{c['id']}: reservedK must be 0")
        # workspace sizing: align512(wspOffset + wspK) and nSlices*sliceBytes == wspK
        if c.get("nSlices") * c.get("sliceBytes") != c.get("wspK"):
            errs.append(f"{c['id']}: nSlices*sliceBytes != wspK")
        if c.get("blockDim") != p.get("usedCore"):
            errs.append(f"{c['id']}: blockDim must equal usedCore")
        if c.get("blockDim") != c.get("nSlices"):
            errs.append(f"{c['id']}: this set requires usedCore==nSlices (I-f)")
        # shapes / attrs sanity
        if len(c.get("pads", [])) != 6 or len(c.get("strides", [])) != 5:
            errs.append(f"{c['id']}: bad attrs")
        if len(c.get("y", [])) != 5 or len(c.get("filter", [])) != 5:
            errs.append(f"{c['id']}: bad shapes")
    return errs, cases


def patch_blob(base: bytes, case) -> bytes:
    if len(base) < BLOB_BYTES:
        raise ValueError(f"base blob {len(base)} < {BLOB_BYTES}")
    blob = bytearray(base[:BLOB_BYTES])
    p = case["patch"]
    blob[OFF["enable"]] = 1
    blob[OFF["mode"]] = int(p["mode"]) & 0xFF
    blob[OFF["num"]] = int(p["kSplit"]) & 0xFF
    blob[OFF["rounds"]] = int(p["rounds"]) & 0xFF
    struct.pack_into("<I", blob, OFF["used"], int(p["usedCore"]) & 0xFFFFFFFF)
    struct.pack_into("<I", blob, OFF["tail"], int(p["tailBlocks"]) & 0xFFFFFFFF)
    struct.pack_into("<I", blob, OFF["slice"], int(p["sliceCout"]) & 0xFFFFFFFF)
    struct.pack_into("<I", blob, OFF["wsp"], int(p["wspOffset"]) & 0xFFFFFFFF)
    for i in range(4):
        blob[OFF["reserved"] + i] = int(p.get("reservedK", 0)) & 0xFF
    return bytes(blob)


def read_fields(blob: bytes):
    if len(blob) < BLOB_BYTES:
        raise ValueError("blob too short")
    return dict(
        enable=blob[OFF["enable"]], mode=blob[OFF["mode"]], kSplit=blob[OFF["num"]],
        rounds=blob[OFF["rounds"]], usedCore=struct.unpack_from("<I", blob, OFF["used"])[0],
        tailBlocks=struct.unpack_from("<I", blob, OFF["tail"])[0],
        sliceCout=struct.unpack_from("<I", blob, OFF["slice"])[0],
        wspOffset=struct.unpack_from("<I", blob, OFF["wsp"])[0],
        reservedK=list(blob[OFF["reserved"]:OFF["reserved"] + 4]),
        payload_unchanged=None,
    )


def selftest():
    errs, cases = check()
    if errs:
        for e in errs:
            print("CHECK FAILED: " + e, file=sys.stderr)
        return 1
    base = bytes(range(256)) * 2  # 512B synthetic
    base = base[:BLOB_BYTES]
    fails = []

    def chk(name, cond):
        print(f"[inject patch selftest] {name}: {'PASS' if cond else 'FAIL'}")
        if not cond:
            fails.append(name)

    for c in cases:
        blob = patch_blob(base, c)
        f = read_fields(blob)
        exp = c["patch"]
        chk(f"{c['id']} blob bytes==304", len(blob) == BLOB_BYTES)
        chk(f"{c['id']} enable/mode/num/rounds",
            (f["enable"], f["mode"], f["kSplit"], f["rounds"]) ==
            (1, exp["mode"], exp["kSplit"], exp["rounds"]))
        chk(f"{c['id']} used/tail/slice/wsp",
            (f["usedCore"], f["tailBlocks"], f["sliceCout"], f["wspOffset"]) ==
            (exp["usedCore"], exp["tailBlocks"], exp["sliceCout"], exp["wspOffset"]))
        chk(f"{c['id']} reservedK", f["reservedK"] == [0, 0, 0, 0])
        chk(f"{c['id']} payload [0,280) untouched", blob[:OFF["enable"]] == base[:OFF["enable"]])
    chk("required cases == 4 and total == 5", len(cases) == 5)
    if fails:
        print(f"[inject patch selftest] FAILED: {fails}", file=sys.stderr)
        return 1
    print("[inject patch selftest] all checks passed")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases", default=CASES)
    ap.add_argument("--base-dir", help="directory with <case>_tiling.bin product dumps")
    ap.add_argument("--out-dir", help="output directory for <case>_inject_tiling.bin")
    ap.add_argument("--case", action="append", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    errs, cases = check()
    if errs:
        for e in errs:
            print("CHECK FAILED: " + e, file=sys.stderr)
        return 1
    if args.selftest:
        return selftest()
    if args.check and not (args.base_dir and args.out_dir):
        print(f"check OK: {len(cases)} injection cases (INJ-1..4 required, INJ-5 optional), "
              f"304B blob, v1.4 rounds=1")
        return 0
    if not args.base_dir or not args.out_dir:
        ap.error("need --base-dir and --out-dir (or --check/--selftest)")
    os.makedirs(args.out_dir, exist_ok=True)
    wanted = set(args.case)
    report = []
    for c in cases:
        if wanted and c["id"] not in wanted:
            continue
        src = os.path.join(args.base_dir, f"{c['id']}_tiling.bin")
        if not os.path.isfile(src):
            print(f"[warn] missing baseline dump {src}", file=sys.stderr)
            continue
        with open(src, "rb") as fh:
            base = fh.read()
        if len(base) < BLOB_BYTES:
            print(f"[warn] {src} too short", file=sys.stderr)
            continue
        if base[OFF["enable"]] != 0:
            print(f"[warn] {src} is not a baseline (enable!=0) dump", file=sys.stderr)
            continue
        blob = patch_blob(base, c)
        out = os.path.join(args.out_dir, f"{c['id']}_inject_tiling.bin")
        with open(out, "wb") as fh:
            fh.write(blob)
        fields = read_fields(blob)
        fields["case"] = c["id"]
        fields["expected"] = c["patch"]
        fields["wspK"] = c["wspK"]
        fields["nSlices"] = c["nSlices"]
        fields["blockDim"] = c["blockDim"]
        report.append(fields)
        print(f"[ok] {c['id']}: {out}")
    with open(os.path.join(args.out_dir, "inject_blobs.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    return 0 if report else 2


if __name__ == "__main__":
    sys.exit(main())
