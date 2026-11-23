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
"""Byte-level comparison for 口径 A (determinism) and 口径 C① (baseline bit equality).

2.1 §2.4.2 / §2.5: comparison is on *raw bytes* (no npy dtype mapping, which
would silently normalise bf16 payloads).  A single differing byte is a failure;
there is no tolerance and no NaN exemption.

  * ``compare_bins``  one pair  -> one row (P0)
  * ``det_compare``   7 buffers -> all C(7,2)=21 pairs must agree (P5)
  * CLI              ``--a/--b`` or ``--det --dir --case``

Output columns: ``case, buf_a, buf_b, dtype, shape, n_diff_bytes,
first_diff_offset, hex_a, hex_b, verdict`` (2.1 §2.4.2).
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import itertools
import os
import sys

import numpy as np

DTYPE_MAP = {
    "float16": np.float16, "fp16": np.float16,
    "bfloat16": "ml_dtypes.bfloat16", "bf16": "ml_dtypes.bfloat16",
    "float32": np.float32, "fp32": np.float32,
    "int32": np.int32, "int64": np.int64, "uint8": np.uint8,
}

ROW_FIELDS = ["case", "buf_a", "buf_b", "dtype", "shape", "n_diff_bytes",
              "first_diff_offset", "hex_a", "hex_b", "verdict"]


def np_dtype(name):
    ref = DTYPE_MAP[str(name).lower()]
    if isinstance(ref, str):
        mod, attr = ref.split(".")
        return getattr(__import__(mod, fromlist=[attr]), attr)
    return ref


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _diff_bytes(a: bytes, b: bytes):
    n = min(len(a), len(b))
    first = None
    n_diff = abs(len(a) - len(b))
    for i in range(n):
        if a[i] != b[i]:
            n_diff += 1
            if first is None:
                first = i
    if first is None and len(a) != len(b):
        first = n
    return n_diff, first


def compare_bins(case, buf_a, buf_b, dtype="float16", shape=None):
    with open(buf_a, "rb") as fh:
        a = fh.read()
    with open(buf_b, "rb") as fh:
        b = fh.read()
    n_diff, first = _diff_bytes(a, b)
    if first is None:
        hex_a = hex_b = ""
    else:
        off = min(first, max(len(a), len(b)) - 1)
        hex_a = a[off:off + 8].hex() if off < len(a) else "<eof>"
        hex_b = b[off:off + 8].hex() if off < len(b) else "<eof>"
    return dict(
        case=case, buf_a=os.path.basename(buf_a), buf_b=os.path.basename(buf_b),
        dtype=str(dtype), shape=("x".join(str(x) for x in shape) if shape else ""),
        n_diff_bytes=n_diff, first_diff_offset=("" if first is None else first),
        hex_a=hex_a, hex_b=hex_b,
        verdict="PASS" if n_diff == 0 else "FAIL",
    )


DET_PATTERNS = ["{case}_same_{i}.bin", "{case}_p{p}_{i}.bin"]


def det_buffers(det_dir, case):
    """Resolve the 7 determinism buffers: same 1..3 + p1/p2 x 1..2."""
    bufs = []
    for i in (1, 2, 3):
        p = os.path.join(det_dir, f"{case}_same_{i}.bin")
        if os.path.isfile(p):
            bufs.append(p)
    for pi in (1, 2):
        for i in (1, 2):
            p = os.path.join(det_dir, f"{case}_p{pi}_{i}.bin")
            if os.path.isfile(p):
                bufs.append(p)
    return bufs


def det_compare(det_dir, case, shape=None, dtype="float16", buffers=None):
    bufs = buffers or det_buffers(det_dir, case)
    rows = []
    if len(bufs) != 7:
        rows.append(dict(case=case, buf_a="", buf_b="", dtype=str(dtype),
                         shape=("x".join(str(x) for x in shape) if shape else ""),
                         n_diff_bytes="", first_diff_offset="", hex_a="", hex_b="",
                         verdict="FAIL", note=f"expected 7 buffers, found {len(bufs)}"))
        return dict(verdict="FAIL", n_buffers=len(bufs), rows=rows)
    for a, b in itertools.combinations(bufs, 2):
        rows.append(compare_bins(case, a, b, dtype=dtype, shape=shape))
    ok = all(r["verdict"] == "PASS" for r in rows)
    return dict(verdict="PASS" if ok else "FAIL", n_buffers=7, rows=rows,
                sha256={os.path.basename(p): _sha256(p) for p in bufs})


def write_rows(rows, out_csv):
    if not rows:
        return
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    fields = list(ROW_FIELDS)
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def selftest():
    import tempfile
    fails = []

    def chk(name, cond):
        print(f"[bitwise selftest] {name}: {'PASS' if cond else 'FAIL'}")
        if not cond:
            fails.append(name)

    with tempfile.TemporaryDirectory() as d:
        path_a = os.path.join(d, "a.bin")
        path_b = os.path.join(d, "b.bin")
        path_c = os.path.join(d, "c.bin")
        np.arange(16, dtype=np.float16).tofile(path_a)
        np.arange(16, dtype=np.float16).tofile(path_b)
        r = compare_bins("case", path_a, path_b, shape=(16,))
        chk("identical -> PASS n_diff=0", r["verdict"] == "PASS" and r["n_diff_bytes"] == 0)
        arr = np.arange(16, dtype=np.float16)
        arr[5] = np.float16(99.0)
        arr.tofile(path_c)
        r = compare_bins("case", path_a, path_c, shape=(16,))
        chk("one element differs -> FAIL at byte 10",
            r["verdict"] == "FAIL" and r["first_diff_offset"] == 10 and r["n_diff_bytes"] == 2)
        for i in (1, 2, 3):
            np.arange(16, dtype=np.float16).tofile(os.path.join(d, f"case_same_{i}.bin"))
        for p in (1, 2):
            for i in (1, 2):
                np.arange(16, dtype=np.float16).tofile(os.path.join(d, f"case_p{p}_{i}.bin"))
        rep = det_compare(d, "case", shape=(16,))
        chk("7 buffers identical -> PASS with 21 pairs",
            rep["verdict"] == "PASS" and len(rep["rows"]) == 21)
        arr = np.arange(16, dtype=np.float16)
        arr[7] = np.float16(-1.0)
        arr.tofile(os.path.join(d, "case_p2_2.bin"))
        rep = det_compare(d, "case", shape=(16,))
        chk("7 buffers (one corrupt) -> FAIL", rep["verdict"] == "FAIL")
    if fails:
        print(f"[bitwise selftest] FAILED: {fails}", file=sys.stderr)
        return 1
    print("[bitwise selftest] all checks passed")
    return 0


def parse_shape(text):
    """Accept both `1,64,1,32,32` (bitwise CLI) and `1x64x1x32x32` (harness form)."""
    if not text:
        return None
    cleaned = text.strip().replace("X", "x").replace("x", ",")
    return tuple(int(x) for x in cleaned.split(",") if x.strip() != "")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a")
    ap.add_argument("--b")
    ap.add_argument("--det", action="store_true")
    ap.add_argument("--dir")
    ap.add_argument("--case", default="case")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--shape", default="")
    ap.add_argument("--out", default="bitwise_compare.csv")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    shape = parse_shape(args.shape)
    if args.selftest:
        return selftest()
    if args.det:
        if not args.dir:
            ap.error("--det needs --dir")
        rep = det_compare(args.dir, args.case, shape=shape, dtype=args.dtype)
        write_rows(rep["rows"], args.out)
        print(f"[det] {args.case}: {rep['verdict']} ({len(rep['rows'])} pairs)")
        for r in rep["rows"]:
            if r["verdict"] != "PASS":
                print(f"  {r['buf_a']} vs {r['buf_b']}: n_diff={r['n_diff_bytes']} "
                      f"first={r['first_diff_offset']} {r['hex_a']}/{r['hex_b']}")
        return 0 if rep["verdict"] == "PASS" else 1
    if not (args.a and args.b):
        ap.error("need --a and --b (or --det --dir)")
    row = compare_bins(args.case, args.a, args.b, dtype=args.dtype, shape=shape)
    write_rows([row], args.out)
    print(f"[bitwise] {row['verdict']}: n_diff_bytes={row['n_diff_bytes']} "
          f"first={row['first_diff_offset']}")
    return 0 if row["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
