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
"""Collect the core-K-split observability fields from a **tiling data dump**,
with the run log as an optional supplement.

2.1 v1.6 §2.4.2 makes the tiling-data dump the primary source: Release packages
(the produced .run) do not carry OP_LOGD, and this environment ignores
``ASCEND_MODULE_LOG_LEVEL``, so a log-first collector reports MISSING.  The eight
fields live at fixed offsets in the 304-byte tiling block (after the upstream
polyphase-field reordering; the core-K-split fields start at 280):

    280 enableCoreKSplit (u8)      281 coreKSplitMode (u8)
    282 coreKSplitNum (u8)         283 coreKSplitRounds (u8)
    284 coreKSplitUsedCore (u32)   288 coreKSplitTailBlocks (u32)
    292 coreKSplitSliceCout (u32)  296 coreKSplitWspOffset (u32)
    300 reservedK[4]               total 304

The run log (when present) supplements wspBytes / total / path / tilingKey /
estGain.  Field names in the output CSV are unchanged.

The eight fields (2.1 §2.4.2 + 2.2 §14.1/§14.2) are:

    enableCoreKSplit, coreKSplitMode, coreKSplitNum, coreKSplitRounds,
    coreKSplitUsedCore, coreKSplitTailBlocks, coreKSplitSliceCout,
    coreKSplitWspOffset

The tiling code emits a single line (2.2 §14.2)::

    [CoreKSplit] enable=%d mode=%d kSplit=%d totalCnt=%lu r=%lu usedCore=%lu
                 sliceCout=%u wspBytes=%lu rounds=%d estGain=%.4f          (CalcCoreKSplit)

and a second line in GetWorkspaceSize::

    [CoreKSplit] wspOffset=%lu wspBytes=%lu total=%lu

This tool merges both and also records the *last* ``Enable ... tiling`` line (2.1
R-A2: "取最后一次") plus any tiling key found in the log.

CLI::

    python3 collect_path.py --tiling-data-dir DIR --out path_matrix.csv   # preferred
    python3 collect_path.py --tiling-data-bin L0-N-08_tiling.bin --case L0-N-08
    python3 collect_path.py --log run.log --out path_matrix.csv           # log-only fallback
    python3 collect_path.py --tiling-data-dir DIR --log run.log ...       # merged
    python3 collect_path.py --selftest
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys

FIELDS = ["case", "path_last", "path_raw", "tiling_key", "enableCoreKSplit", "coreKSplitMode",
          "coreKSplitNum", "coreKSplitRounds", "coreKSplitUsedCore", "coreKSplitTailBlocks",
          "coreKSplitSliceCout", "coreKSplitWspOffset", "coreKSplitWspBytes",
          "coreKSplitWspTotal", "coreKSplitEstGain", "coreKSplitTotalCnt", "coreKSplitTailR",
          "complete", "source", "raw_lines"]

#: tiling-data layout after rebasing onto the latest upstream master (polyphase
#: fields moved to the tail; core-K-split block starts at 280, total 304B, no pad byte)
TILING_TOTAL_BYTES = 304
TILING_OFFSETS = dict(enable=280, mode=281, num=282, rounds=283,
                      used=284, tail=288, slice=292, wsp_offset=296, reserved=300)

CORE_KEYS = ["enableCoreKSplit", "coreKSplitMode", "coreKSplitNum", "coreKSplitRounds",
             "coreKSplitUsedCore", "coreKSplitTailBlocks", "coreKSplitSliceCout",
             "coreKSplitWspOffset"]

_KV = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=([-+0-9.eE]+)")
_CASE = re.compile(r"(?:run case|testcase_name[=:]|\[case\])\s*([A-Za-z0-9_.\-]+)")
_ENABLE = re.compile(r"Enable\s+([A-Za-z][A-Za-z0-9 _\-]*?)\s+tiling")
_TKEY = re.compile(r"(?:tilingKey|tiling_key)\s*[=:]\s*(\d+)")
_KNOW = re.compile(r"knowledge[_ ]tiling[_ ]success", re.IGNORECASE)


def _to_number(v):
    try:
        if any(c in v for c in ".eE"):
            return float(v)
        return int(v)
    except ValueError:
        return v


def parse_tiling_bin(path, case=None):
    """Read the 8 fields from a raw tiling-data dump (2.1 v1.6 offsets)."""
    import struct
    with open(path, "rb") as fh:
        data = fh.read()
    if len(data) < TILING_TOTAL_BYTES:
        raise ValueError(f"{path}: {len(data)} bytes < {TILING_TOTAL_BYTES}")
    o = TILING_OFFSETS
    rec = dict(
        case=case or os.path.basename(path).replace("_tiling.bin", ""),
        enableCoreKSplit=data[o["enable"]],
        coreKSplitMode=data[o["mode"]],
        coreKSplitNum=data[o["num"]],
        coreKSplitRounds=data[o["rounds"]],
        coreKSplitUsedCore=struct.unpack_from("<I", data, o["used"])[0],
        coreKSplitTailBlocks=struct.unpack_from("<I", data, o["tail"])[0],
        coreKSplitSliceCout=struct.unpack_from("<I", data, o["slice"])[0],
        coreKSplitWspOffset=struct.unpack_from("<I", data, o["wsp_offset"])[0],
        reservedK=list(data[o["reserved"]:o["reserved"] + 4]),
        source="tiling-bin",
        raw_lines=[],
    )
    return rec


def discover_tiling_bins(directory, pattern="{case}_tiling.bin"):
    """Return [(case, path)] for every tiling dump in `directory`."""
    out = []
    if not directory or not os.path.isdir(directory):
        return out
    for name in sorted(os.listdir(directory)):
        if not name.endswith("_tiling.bin"):
            continue
        case = name[: -len("_tiling.bin")]
        out.append((case, os.path.join(directory, name)))
    return out


def parse_log(text, case_filter=None):
    """Return a dict case -> record (merging the two [CoreKSplit] lines)."""
    records = {}
    current = case_filter or "all"
    if case_filter:
        records.setdefault(current, {})
    pending = {}
    for line in text.splitlines():
        m = _CASE.search(line)
        if m and not case_filter:
            current = m.group(1)
            records.setdefault(current, {"raw_lines": []})
        rec = records.setdefault(current, {"raw_lines": []})
        if m and not case_filter:
            rec["path_raw"] = rec.get("path_raw", [])
        if _ENABLE.search(line):
            # 2.1 R-A2: keep the last occurrence
            name = _ENABLE.search(line).group(1).strip()
            rec["path_last"] = name
            rec.setdefault("path_raw", []).append(name)
        tk = _TKEY.search(line)
        if tk:
            rec["tiling_key"] = int(tk.group(1))
        if "CoreKSplit]" in line:
            rec["raw_lines"].append(line.strip())
            kv = dict(_KV.findall(line))
            if "enable" in kv:
                rec["enableCoreKSplit"] = _to_number(kv.get("enable"))
                rec["coreKSplitMode"] = _to_number(kv.get("mode"))
                rec["coreKSplitNum"] = _to_number(kv.get("kSplit"))
                rec["coreKSplitRounds"] = _to_number(kv.get("rounds"))
                rec["coreKSplitUsedCore"] = _to_number(kv.get("usedCore"))
                rec["coreKSplitTailBlocks"] = _to_number(kv.get("tailBlocks", kv.get("r", "")))
                if "tailBlocks" not in kv and "r" in kv and "sliceCout" not in kv:
                    rec["coreKSplitTailBlocks"] = _to_number(kv.get("r"))
                rec["coreKSplitSliceCout"] = _to_number(kv.get("sliceCout"))
                rec["coreKSplitWspBytes"] = _to_number(kv.get("wspBytes"))
                rec["coreKSplitEstGain"] = _to_number(kv.get("estGain"))
                rec["coreKSplitTotalCnt"] = _to_number(kv.get("totalCnt"))
                rec["coreKSplitTailR"] = _to_number(kv.get("r"))
            if "wspOffset" in kv:
                rec["coreKSplitWspOffset"] = _to_number(kv.get("wspOffset"))
                rec["coreKSplitWspBytes"] = _to_number(kv.get("wspBytes"))
                rec["coreKSplitWspTotal"] = _to_number(kv.get("total"))
            if _KNOW.search(line):
                rec["knowledge_tiling"] = True
    return records


def finalize(records):
    out = []
    for case, rec in records.items():
        if not rec.get("raw_lines") and not rec.get("path_last") and rec.get("source") != "tiling-bin":
            continue
        rec["case"] = case
        # T 类的 tailBlocks == r；U 类 tailBlocks == totalCnt（2.1 §3.3.1 D8）
        if rec.get("enableCoreKSplit") == 1 and rec.get("coreKSplitMode") == 2:
            rec["coreKSplitTailBlocks"] = rec.get("coreKSplitTailR", rec.get("coreKSplitTailBlocks"))
        if rec.get("enableCoreKSplit") == 1 and rec.get("coreKSplitMode") == 1:
            rec["coreKSplitTailBlocks"] = rec.get("coreKSplitTotalCnt", rec.get("coreKSplitTailBlocks"))
        missing = [k for k in CORE_KEYS if rec.get(k) in (None, "")]
        rec["complete"] = "YES" if not missing else "MISSING:" + ",".join(missing)
        rec["path_raw"] = ";".join(rec.get("path_raw", []))
        out.append(rec)
    return out


def write_rows(rows, out_csv):
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    with open(os.path.splitext(out_csv)[0] + ".json", "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=2, ensure_ascii=False)
        fh.write("\n")


SAMPLE = """
run case L0-N-01
Enable InnerProduct tiling
[CoreKSplit] enable=1 mode=1 kSplit=32 totalCnt=1 r=1 usedCore=32 sliceCout=128 wspBytes=8388608 rounds=1 estGain=0.8920
[CoreKSplit] wspOffset=0 wspBytes=8388608 total=8388608
run case L0-N-06
Enable InnerProduct tiling
[CoreKSplit] enable=0 mode=0 kSplit=0 totalCnt=36 r=0 usedCore=0 sliceCout=0 wspBytes=0 rounds=0 estGain=0.0000
run case L2-16
Enable InnerProduct tiling
[CoreKSplit] enable=1 mode=2 kSplit=6 totalCnt=185 r=5 usedCore=36 sliceCout=48 wspBytes=1966080 rounds=1 estGain=0.1308
[CoreKSplit] wspOffset=0 wspBytes=1966080 total=1966080
"""


def _make_bin(path, fields):
    """Helper for selftest: build a 304-byte tiling dump from field values."""
    import struct
    data = bytearray(TILING_TOTAL_BYTES)
    data[TILING_OFFSETS["enable"]] = fields["enable"]
    data[TILING_OFFSETS["mode"]] = fields["mode"]
    data[TILING_OFFSETS["num"]] = fields["num"]
    data[TILING_OFFSETS["rounds"]] = fields["rounds"]
    struct.pack_into("<I", data, TILING_OFFSETS["used"], fields["used"])
    struct.pack_into("<I", data, TILING_OFFSETS["tail"], fields["tail"])
    struct.pack_into("<I", data, TILING_OFFSETS["slice"], fields["slice"])
    struct.pack_into("<I", data, TILING_OFFSETS["wsp_offset"], fields["wsp_offset"])
    for i, b in enumerate(fields.get("reservedK", [0, 0, 0, 0])):
        data[TILING_OFFSETS["reserved"] + i] = b
    with open(path, "wb") as fh:
        fh.write(data)
    return path


def selftest():
    rows = finalize(parse_log(SAMPLE))
    by = {r["case"]: r for r in rows}
    fails = []

    def chk(name, cond):
        print(f"[collect selftest] {name}: {'PASS' if cond else 'FAIL'}")
        if not cond:
            fails.append(name)

    u = by["L0-N-01"]
    chk("U case fields", (u["enableCoreKSplit"], u["coreKSplitMode"], u["coreKSplitNum"],
                          u["coreKSplitRounds"], u["coreKSplitUsedCore"],
                          u["coreKSplitTailBlocks"], u["coreKSplitSliceCout"],
                          u["coreKSplitWspBytes"]) == (1, 1, 32, 1, 32, 1, 128, 8388608))
    chk("U case complete", u["complete"] == "YES")
    b = by["L0-N-06"]
    chk("non-split case recorded as enable=0", b["enableCoreKSplit"] == 0)
    t = by["L2-16"]
    chk("T case tailBlocks==r and wsp", t["coreKSplitTailBlocks"] == 5
        and t["coreKSplitWspBytes"] == 1966080 and t["coreKSplitMode"] == 2)
    chk("wspOffset merged from second line", t["coreKSplitWspOffset"] == 0
        and t["coreKSplitWspTotal"] == 1966080)
    chk("last Enable line kept", t["path_last"] == "InnerProduct")

    # ---- tiling-data dump parsing (primary path, 2.1 v1.6 offsets) ----
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = _make_bin(os.path.join(d, "L0-N-08_tiling.bin"),
                      dict(enable=1, mode=1, num=32, rounds=1, used=32, tail=1,
                           slice=128, wsp_offset=0))
        r = parse_tiling_bin(p, "L0-N-08")
        chk("bin: L0-N-08 8 fields",
            (r["enableCoreKSplit"], r["coreKSplitMode"], r["coreKSplitNum"],
             r["coreKSplitRounds"], r["coreKSplitUsedCore"], r["coreKSplitTailBlocks"],
             r["coreKSplitSliceCout"], r["coreKSplitWspOffset"]) == (1, 1, 32, 1, 32, 1, 128, 0))
        chk("bin: reservedK zero", r["reservedK"] == [0, 0, 0, 0])
        p2 = _make_bin(os.path.join(d, "C-T1'_tiling.bin"),
                       dict(enable=1, mode=2, num=18, rounds=1, used=36, tail=2,
                            slice=240, wsp_offset=115605504))
        r2 = parse_tiling_bin(p2, "C-T1'")
        chk("bin: T wspOffset", r2["coreKSplitWspOffset"] == 115605504
            and r2["coreKSplitMode"] == 2 and r2["coreKSplitTailBlocks"] == 2)
        merged = finalize({r["case"]: r})
        chk("bin: complete YES", merged[0]["complete"] == "YES"
            and merged[0]["source"] == "tiling-bin")
        found = discover_tiling_bins(d)
        chk("bin: discover 2 dumps", len(found) == 2)
        # non-split dump keeps the D0 defaults
        p3 = _make_bin(os.path.join(d, "C-B1_tiling.bin"),
                       dict(enable=0, mode=0, num=1, rounds=0, used=0, tail=0,
                            slice=0, wsp_offset=0))
        r3 = parse_tiling_bin(p3, "C-B1")
        chk("bin: non-split defaults", r3["enableCoreKSplit"] == 0
            and r3["coreKSplitNum"] == 1 and r3["coreKSplitUsedCore"] == 0)
    if fails:
        print(f"[collect selftest] FAILED: {fails}", file=sys.stderr)
        return 1
    print("[collect selftest] all checks passed")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log")
    ap.add_argument("--case")
    ap.add_argument("--tiling-data-bin", help="raw 304-byte tiling dump for one case")
    ap.add_argument("--tiling-data-dir", help="directory with <case>_tiling.bin dumps")
    ap.add_argument("--out", default="path_matrix.csv")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()

    log_records = {}
    if args.log:
        with open(args.log, encoding="utf-8", errors="replace") as fh:
            log_records = parse_log(fh.read(), args.case)

    # tiling-data dump is authoritative; the log only supplements extra columns
    records = {}
    try:
        if args.tiling_data_bin:
            case = args.case or os.path.basename(args.tiling_data_bin).replace("_tiling.bin", "")
            records[case] = parse_tiling_bin(args.tiling_data_bin, case)
        elif args.tiling_data_dir:
            for case, path in discover_tiling_bins(args.tiling_data_dir):
                if args.case and case != args.case:
                    continue
                records[case] = parse_tiling_bin(path, case)
    except (OSError, ValueError) as exc:
        print(f"[error] tiling-data dump: {exc}", file=sys.stderr)
        return 1
    for case, rec in log_records.items():
        if case in records:
            for k, v in rec.items():
                if k in ("raw_lines",):
                    records[case][k] = list(records[case].get(k, [])) + list(v)
                    continue
                if v not in (None, ""):
                    records[case].setdefault(k, v)
            records[case]["source"] = "tiling-bin+log"
        else:
            records[case] = rec
    rows = finalize(records)
    if not rows:
        print("[warn] neither tiling-data dump nor [CoreKSplit]/Enable log found", file=sys.stderr)
        return 1
    write_rows(rows, args.out)
    for r in rows:
        print(f"{r['case']}: enable={r.get('enableCoreKSplit')} mode={r.get('coreKSplitMode')} "
              f"kSplit={r.get('coreKSplitNum')} usedCore={r.get('coreKSplitUsedCore')} "
              f"wsp={r.get('coreKSplitWspBytes')} estGain={r.get('coreKSplitEstGain')} "
              f"complete={r['complete']}")
    return 0 if all(r["complete"] == "YES" for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
