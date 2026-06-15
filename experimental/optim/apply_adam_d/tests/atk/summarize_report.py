#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd. CANN Open Software License Agreement Version 2.0.
"""Summarize an ATK report xlsx into a compact per-case pass/fail table (var/m/v max errors)."""
import ast
import glob
import os
import sys

import pandas as pd


def find_xlsx(arg):
    if arg and arg.endswith(".xlsx"):
        return arg
    base = arg or os.path.join(os.path.dirname(os.path.abspath(__file__)), "atk_output")
    xs = sorted(glob.glob(os.path.join(base, "**", "*.xlsx"), recursive=True))
    return xs[-1] if xs else None


def main():
    xlsx = find_xlsx(sys.argv[1] if len(sys.argv) > 1 else None)
    if not xlsx:
        print("no xlsx found")
        return 1
    print("report:", xlsx)
    df = pd.ExcelFile(xlsx).parse("statistic")
    dtc = next(c for c in df.columns if "dtype" in c)
    npass = 0
    rows = []
    for _, r in df.iterrows():
        cid = r["编号"]
        try:
            dtypes = ast.literal_eval(r[dtc])["inputs"]
            dt = dtypes[0][0]
        except Exception:
            dt = "?"
        shape = r.get("输入shape", "?")
        detail = r.get("精度详情", "")
        ok = True
        per = {}
        try:
            d = ast.literal_eval(detail)
            for item in list(d.values())[0]:
                fn = item.get("filename", "")
                res = item.get("result", False)
                mr = item.get("max_rel_diff", None)
                ma = item.get("max_abs_diff", None)
                per[fn] = (res, mr, ma)
                ok = ok and bool(res)
        except Exception as e:
            ok = None
        npass += 1 if ok else 0
        rows.append((cid, dt, str(shape)[:24], "PASS" if ok else "FAIL", per))
    rows.sort(key=lambda x: x[0])
    print("%-4s %-6s %-26s %-5s  per-output (result, max_rel, max_abs)" % ("id", "dtype", "shape", "ok"))
    for cid, dt, shape, ok, per in rows:
        ptxt = "  ".join("%s:%s/mr=%s/ma=%s" % (k, p[0], _fmt(p[1]), _fmt(p[2])) for k, p in per.items())
        print("%-4s %-6s %-26s %-5s  %s" % (cid, dt, shape, ok, ptxt))
    print("\nTOTAL %d cases, PASS %d" % (len(rows), npass))
    return 0


def _fmt(x):
    return "%.2e" % x if isinstance(x, (int, float)) else str(x)


if __name__ == "__main__":
    sys.exit(main())
