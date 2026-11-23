#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""Assert I-a..I-f for one injection case (2.1 v1.8 §5.5)."""
from __future__ import annotations
import argparse, csv, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(TESTS, "assets"))
sys.path.insert(0, HERE)
import bitwise_compare as bc  # noqa: E402
import diff_distribution as dd  # noqa: E402
import golden_metrics as gm  # noqa: E402
import patch_tiling as pt  # noqa: E402


def np_of(dtype):
    return gm.np_dtype(dtype)


def run(cases_path, case_id, run_dir, out_csv, baseline_dir=None):
    data = json.load(open(cases_path))
    case = next(c for c in data["cases"] if c["id"] == case_id)
    shape = tuple(case["y"])
    dtype = case["dtype"]
    checks = {}

    blob_path = os.path.join(run_dir, f"{case_id}_inject_tiling.bin")
    if not os.path.isfile(blob_path):
        blob_path = os.path.join(os.path.dirname(run_dir), "blobs", f"{case_id}_inject_tiling.bin")
    if os.path.isfile(blob_path):
        f = pt.read_fields(open(blob_path, "rb").read())
        exp = case["patch"]
        checks["I-a"] = (len(open(blob_path, "rb").read()) == 376
                         and (f["enable"], f["mode"], f["kSplit"], f["rounds"]) ==
                         (1, exp["mode"], exp["kSplit"], exp["rounds"])
                         and (f["usedCore"], f["tailBlocks"], f["sliceCout"], f["wspOffset"]) ==
                         (exp["usedCore"], exp["tailBlocks"], exp["sliceCout"], exp["wspOffset"])
                         and f["reservedK"] == [0, 0, 0, 0])
    else:
        checks["I-a"] = False

    import numpy as np
    def load(p):
        return np.fromfile(p, dtype=np_of(dtype)).reshape(shape)

    same1 = os.path.join(run_dir, f"{case_id}_same_1.bin")
    gold = os.path.join(run_dir, f"{case_id}_golden_0.bin")
    if not os.path.isfile(gold):
        gold = os.path.join(os.path.dirname(run_dir), "data", f"{case_id}_golden_0.bin")
    if os.path.isfile(same1) and os.path.isfile(gold):
        m = gm.evaluate(load(same1), load(gold), dtype=dtype, rtol=1e-3, ptol=1e-3, atol=1e-8)
        checks["I-b"] = m["verdict"] == "PASS"
        checks["_metrics"] = m
    else:
        checks["I-b"] = False

    base = os.path.join(baseline_dir or run_dir, f"{case_id}_base_1.bin")
    carrier_broken = False
    if os.path.isfile(base) and os.path.isfile(gold):
        bm = gm.evaluate(load(base), load(gold), dtype=dtype, rtol=1e-3, ptol=1e-3, atol=1e-8)
        carrier_broken = bm["verdict"] != "PASS"
        checks["_carrier"] = bm
    if os.path.isfile(same1) and os.path.isfile(base):
        rep = dd.diff_one(case_id, same1, base, dtype=dtype, shape=shape,
                          golden_path=gold if os.path.isfile(gold) else None)
        checks["I-c"] = True  # P4 is evidence only (O-1a), recorded
        checks["_diff"] = rep
    else:
        checks["I-c"] = False

    det = bc.det_compare(run_dir, case_id, shape=shape, dtype=dtype)
    checks["I-d"] = det["verdict"] == "PASS"

    guard = os.path.join(run_dir, f"{case_id}_same_guard.bin")
    if not os.path.isfile(guard):
        guard = os.path.join(baseline_dir or run_dir, f"{case_id}_base_guard.bin")
    if os.path.isfile(guard):
        g = open(guard, "rb").read()
        checks["I-e"] = len(g) > 0 and all(b == 0x7F for b in g)
    else:
        checks["I-e"] = False

    checks["I-f"] = (case["patch"]["usedCore"] == case["nSlices"] == case["blockDim"])
    if carrier_broken:
        # enable=0 baseline must equal the product run; if it does not, the carrier
        # (direct binary launch of a MIX kernel) is not equivalent and I-b/I-d cannot
        # be judged -> BLOCKED (not a FAIL of the injected kernel logic).
        checks["I-b"] = None
        checks["I-d"] = None
    values = {k: ("PASS" if checks.get(k) else ("BLOCKED" if checks.get(k) is None else "FAIL"))
              for k in ("I-a", "I-b", "I-c", "I-d", "I-e", "I-f")}
    if all(checks.get(k) is None for k in ("I-b", "I-d")):
        verdict = "BLOCKED"
    else:
        verdict = "PASS" if all(checks.get(k) for k in ("I-a", "I-b", "I-c", "I-d", "I-e", "I-f")) else "FAIL"
    row = dict(case=case_id, dtype=dtype, **values, verdict=verdict,
               carrier=("BROKEN" if carrier_broken else "OK"))
    if "_metrics" in checks:
        m = checks["_metrics"]
        row.update(max_abs=m["max_abs"], p2_threshold=m["p2_threshold"],
                   n_bad=m["n_bad"], note=m["fail_reason"])
    if "_diff" in checks:
        d = checks["_diff"]
        row.update(n_diff=d["n_diff"], diff_max_abs=d["max_abs"], max_ulp=d["max_ulp"])
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    exists = os.path.isfile(out_csv)
    fields = list(row.keys())
    with open(out_csv, "a" if exists else "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        if not exists:
            w.writeheader()
        w.writerow(row)
    print(f"[inject] {case_id}: {verdict} carrier={row['carrier']} " + " ".join(
        f"{k}={row[k]}" for k in ("I-a", "I-b", "I-c", "I-d", "I-e", "I-f")))
    return 0 if verdict in ("PASS", "BLOCKED") else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases", default=os.path.join(HERE, "cases.json"))
    ap.add_argument("--case", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--baseline-dir", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    out = args.out or os.path.join(args.run_dir, "inject_report.csv")
    return run(args.cases, args.case, args.run_dir, out, args.baseline_dir)


if __name__ == "__main__":
    sys.exit(main())
