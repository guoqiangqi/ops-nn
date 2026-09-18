#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""The reference half of the score, for all 500 rows, under three third-leg conventions.

WHY THIS NEEDS NO NPU OUTPUTS. Every gate in cross_check is a ratio whose numerator depends only on
(tested, golden) and whose denominator depends only on (third, golden):

    mare = safe_div(rel_npu.max(),  rel_party.max(),  small_value)
    mere = safe_div(rel_npu.mean(), rel_party.mean(), small_value)
    rmse = safe_div(rmse_npu,       rmse_party,       small_value)
    ErrorCount = err_target / err_third

and the `large` mask is `finite(g) & |g| >= small_value`, a property of the golden alone. Columns
b, c and d share ONE flat float64 golden, so `rel_npu_max` is identical across them and the
convention moves only the denominator. Measure the denominators here; combine them later with the
numerators from the full-table run. No npz crosses the network, and the several-GB transfer from a5
never happens.

(This does NOT extend to column a, whose golden is the promote map -- a different golden changes the
numerator too.)

What comes out, per row and per slot, for each of the three conventions:
    rel_party_max / rel_party_mean / rmse_party / err_third / n_large / n_small
plus small_value and K = I + H, so the conventions can be compared and the comparison read against K.

CPU for the golden, CUDA for the two GPU legs. `backend` records dispatch configuration.
ATen fallback on CUDA is accepted; it must not be mislabeled as measured cuDNN execution.
These finite-value diagnostics are not a replacement for the direct special-value scorer.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import legs_common as LC          # noqa: E402
import mem_gate as MG             # noqa: E402
import scorer_lift as SL          # noqa: E402

# (name, third-leg width, device). The golden is flat float64 on the CPU for all of them.
CONVENTIONS = (
    ("upstream_fp32_cuda", lambda dt: torch.float32, "cuda"),
    ("shipping_rowdtype_cuda", LC.width_party_a, "cuda"),
    ("ours_rowdtype_cpu", LC.width_party_a, "cpu"),
)


def denominators(third, golden, dtype_str):
    """The four denominators cross_check builds, per slot, from (third, golden) alone."""
    opts = SL.l2_options(dtype_str)
    sv, atol = opts["small_value"], opts["small_value_atol"]
    out = []
    for s, (b, g) in enumerate(zip(third, golden)):
        gv = SL.as_np(g, torch.float64).reshape(-1)
        bv = SL.as_np(b, torch.float64).reshape(-1)
        finite = np.isfinite(gv)
        large = finite & (np.abs(gv) >= sv)
        small = finite & (np.abs(gv) < sv)
        rec = {"slot": s, "n_large": int(large.sum()), "n_small": int(small.sum())}
        if large.any():
            den = np.abs(gv[large]) + 1e-7
            rel = np.abs(bv[large] - gv[large]) / den
            rel = rel[np.isfinite(rel)]
            rec["rel_party_max"] = float(rel.max()) if rel.size else None
            rec["rel_party_mean"] = float(rel.mean()) if rel.size else None
            d = bv[large] - gv[large]
            rec["rmse_party"] = float(np.sqrt(np.mean(d[np.isfinite(d)] ** 2))) if d.size else None
        else:
            rec["rel_party_max"] = rec["rel_party_mean"] = rec["rmse_party"] = None
        rec["err_third"] = int(np.count_nonzero(small & (np.abs(bv - gv) > atol)))
        out.append(rec)
    return out


def run_row(idx, row, fraction, lock, backward=False):
    rec = dict(LC.row_meta(idx, row))
    rec["backward"] = bool(backward)
    rec["K"] = (rec.get("I") or 0) + (rec.get("H") or 0)
    t0 = time.time()
    est = MG.peak_estimate(rec.get("T") or 0, rec.get("B") or 0, rec.get("I") or 0,
                           rec.get("H") or 0, rec.get("L") or 1, rec["dtype"])
    if backward:
        # Same conservative factor used by the archived backward floor scan:
        # forward saved tensors and 6+4L returned gradients coexist with the graph.
        est["forward_estimate_bytes"] = est["bytes"]
        est["backward_mem_factor"] = 6.0
        est["bytes"] = int(est["bytes"] * est["backward_mem_factor"])
    ok, avail, _ = MG.admit(est["bytes"], fraction)
    if not ok:
        rec.update(status="DEFERRED_MEMORY", mem_available=avail)
        return rec
    with MG.big_row_lock(est["bytes"], lock):
        case = LC.Case(idx, row)
        if not case.refs_affordable:
            rec.update(status="SKIPPED_TOO_BIG", secs=time.time() - t0)
            return rec
        ds = rec["dtype"]
        rec["small_value"] = SL.l2_options(ds)["small_value"]
        try:
            golden, _ = LC.run_leg(case, lambda _d: torch.float64, device="cpu", backward=backward)
        except RuntimeError as e:
            rec.update(status="GOLDEN_FAILURE", message=LC.first_line(e, 200))
            return rec
        cols = {}
        for name, width, device in CONVENTIONS:
            try:
                third, backend = LC.run_leg(case, width, device=device, backward=backward)
            except torch.cuda.OutOfMemoryError as e:
                cols[name] = {"status": "SKIPPED_OOM", "message": LC.first_line(e, 160)}
                torch.cuda.empty_cache()
                continue
            except RuntimeError as e:
                cols[name] = {"status": "SKIPPED_OOM" if "out of memory" in str(e).lower()
                              else "LEG_FAILURE", "message": LC.first_line(e, 160)}
                torch.cuda.empty_cache()
                continue
            cols[name] = {"status": "OK", "backend": backend,
                          "slots": denominators(third, golden, ds)}
            third = None
            if device == "cuda":
                torch.cuda.empty_cache()
        rec.update(status="OK", conventions=cols, secs=time.time() - t0)
        return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="forward.csv")
    ap.add_argument("--rows", default="0-499")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mem-fraction", type=float, default=MG.DEFAULT_FRACTION)
    ap.add_argument("--lock", default="/tmp/refside.lock")
    ap.add_argument("--backward", action="store_true")
    a = ap.parse_args()
    rows = LC.load_rows(a.csv)
    want = []
    for p in a.rows.split(","):
        want.extend(range(int(p.split("-")[0]), int(p.split("-")[1]) + 1) if "-" in p else [int(p)])
    done = {json.loads(l)["idx"] for l in open(a.out)} if os.path.exists(a.out) else set()
    with open(a.out, "a", encoding="utf-8") as f:
        for idx in want:
            if idx in done or idx >= len(rows):
                continue
            try:
                rec = run_row(idx, rows[idx], a.mem_fraction, a.lock, a.backward)
            except Exception as e:
                rec = {"idx": idx, "name": rows[idx]["testcase_name"],
                       "status": "ERROR", "message": LC.first_line(e, 300)}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            be = {k: (v.get("backend") or v.get("status"))
                  for k, v in (rec.get("conventions") or {}).items()}
            print(f"[{idx}] {rec['status']} K={rec.get('K')} {be}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
