#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Column D -- the shipping convention -- over the FORK's dump, scored directly.

Directly, not assembled. The assembly that produced `colD-full-new.json` is sound for the numbers
it was built from, but it rests on a mask identity that the tested leg takes part in: cross_check
cuts `large` and `small` out of `~special`, and `special` is non-finiteness in ANY of the three legs
(cross_check.py:63-66), while `refside.denominators` cuts its own `large` from the GOLDEN alone.
The two coincide only where the tested leg is everywhere finite -- and the tested leg is exactly
what changes when the dump changes. So wherever the npz could be moved, this scores the ordinary
way and lets the assembly be checked against it rather than trusted.

It could not be moved everywhere: a5's egress measured 0.55 MB/s, and idx 96..110 are 100-805 MB
each (9.96 of the dump's 10.2 GB). Those fifteen rows are assembled instead, by assemble_d_fork.py,
and labelled as such.

Both halves of the denominator are recorded too -- `judge_column`'s (which sees all three legs) and
`refside.denominators`' (which sees only golden and third) -- so "the stored denominator transfers
to another tested leg" stops being an argument and becomes a column.

The legs, the widths, the npz reader, the judge and the verdict shape are all the existing modules'.
This file chooses the column and the bookkeeping, nothing else.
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
sys.path.insert(0, os.path.dirname(HERE))              # xc-floor-backward, for refside

import legs_common as LC          # noqa: E402
import mem_gate as MG             # noqa: E402
import refside as RS              # noqa: E402  -- for `denominators`, not retyped
import score_two_legs as S2       # noqa: E402
import scorer_lift as SL          # noqa: E402

# The shipping convention: golden flat float64 on the CPU, third leg at the ROW'S OWN dtype on CUDA.
GOLDEN_WIDTH = lambda _d: torch.float64      # noqa: E731
THIRD_WIDTH = LC.width_party_a
THIRD_DEVICE = "cuda"


def nonfinite_counts(outs):
    """How much of the tested leg is NaN/Inf, per slot. Zero everywhere is the condition under
    which this row's numerators would also have been assemblable."""
    return [int(np.count_nonzero(~np.isfinite(SL.as_np(t, torch.float64)))) for t in outs]


def run_row(idx, row, npu_dir, manifest, fraction, lock, backward=False):
    rec = dict(LC.row_meta(idx, row))
    rec["backward"] = bool(backward)
    entry = manifest.get(idx, {})
    rec["npu_status"] = entry.get("status")
    path = os.path.join(npu_dir, f"idx{idx:04d}.npz")
    if entry.get("status") != "OK":
        rec.update(verdict_d=entry.get("status") or "MISSING", source="no_tested_leg")
        return rec
    if not os.path.exists(path):
        rec.update(verdict_d=None, source="npz_not_transferred")
        return rec

    t0 = time.time()
    est = MG.peak_estimate(rec.get("T") or 0, rec.get("B") or 0, rec.get("I") or 0,
                           rec.get("H") or 0, rec.get("L") or 1, rec["dtype"])
    if backward:
        est["forward_estimate_bytes"] = est["bytes"]
        est["backward_mem_factor"] = 6.0
        est["bytes"] = int(est["bytes"] * est["backward_mem_factor"])
    ok, avail, _ = MG.admit(est["bytes"], fraction)
    if not ok:
        rec.update(verdict_d="DEFERRED_MEMORY", mem_available=avail, source="direct")
        return rec

    with MG.big_row_lock(est["bytes"], lock):
        case = LC.Case(idx, row)
        ds = rec["dtype"]
        npu = S2.load_npu(path, rec.get("out_dtypes") or entry.get("out_dtypes"))
        rec["tested_nonfinite"] = nonfinite_counts(npu)

        gold, _ = LC.run_leg(case, GOLDEN_WIDTH, device="cpu", inference=S2.INFERENCE,
                             backward=backward)
        try:
            third, backend = LC.run_leg(case, THIRD_WIDTH, device=THIRD_DEVICE,
                                        inference=S2.INFERENCE, backward=backward)
        except Exception as e:
            rec.update(verdict_d="GOLDEN_FAILURE", message=LC.first_line(e, 400),
                       source="direct", secs=time.time() - t0)
            return rec
        rec["backend_d"] = backend

        judged = S2.judge_column(npu, gold, third, ds)
        rec["verdict_d"] = judged["verdict"]
        rec["failed_on_d"] = judged.get("failed_on")
        slots = judged.get("slots") or []
        mx = lambda k: max((s[k] for s in slots if s.get(k) is not None), default=None)  # noqa: E731
        rec["mare_d"], rec["mere_d"], rec["rmse_d"] = mx("mare"), mx("mere"), mx("rmse")
        rec["errcount_d"] = mx("small_ratio")
        rec["special_ok_all"] = all(s.get("special_ok") for s in slots) if slots else None
        rec["slots_d"] = [{k: s.get(k) for k in
                           ("slot", "name", "pass", "mare", "mere", "rmse", "small_ratio",
                            "special_ok", "failed_on", "rel_npu_max", "rel_party_max",
                            "mare_clamped", "n_small", "n_large", "n", "reason")}
                          for s in slots]
        # The same denominators refside stored, re-measured here against THIS row's third leg. The
        # function takes (third, golden) and no tested leg, so a difference from the stored file can
        # only be the leg or the box -- never the dump.
        rec["fresh_denominators"] = RS.denominators(third, gold, ds)
        rec["source"] = "direct"
        rec["secs"] = time.time() - t0
        return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.expanduser("~/xc-twolegs/forward.csv"))
    ap.add_argument("--npu-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", default="0-499")
    ap.add_argument("--mem-fraction", type=float, default=MG.DEFAULT_FRACTION)
    ap.add_argument("--lock", default="/tmp/score_d_fork.lock")
    ap.add_argument("--backward", action="store_true",
                    help="score a backward dump with lstm_train and the row-declared seed dtype")
    a = ap.parse_args()

    rows = LC.load_rows(a.csv)
    manifest = S2.read_manifest(a.manifest)
    manifest_directions = {bool(r.get("backward")) for r in manifest.values()
                           if "backward" in r}
    if manifest_directions and manifest_directions != {bool(a.backward)}:
        raise SystemExit(f"--backward={a.backward} but manifest rows say backward="
                         f"{sorted(manifest_directions)}")
    want = S2.parse_rows(a.rows, len(rows))
    done = {json.loads(l)["idx"] for l in open(a.out)} if os.path.exists(a.out) else set()

    with open(a.out, "a", encoding="utf-8") as fh:
        for idx in want:
            if idx in done:
                continue
            try:
                rec = run_row(idx, rows[idx], a.npu_dir, manifest, a.mem_fraction, a.lock,
                              a.backward)
            except Exception as e:
                rec = {"idx": idx, "name": rows[idx]["testcase_name"],
                       "verdict_d": "SCORER_ERROR", "message": LC.first_line(e, 400)}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
            print(f"  idx {idx:4d}  {str(rec.get('dtype')):9s} D={str(rec.get('verdict_d')):14s} "
                  f"mare={rec.get('mare_d')} failed_on={rec.get('failed_on_d')} "
                  f"backend={rec.get('backend_d')} ({rec.get('secs', 0) or 0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
