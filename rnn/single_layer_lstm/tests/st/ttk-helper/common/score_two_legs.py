#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Score ONE set of NPU outputs TWICE, against two different third-party legs.

    golden    CPU,  every input promoted one notch by DTYPE_PROMOTE_MAP   (shared by both columns)
    party A   CPU,  every input at its own declared dtype                 (ours, so far)
    party B   CUDA, every input at float32                                (upstream's, and spec's)

`mare` is a RATIO -- our error over the third party's error -- so a score is a statement about two
implementations, not one. Upstream and we have been dividing by different denominators, which is
why our 46/50 and their 49/50 are not comparable numbers. This program removes every variable
except the denominator: same case table, same seeds, same snapped inputs, same NPU outputs read off
disk, same golden, same judge. Whatever separates column A from column B on a row is the choice of
third-party leg and nothing else.

WHAT IS NOT RE-IMPLEMENTED HERE, AND WHY THAT IS THE POINT
  * the inputs come from `legs_common` (a5 and gpu-20101 hash 500/500 input sets bit-identical);
  * the legs are `legs_common.run_leg`, which is a5's `run_cpu_leg` generalised over device;
  * the judge is `scorer_lift`, which is a5's `score_slot` / `l2_options` cut out of worker_l2.py by
    line number and checked by `verify_lift.py`.
This file is the harness around those three and holds no numerics of its own. The single piece of
control flow it does own is the post-leg half of `worker_l2.judge` -- arity, shapes, per-slot loop,
verdict -- which had to be re-expressed because it now runs twice over two different third legs
(`judge_column`, which cites its source lines).

ACCEPTANCE. Column A must reproduce the published run over the first 50 rows: 46 PASS, FAIL on
exactly {4, 23, 38}, REJECT on exactly {32}. `--accept res-final.jsonl` checks that row by row and
exits non-zero on any disagreement. Column B means nothing until column A passes that check, because
until then the two columns differ by an unknown reconstruction as well as by the leg.

TF32 IS READ, NEVER WRITTEN. Leg B is defined as torch's own behaviour on CUDA at float32, which is
what upstream measured, so this program records `backend_flags()` into the sidecar and touches no
knob. Note for whoever reads that sidecar: on this box `matmul.allow_tf32` is True, and that is NOT
torch's default -- the NGC image exports TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1. It bites only if leg B
falls back off cuDNN, which is why `backend` travels per leg in every record.

    python3 score_two_legs.py --rows 0-49 --npu-dir npu --out twolegs.jsonl
    python3 score_two_legs.py --rows 0-7 --synthetic --out dry.jsonl    # no NPU needed
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import legs_common as LC          # noqa: E402
import scorer_lift as SL          # noqa: E402

# The published run was launched as `worker_l2.py <csv> <out> 0 0 0 0 ""` (census/run_one_per_row.sh
# :24-26), i.e. argv[4] backward = "0" and argv[5] inference = "0". Both legs here must be dispatched
# the same way or the harness, not the leg, is what column A would be measuring.
BACKWARD = False
INFERENCE = False

COLUMNS = (("party_a", LC.width_party_a, "cpu"),
           ("party_b", LC.width_party_b, "cuda"))


# --------------------------------------------------------------------------------------------
# The NPU leg, read off disk instead of run.
# --------------------------------------------------------------------------------------------
# Accepted array names inside idx####.npz, most specific first. The producer on a5 picks one; this
# list exists so that a disagreement about naming is not a re-run of a shared NPU card.
_NPZ_KEYSETS = (("y", "h_n", "c_n"), ("out0", "out1", "out2"), ("arr_0", "arr_1", "arr_2"))


def load_npu(path, out_dtypes=None):
    """The tested leg's outputs, in slot order.

    `out_dtypes` is the manifest's record of what the operator actually returned. The npz may store
    float32 regardless (every fp16/bf16 value is exactly representable in float32, so the round trip
    is lossless), but `score_slot` reports the tested leg's width in `leg_dtypes`, and a record that
    says float32 where the card produced float16 is a record that cannot be lined up against the
    published one. So the declared width is restored here rather than left as it was stored.
    """
    with np.load(path) as z:
        keys = list(z.keys())
        for names in _NPZ_KEYSETS:
            if all(k in keys for k in names[:len(keys)]) and len(keys) <= len(names):
                order = [k for k in names if k in keys]
                break
        else:
            # Unknown scheme: fall back to file order, which numpy preserves for savez.
            order = keys
        outs = [torch.from_numpy(np.asarray(z[k])) for k in order]
    if out_dtypes:
        if len(out_dtypes) != len(outs):
            raise RuntimeError(f"{os.path.basename(path)} holds {len(outs)} arrays but the manifest "
                               f"declares {len(out_dtypes)} output dtypes")
        outs = [t.to(LC.TORCH_DTYPE[d]) for t, d in zip(outs, out_dtypes)]
    return outs


def read_manifest(path):
    """idx -> the producer's record for that row. One JSON object per line."""
    man = {}
    if not path or not os.path.exists(path):
        return man
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        man[int(rec["idx"])] = rec        # last writer wins, so a re-run row supersedes
    return man


# --------------------------------------------------------------------------------------------
# The post-leg half of worker_l2.judge (worker_l2.py:374-389), per column.
# --------------------------------------------------------------------------------------------
def judge_column(npu_out, gold, third, dtype_str):
    """Arity, shapes, per-slot scores and the verdict for ONE third-party leg.

    Mirrors worker_l2.judge:374-389 exactly, including the order of the two structural checks and
    the `all(s["pass"])` / sorted-set-of-failed_on shape of the verdict. It is a function rather
    than inline code because the two columns share a golden and a tested leg but not a third leg,
    so this runs twice over the same `npu_out` and `gold`.
    """
    if not (len(gold) == len(third) == len(npu_out)):
        return {"verdict": "ARITY_MISMATCH",
                "arity": [len(npu_out), len(gold), len(third)]}
    for i, (t, g, b) in enumerate(zip(npu_out, gold, third)):
        if not (tuple(t.shape) == tuple(g.shape) == tuple(b.shape)):
            return {"verdict": "SHAPE_MISMATCH",
                    "shape_detail": [i, list(t.shape), list(g.shape), list(b.shape)]}

    slots = [SL.score_slot(t, g, b, i, dtype_str)
             for i, (t, g, b) in enumerate(zip(npu_out, gold, third))]
    return {"verdict": "PASS" if all(s["pass"] for s in slots) else "FAIL",
            "failed_on": sorted({s["failed_on"] for s in slots if s["failed_on"]}) or None,
            "slots": slots}


def run_column_leg(case, width, device):
    """One third-party leg, with the two failures that are about the box rather than the row
    turned into a labelled column instead of a dead run.

    A leg that raises is `GOLDEN_FAILURE`, which is what cross_check calls a missing third leg
    (cross_check.py:41-52, cited at worker_l2.py:358-359) -- said out loud rather than silently
    degraded to a two-legged number. An allocator failure is `SKIPPED_OOM` instead, because it is a
    statement about this GPU's 40 GB and not about the operator; keeping the two apart is what stops
    a memory limit from being read later as an accuracy result.
    """
    t0 = time.time()
    try:
        outs, backend = LC.run_leg(case, width, device=device, inference=INFERENCE)
        return {"backend": backend, "secs": time.time() - t0}, outs
    except (torch.cuda.OutOfMemoryError, MemoryError) as e:
        return {"verdict": "SKIPPED_OOM", "message": LC.first_line(e, 300),
                "secs": time.time() - t0}, None
    except RuntimeError as e:
        # run_leg's own retry arm has already fired and re-raised both refusals, so by here the
        # message carries them; an allocator failure can reach us wearing a RuntimeError too.
        verdict = "SKIPPED_OOM" if "out of memory" in str(e).lower() else "GOLDEN_FAILURE"
        return {"verdict": verdict, "message": LC.first_line(e, 300),
                "secs": time.time() - t0}, None


# --------------------------------------------------------------------------------------------
# One row.
# --------------------------------------------------------------------------------------------
def score_row(idx, row, npu_dir, manifest, synthetic):
    rec = dict(LC.row_meta(idx, row))
    rec.update(level=SL.LEVEL, standard="cross_check")

    case = LC.Case(idx, row)
    rec["golden_planned"] = case.refs_affordable
    rec["ref_cost"] = case.ref_cost
    rec["leg_widths"] = LC.leg_widths_record(case)
    dtype_str = rec["dtype"]

    def finish(verdict, extra=None):
        """Both columns share a fate -- no NPU outputs, no golden, row too big.

        `extra` is merged rather than splatted as keywords: the callers hand in a leg's own record,
        which already carries a "verdict", and `finish(v, **leg)` is a TypeError the moment that
        path is taken. It is taken only when a leg fails, i.e. exactly when the run can least afford
        to relabel the failure as SCORER_ERROR.
        """
        rec.setdefault("npu_status", verdict)
        for k, v in (extra or {}).items():
            if k != "verdict":      # finish owns the row's verdict; a leg's own would shadow it
                rec[k] = v
        rec["legs"] = {name: {"verdict": verdict} for name, _w, _d in COLUMNS}
        for name, _w, _d in COLUMNS:
            rec[f"verdict_{name[-1]}"] = verdict
            rec[f"failed_on_{name[-1]}"] = None
        return rec

    # ---- the tested leg -------------------------------------------------------------------
    man = manifest.get(idx, {})
    if synthetic:
        rec["npu_status"] = "SYNTHETIC"
    else:
        status = man.get("status", "MISSING")
        rec["npu_status"] = status
        rec["npu_message"] = man.get("message")
        if status != "OK":
            # worker_l2.main:436 -- a row whose tested leg did not answer carries its status as its
            # verdict, in both columns.
            return finish(status)

    # worker_l2.judge:341-343. Reached only when the float64 inputs do not fit in host RAM.
    if not case.refs_affordable:
        return finish("SKIPPED_TOO_BIG")

    # ---- the golden, shared by both columns -----------------------------------------------
    t0 = time.time()
    try:
        gold, gold_backend = LC.run_leg(case, LC.width_golden, device="cpu", inference=INFERENCE)
    except RuntimeError as e:
        return finish("GOLDEN_REJECT", {"golden_message": LC.first_line(e, 300)})
    rec["golden"] = {"backend": gold_backend, "secs": time.time() - t0,
                     "width": rec["leg_widths"]["golden"]}

    # ---- the two third-party legs ----------------------------------------------------------
    legs, outs = {}, {}
    for name, width, device in COLUMNS:
        legs[name], outs[name] = run_column_leg(case, width, device)

    # Synthetic mode stands leg A in for the card: tested == third on column A, so that column's
    # mare must come back 1.0 elementwise. It is a dry run for the plumbing, and any other value
    # means the harness is not feeding the judge what it thinks it is.
    if synthetic:
        if outs["party_a"] is None:
            return finish("SYNTHETIC_LEG_FAILED", legs["party_a"])
        npu_out = [t.clone() for t in outs["party_a"]]
        rec["out_dtypes"] = [str(t.dtype).replace("torch.", "") for t in npu_out]
    else:
        npz = os.path.join(npu_dir, f"idx{idx:04d}.npz")
        if not os.path.exists(npz):
            return finish("NPZ_MISSING", {"npu_message": f"no {npz}"})
        try:
            npu_out = load_npu(npz, man.get("out_dtypes"))
        except Exception as e:
            return finish("NPZ_ERROR", {"npu_message": LC.first_line(e, 300)})
        rec["out_dtypes"] = [str(t.dtype).replace("torch.", "") for t in npu_out]
    rec["out_shapes"] = [list(t.shape) for t in npu_out]

    for name, _w, _d in COLUMNS:
        leg = legs[name]
        if outs[name] is not None:
            leg.update(judge_column(npu_out, gold, outs[name], dtype_str))
        rec[f"verdict_{name[-1]}"] = leg["verdict"]
        rec[f"failed_on_{name[-1]}"] = leg.get("failed_on")
    rec["legs"] = legs

    for name in list(outs):
        outs[name] = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rec


# --------------------------------------------------------------------------------------------
def parse_rows(spec, n):
    """"0-49", "3", "0-9,32" -> a sorted list of row indices."""
    out = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.update(range(int(lo), int(hi) + 1))
        else:
            out.add(int(part))
    return sorted(i for i in out if 0 <= i < n)


def check_synthetic(recs):
    """The dry run's own invariant: with leg A standing in for the card, column A compares a leg
    against ITSELF, so every slot must report rel_npu_max == rel_party_max exactly.

    This is checked instead of `mare == 1.0` because mare is not 1.0 on an accurate row and that is
    correct: once rel_party_max drops below the dtype's `small_value`, safe_div divides by the floor
    rather than by the party's error (score_slot's own note, worker_l2.py:302-305), and the ratio
    becomes rel_npu_max / small_value -- which is below 1 precisely when we are doing well. Observed
    at idx 0: mare 0.0378, mare_clamped True, and the two rel_*_max identical to the last digit.
    The identity below holds whether or not the clamp fires, so it is the stronger statement.
    """
    bad, checked = [], 0
    for rec in recs:
        for s in (rec.get("legs", {}).get("party_a", {}) or {}).get("slots", []):
            checked += 1
            t, b = s["rel_npu_max"], s["rel_party_max"]
            if t != b:
                bad.append((rec["idx"], s["name"], t, b))
    print(f"\nself-check: column A tested-vs-third identity over {checked} slots")
    for idx, slot, t, b in bad[:20]:
        print(f"  idx {idx:4d} {slot:4s}  rel_npu_max {t!r} != rel_party_max {b!r}")
    print("  IDENTICAL" if not bad else f"  {len(bad)} SLOTS DIFFER")
    return not bad


def check_acceptance(path, recs):
    """Column A against the published verdicts, row by row.

    The published record's `verdict` is the two-legged run's single verdict, and its third leg IS
    leg A, so the two are directly comparable. A row that disagrees is reported with both verdicts;
    a row missing from either side is reported too, because a silently smaller intersection is the
    easiest way for this check to pass without meaning anything.
    """
    pub = {}
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            r = json.loads(line)
            pub[int(r["idx"])] = r.get("verdict")

    bad, checked = [], 0
    for rec in recs:
        idx = rec["idx"]
        if idx not in pub:
            bad.append((idx, "<absent from published>", rec["verdict_a"]))
            continue
        checked += 1
        if pub[idx] != rec["verdict_a"]:
            bad.append((idx, pub[idx], rec["verdict_a"]))

    print(f"\nacceptance: column A vs {os.path.basename(path)} over {checked} rows")
    for idx, want, got in bad:
        print(f"  idx {idx:4d}  published {want}  column A {got}")
    print("  MATCH" if not bad else f"  {len(bad)} DISAGREEMENTS")
    return not bad


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--csv", default=os.path.join(here, "forward.csv"))
    ap.add_argument("--npu-dir", default=os.path.join(here, "npu"))
    ap.add_argument("--manifest", default="")
    ap.add_argument("--out", default=os.path.join(here, "twolegs.jsonl"))
    ap.add_argument("--rows", default="0-49")
    ap.add_argument("--synthetic", action="store_true",
                    help="stand leg A in for the card; column A's mare must come back 1.0")
    ap.add_argument("--accept", default="",
                    help="res-final.jsonl to check column A against")
    args = ap.parse_args()

    manifest_path = args.manifest or os.path.join(args.npu_dir, "manifest.jsonl")
    rows = LC.load_rows(args.csv)
    idxs = parse_rows(args.rows, len(rows))
    manifest = read_manifest(manifest_path)

    meta = {"csv": os.path.abspath(args.csv), "rows_in_csv": len(rows), "scored": idxs,
            "synthetic": args.synthetic, "backward": BACKWARD, "inference": INFERENCE,
            "manifest": manifest_path, "manifest_rows": len(manifest),
            "npu_dir": os.path.abspath(args.npu_dir),
            "promote_map": LC.assert_promote_map(),
            "vf_dispatch": LC.assert_vf_dispatch(),
            "backend_flags": LC.backend_flags(),
            "tf32_env": {k: v for k, v in os.environ.items()
                         if "TF32" in k.upper() or "ALLOW_TF32" in k.upper()},
            "worker_l2_md5": "89a202d7051e1bc332d1ae7a986d1561"}
    side = os.path.splitext(args.out)[0] + ".meta.json"
    json.dump(meta, open(side, "w", encoding="utf-8"), indent=2, sort_keys=True)
    print(json.dumps(meta["backend_flags"], sort_keys=True))
    print(f"tf32 env: {meta['tf32_env']}   (read, not set)")
    print(f"{len(idxs)} rows -> {args.out}   (meta -> {side})\n")

    recs = []
    with open(args.out, "w", encoding="utf-8") as fh:
        for idx in idxs:
            t0 = time.time()
            try:
                rec = score_row(idx, rows[idx], args.npu_dir, manifest, args.synthetic)
            except Exception as e:
                rec = {"idx": idx, "name": rows[idx]["testcase_name"],
                       "verdict_a": "SCORER_ERROR", "verdict_b": "SCORER_ERROR",
                       "scorer_message": LC.first_line(e, 300)}
            rec["secs"] = time.time() - t0
            recs.append(rec)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            mare = ""
            sl = (rec.get("legs", {}).get("party_a", {}) or {}).get("slots")
            if sl:
                mare = "  mareA=%s" % ",".join(
                    "-" if s["mare"] is None else f"{s['mare']:.4g}" for s in sl)
            print(f"  idx {idx:4d}  {rec.get('dtype', '?'):9s} "
                  f"A={rec['verdict_a']:<16s} B={rec['verdict_b']:<16s}"
                  f"{mare}  ({rec['secs']:.1f}s)")

    n_a = sum(1 for r in recs if r["verdict_a"] == "PASS")
    n_b = sum(1 for r in recs if r["verdict_b"] == "PASS")
    print(f"\ncolumn A: {n_a}/{len(recs)} PASS      column B: {n_b}/{len(recs)} PASS")
    for label in ("a", "b"):
        off = [(r["idx"], r[f"verdict_{label}"]) for r in recs if r[f"verdict_{label}"] != "PASS"]
        print(f"  column {label.upper()} non-PASS: {off}")

    ok = True
    if args.synthetic:
        ok = check_synthetic(recs) and ok
    if args.accept:
        ok = check_acceptance(args.accept, recs) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
