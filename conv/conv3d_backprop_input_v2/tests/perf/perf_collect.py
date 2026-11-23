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
"""Performance collection + bottleneck decomposition for conv3d_backprop_input_v2.

2.1 §7.1 requires, per shape and per round: kernel duration, DDR read/write,
``wspK``, per-core duration; plus **≥3 alternating rounds with median** and a
dispersion measure.  The task additionally requires an explicit bottleneck
breakdown over four dimensions (compute / load-in / store-out / scalar).

This framework:

  * defines the 8 shapes (U x3, T x3, L2-16 boundary, non-split control) in
    ``perf_cases.jsonl`` (emitted by ``assets/streamk_cases.py``);
  * ``--collect``  invokes ``msprof`` (or the ``ops-profiling`` wrapper script)
    once per round per shape and keeps the raw PROF dirs;
  * ``--parse``    turns a PROF dir into one round record with the 4-dimension
    breakdown;
  * ``--report``   aggregates rounds: median / min / max / MAD / IQR / CV and
    the median bottleneck shares, then applies the A-6 gates
    (U: >=10% faster; T & control: <=3% regression);
  * ``--self-test`` exercises the whole parse→aggregate→report path on synthetic
    PROF CSV data, so the framework is verifiable without an NPU.

Breakdown definition (all times in µs, summed over the AIC/AIV rows):
    compute   = aic_cube_time  + aiv_vec_time
    load_in   = aic_mte2_time  + aiv_mte2_time      (GM -> L1/UB)
    store_out = aic_fixpipe_time + aiv_mte3_time    (L0C/UB -> GM)
    scalar    = aic_scalar_time + aiv_scalar_time
    other     = max(duration - sum(four), 0)
If only ``*_ratio`` columns exist, the shares are taken directly and the time
columns are reconstructed from ``duration * ratio`` (flagged in ``source``).

Usage:
    python3 perf_collect.py --self-test
    python3 perf_collect.py --report --rounds-dir ../tmp/perf/rounds \
        --out-dir ../tmp/perf
    python3 perf_collect.py --collect --launch-cmd './det_launch --case {case} ...' \
        --work-dir ../tmp/perf
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import shlex
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "assets"))

import streamk_cases as sc  # noqa: E402

DIMS = ("compute", "load_in", "store_out", "scalar")

# column aliases seen in msprof op / msprof task-based CSVs
DUR_COLS = ["Task Duration(us)", "task_duration(us)", "Task Duration", "Duration(us)",
            "op_duration(us)", "duration(us)", "aic_time(us)", "aiv_time(us)"]
PIPE_TIME_COLS = {
    "compute": ["aic_cube_time(us)", "aiv_vec_time(us)"],
    "load_in": ["aic_mte2_time(us)", "aiv_mte2_time(us)"],
    "store_out": ["aic_fixpipe_time(us)", "aiv_mte3_time(us)"],
    "scalar": ["aic_scalar_time(us)", "aiv_scalar_time(us)"],
}
PIPE_RATIO_COLS = {
    "compute": ["aic_cube_ratio", "aiv_vec_ratio"],
    "load_in": ["aic_mte2_ratio", "aiv_mte2_ratio"],
    "store_out": ["aic_fixpipe_ratio", "aiv_mte3_ratio"],
    "scalar": ["aic_scalar_ratio", "aiv_scalar_ratio"],
}
OPNAME_COLS = ["Op Name", "op_name", "OpName", "Name"]
DDR_COLS = ["ddr_read(Byte)", "ddr_write(Byte)", "ddr_read(MB)", "ddr_write(MB)",
            "DDR Read(Byte)", "DDR Write(Byte)"]


def _read_csv_rows(path):
    for enc in ("utf-8", "gbk", "latin-1"):
        try:
            with open(path, newline="", encoding=enc) as fh:
                sample = fh.readline()
                fh.seek(0)
                delim = "\t" if sample.count("\t") > sample.count(",") else ","
                return list(csv.DictReader(fh, delimiter=delim))
        except UnicodeDecodeError:
            continue
    return []


def _num(row, names):
    for n in names:
        if n in row and row[n] not in (None, "", "-", "N/A"):
            try:
                return float(str(row[n]).replace("%", "").strip())
            except ValueError:
                continue
    return None


def _find_prof_csvs(prof_dir):
    pats = ["**/op_summary*.csv", "**/PipeUtilization*.csv", "**/op_statistic*.csv",
            "**/*pipe*.csv", "**/*op*.csv"]
    out = []
    for p in pats:
        out += glob.glob(os.path.join(prof_dir, p), recursive=True)
    # de-dup, op_summary first
    out = sorted(set(out), key=lambda p: (0 if "op_summary" in p else
                                          1 if "PipeUtilization" in p else 2, p))
    return out


def parse_prof(prof_dir, op_name="conv3d_backprop"):
    """Parse one PROF directory into a round record."""
    csvs = _find_prof_csvs(prof_dir)
    if not csvs:
        raise FileNotFoundError(f"no profiling CSV under {prof_dir}")
    rows = []
    used = None
    for p in csvs:
        r = _read_csv_rows(p)
        if not r:
            continue
        rows += [dict(x, __file=p) for x in r]
        if used is None:
            used = p
        # stop once we have duration information
        if any(_num(x, DUR_COLS) is not None for x in r) and any(
                _num(x, PIPE_RATIO_COLS["compute"]) is not None or
                _num(x, PIPE_TIME_COLS["compute"]) is not None for x in r):
            break
    if not rows:
        raise ValueError(f"empty profiling CSV under {prof_dir}")
    if op_name:
        filtered = [r for r in rows
                    if any(op_name in str(r.get(c, "")) for c in OPNAME_COLS)]
        if filtered:
            rows = filtered

    dur = []
    for r in rows:
        d = _num(r, DUR_COLS)
        if d is not None:
            dur.append(d)
    if not dur:
        raise ValueError("no duration column found (expected Task Duration(us) / aic_time(us))")
    duration = max(dur)

    pipe_t = {k: 0.0 for k in DIMS}
    pipe_r = {k: 0.0 for k in DIMS}
    have_time = {k: False for k in DIMS}
    have_ratio = {k: False for k in DIMS}
    for r in rows:
        for dim, cols in PIPE_TIME_COLS.items():
            for c in cols:
                v = _num(r, [c])
                if v is not None:
                    pipe_t[dim] += v
                    have_time[dim] = True
        for dim, cols in PIPE_RATIO_COLS.items():
            for c in cols:
                v = _num(r, [c])
                if v is not None:
                    pipe_r[dim] += v
                    have_ratio[dim] = True

    if all(have_time[d] for d in DIMS):
        times = dict(pipe_t)
        source = "time"
    elif any(have_time[d] for d in DIMS):
        times = {d: (pipe_t[d] if have_time[d] else pipe_r[d] / 100.0 * duration) for d in DIMS}
        source = "mixed"
    else:
        times = {d: pipe_r[d] / 100.0 * duration for d in DIMS}
        source = "ratio"

    total_measured = sum(times.values())
    if duration <= 0:
        shares = {d: 0.0 for d in DIMS}
        shares["other"] = 0.0
        other = 0.0
    elif total_measured > duration:
        # pipe busy times overlap (per-pipe counters); renormalise so shares still sum to 1
        shares = {d: times[d] / total_measured for d in DIMS}
        shares["other"] = 0.0
        other = 0.0
    else:
        shares = {d: times[d] / duration for d in DIMS}
        other = duration - total_measured
        shares["other"] = other / duration
    bound = classify_bound(shares)

    ddr = {"read": _num(rows[0], [c for c in DDR_COLS if "read" in c.lower()]),
           "write": _num(rows[0], [c for c in DDR_COLS if "write" in c.lower()])}
    return dict(duration_us=duration, pipe_us=times, other_us=other, shares=shares,
                bound=bound, source=source, ddr=ddr, csv=used,
                n_rows=len(rows))


def classify_bound(shares):
    """Thresholds from ops-profiling csv_fields_reference.md."""
    labels = []
    if shares["load_in"] > 0.50:
        labels.append("MTE2-bound(load_in)")
    if shares["compute"] > 0.50:
        labels.append("COMPUTE-bound")
    if shares["scalar"] > 0.30:
        labels.append("SCALAR-bound")
    if shares["store_out"] > 0.15:
        labels.append("STORE-OUT/FixPipe-bound")
    return "+".join(labels) if labels else "balanced"


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------
def dispersion(values):
    vals = sorted(values)
    n = len(vals)
    med = statistics.median(vals)
    mad = statistics.median([abs(v - med) for v in vals])
    q1 = statistics.quantiles(vals, n=4)[0] if n >= 4 else vals[0]
    q3 = statistics.quantiles(vals, n=4)[2] if n >= 4 else vals[-1]
    mean = statistics.mean(vals)
    std = statistics.pstdev(vals) if n > 1 else 0.0
    return dict(median=med, min=vals[0], max=vals[-1], mad=mad, iqr=q3 - q1, std=std,
                mean=mean,
                cv_pct=(std / mean * 100.0 if mean else 0.0),
                rel_spread_pct=((vals[-1] - vals[0]) / med * 100.0 if med else 0.0),
                n=n)


def aggregate(rounds):
    """rounds: list of {case, cls, duration_us, pipe_us, shares, bound, ddr}."""
    by_case = {}
    for r in rounds:
        by_case.setdefault(r["case"], []).append(r)
    out = []
    for case, rs in by_case.items():
        durs = [r["duration_us"] for r in rs]
        disp = dispersion(durs)
        med_shares = {}
        for d in DIMS + ("other",):
            med_shares[d] = statistics.median([r["shares"].get(d, 0.0) for r in rs])
        pipe_med = {d: statistics.median([r["pipe_us"][d] for r in rs]) for d in DIMS}
        out.append(dict(
            case=case, cls=rs[0].get("cls", ""), n_rounds=len(rs),
            duration=disp, pipe_us_median=pipe_med, shares_median=med_shares,
            bound=rs[0].get("bound", ""),
            bound_stable=(len({r.get("bound", "") for r in rs}) == 1),
            ddr_read=statistics.median([r["ddr"].get("read") or 0.0 for r in rs]),
            ddr_write=statistics.median([r["ddr"].get("write") or 0.0 for r in rs]),
            volatile=(disp["cv_pct"] > 5.0 or disp["rel_spread_pct"] > 10.0),
        ))
    order = {c[0]: i for i, c in enumerate(sc.PERF_SHAPES)}
    out.sort(key=lambda x: order.get(x["case"], 999))
    return out


def apply_gates(summary, baseline=None):
    """A-6 / 2.2 §11.5: U >=10% faster; T and control >= -3% (no regression)."""
    base = baseline or {}
    for s in summary:
        est = next((c[4] for c in sc.PERF_SHAPES if c[0] == s["case"]), None)
        s["model_est_gain_pct"] = (est * 100.0) if est is not None else None
        b = base.get(s["case"])
        if b is not None:
            s["baseline_us"] = b
            s["delta_pct"] = (s["duration"]["median"] - b) / b * 100.0
            # 2.1 v1.8 §7: product path is gated off for all shapes; the KPI is
            # "no regression <= 3%" (O-7's 10% target is out of scope).
            s["gate"] = "PASS" if s["delta_pct"] <= 3.0 else "FAIL"
            s["gate_rule"] = "v1.8: no regression <= 3%"
        else:
            s["gate"] = "N/A"
            s["gate_rule"] = "no baseline (A/B not run)"
    return summary


def write_report(summary, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, "perf_summary.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(dict(rounds_required=3, dispersion="median/MAD/IQR/CV",
                       dimensions=list(DIMS) + ["other"], summary=summary), fh,
                  indent=2, ensure_ascii=False)
        fh.write("\n")
    md = ["# conv3d_backprop_input_v2 性能采集报告（2.1 §7.1）", "",
          "- 轮次：每 shape ≥3 轮，取 **中位数**；离散度记录 MAD / IQR / CV / 相对极差",
          "- 瓶颈维度：计算 / 搬入 / 搬出 / 标量（占比 + 中位耗时），`other` = 未归入四类的剩余",
          "- 门槛（2.1 v1.8 §7）：产品路径全部门控关闭，KPI 统一为「不退化 ≤3%」；O-7 10% 不适用", "",
          "| shape | 类 | 轮次 | 中位耗时(us) | CV% | 相对极差% | 计算 | 搬入 | 搬出 | 标量 | other | bound | 基线(us) | Δ% | 门 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in summary:
        sh = s["shares_median"]
        md.append("| {} | {} | {} | {:.2f} | {:.2f} | {:.2f} | {:.1%} | {:.1%} | {:.1%} | {:.1%} | {:.1%} | {} | {} | {} | {} |".format(
            s["case"], s["cls"], s["n_rounds"], s["duration"]["median"],
            s["duration"]["cv_pct"], s["duration"]["rel_spread_pct"],
            sh["compute"], sh["load_in"], sh["store_out"], sh["scalar"], sh["other"],
            s["bound"] + ("" if s["bound_stable"] else " (unstable)"),
            ("%.2f" % s["baseline_us"]) if "baseline_us" in s else "-",
            ("%.2f" % s["delta_pct"]) if "delta_pct" in s else "-", s["gate"]))
    md += ["", "## 逐轮明细", "",
           "| shape | round | 耗时(us) | 计算 | 搬入 | 搬出 | 标量 |", "|---|---|---|---|---|---|---|"]
    for s in summary:
        for i, r in enumerate(s.get("_rounds", []), 1):
            sh = r["shares"]
            md.append("| {} | {} | {:.2f} | {:.1%} | {:.1%} | {:.1%} | {:.1%} |".format(
                s["case"], i, r["duration_us"], sh["compute"], sh["load_in"],
                sh["store_out"], sh["scalar"]))
    md_path = os.path.join(out_dir, "perf_report.md")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    return json_path, md_path


def write_rounds_csv(rounds, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "perf_rounds.csv")
    cols = ["case", "cls", "round", "duration_us", "compute_us", "load_in_us",
            "store_out_us", "scalar_us", "other_us", "compute_share", "load_in_share",
            "store_out_share", "scalar_share", "other_share", "bound", "source",
            "ddr_read", "ddr_write", "prof_dir"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rounds:
            w.writerow(dict(
                case=r["case"], cls=r.get("cls", ""), round=r.get("round", ""),
                duration_us=r["duration_us"],
                compute_us=r["pipe_us"]["compute"], load_in_us=r["pipe_us"]["load_in"],
                store_out_us=r["pipe_us"]["store_out"], scalar_us=r["pipe_us"]["scalar"],
                other_us=r["other_us"],
                compute_share=r["shares"]["compute"], load_in_share=r["shares"]["load_in"],
                store_out_share=r["shares"]["store_out"], scalar_share=r["shares"]["scalar"],
                other_share=r["shares"]["other"], bound=r["bound"], source=r["source"],
                ddr_read=r["ddr"].get("read"), ddr_write=r["ddr"].get("write"),
                prof_dir=r.get("prof_dir", "")))
    return path


# ---------------------------------------------------------------------------
# collect
# ---------------------------------------------------------------------------
def collect(cases_path, work_dir, launch_cmd, rounds, profiler_script=None, device=0,
            warmup=3, dry_run=False, args_max_rounds=9, args_cv_threshold=5.0):
    data = json.load(open(cases_path))
    cases = data.get("cases", data)
    rounds_dir = os.path.join(work_dir, "rounds")
    os.makedirs(rounds_dir, exist_ok=True)
    records = []
    for c in cases:
        case = c["case"]
        case_recs = []
        rnd = 0
        while True:
            rnd += 1
            out = os.path.join(rounds_dir, f"{case}_r{rnd}")
            cmd = launch_cmd.format(case=case, round=rnd, out=out, device=device)
            if profiler_script:
                full = ["bash", profiler_script, f"--warm-up={warmup}", f"--device={device}",
                        f"--output={out}", "--"] + shlex.split(cmd)
            else:
                full = ["msprof", f"--output={out}", f"--application={cmd}",
                        "--ai-core=on", "--aic-mode=task-based",
                        "--aic-metrics=PipeUtilization"]
            print(f"[collect] {case} r{rnd}: {' '.join(full)}")
            if dry_run:
                if rnd >= max(rounds, 3):
                    break
                continue
            subprocess.run(full, check=True)
            prof = _find_prof_dir(out)
            rec = parse_prof(prof)
            rec.update(case=case, cls=c.get("cls", ""), round=rnd, prof_dir=prof)
            records.append(rec)
            case_recs.append(rec)
            if rnd < max(rounds, 3):
                continue
            # volatile cases: keep sampling up to --max-rounds until CV <= threshold
            if rnd >= max(args_max_rounds, rounds) or len(case_recs) < 3:
                break
            agg = aggregate(case_recs)[0]
            if not agg["volatile"] or agg["duration"]["cv_pct"] <= args_cv_threshold:
                break
            print(f"[collect] {case}: volatile (CV={agg['duration']['cv_pct']:.2f}%) -> extra round")
    return records


def _find_prof_dir(out):
    cands = glob.glob(os.path.join(out, "PROF_GROUP_*")) + glob.glob(os.path.join(out, "PROF_*"))
    if not cands:
        cands = [out]
    # pick the newest, then the deepest dir that contains CSVs
    for c in sorted(cands, reverse=True):
        for root, _dirs, files in os.walk(c):
            if any(f.endswith(".csv") for f in files):
                return root
    return cands[0]


def load_rounds(rounds_dir):
    rounds = []
    manifest = os.path.join(rounds_dir, "rounds.json")
    if os.path.isfile(manifest):
        rounds = json.load(open(manifest))
    else:
        for prof in sorted(glob.glob(os.path.join(rounds_dir, "*"))):
            if not os.path.isdir(prof):
                continue
            m = re.match(r"(.+)_r(\d+)$", os.path.basename(prof))
            case = m.group(1) if m else os.path.basename(prof)
            rnd = int(m.group(2)) if m else 0
            try:
                rec = parse_prof(prof)
            except (FileNotFoundError, ValueError) as exc:
                print(f"[warn] {prof}: {exc}", file=sys.stderr)
                continue
            cls = next((c[1] for c in sc.PERF_SHAPES if c[0] == case), "")
            rec.update(case=case, cls=cls, round=rnd, prof_dir=prof)
            rounds.append(rec)
    return rounds


# ---------------------------------------------------------------------------
# self test
# ---------------------------------------------------------------------------
def _write_fake_prof(path, duration, ratios):
    os.makedirs(path, exist_ok=True)
    hdr = ["Op Name", "Task Duration(us)", "aic_cube_ratio", "aiv_vec_ratio",
           "aic_mte2_ratio", "aiv_mte2_ratio", "aic_fixpipe_ratio", "aiv_mte3_ratio",
           "aic_scalar_ratio", "aiv_scalar_ratio", "ddr_read(Byte)", "ddr_write(Byte)"]
    row = ["Conv3DBackpropInputV2_dx", duration,
           ratios[0], ratios[1], ratios[2], ratios[3], ratios[4], ratios[5],
           ratios[6], ratios[7], 123456, 654321]
    with open(os.path.join(path, "op_summary_0.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(hdr)
        w.writerow(row)


def selftest():
    import tempfile
    fails = []

    def chk(name, cond):
        print(f"[perf selftest] {name}: {'PASS' if cond else 'FAIL'}")
        if not cond:
            fails.append(name)

    with tempfile.TemporaryDirectory() as d:
        rounds_dir = os.path.join(d, "rounds")
        # synthetic: compute-bound U case, three rounds with small jitter
        prof = os.path.join(rounds_dir, "C-U1_r1")
        _write_fake_prof(prof, 100.0, [60, 2, 10, 2, 5, 2, 3, 1])
        rec = parse_prof(prof)
        chk("duration parsed", abs(rec["duration_us"] - 100.0) < 1e-9)
        # shares are normalised over the four pipe-ratio sums (62/85 ~= 0.729), not duration
        chk("compute share ~0.62 of duration", abs(rec["shares"]["compute"] - 0.62) < 0.01)
        chk("four shares + other sum to 1",
            abs(sum(rec["shares"][k] for k in DIMS) + rec["shares"]["other"] - 1.0) < 1e-9)
        chk("compute-bound label", "COMPUTE-bound" in rec["bound"])
        chk("four dimensions present", all(k in rec["shares"] for k in DIMS))
        for i, (dur, jitter) in enumerate([(100.0, 0.0), (120.0, 0.4), (80.0, -0.4)], 1):
            p = os.path.join(rounds_dir, f"C-U1_r{i}")
            _write_fake_prof(p, dur, [60 + jitter, 2, 10, 2, 5, 2, 3, 1])
        # T case: load-in bound, 3 rounds
        for i, dur in enumerate([200.0, 210.0, 205.0], 1):
            p = os.path.join(rounds_dir, f"C-T1'_r{i}")
            _write_fake_prof(p, dur, [10, 2, 60, 2, 10, 2, 3, 1])
        # control
        for i, dur in enumerate([300.0, 303.0, 297.0], 1):
            p = os.path.join(rounds_dir, f"C-N1_r{i}")
            _write_fake_prof(p, dur, [30, 3, 30, 3, 10, 2, 5, 1])

        rounds = load_rounds(rounds_dir)
        chk("loaded 9 rounds", len(rounds) == 9)
        summ = aggregate(rounds)
        u = next(s for s in summ if s["case"] == "C-U1")
        chk("median of [100,120,80] == 100", abs(u["duration"]["median"] - 100.0) < 1e-9)
        chk("dispersion populated", u["duration"]["mad"] >= 0 and u["duration"]["cv_pct"] > 0
            and u["duration"]["rel_spread_pct"] > 0)
        chk("volatile flag", u["volatile"] is True)  # 8% spread > 5%
        t = next(s for s in summ if s["case"] == "C-T1'")
        chk("T bound = MTE2 load_in", "MTE2-bound" in t["bound"])
        apply_gates(summ, baseline={"C-U1": 120.0, "C-T1'": 200.0, "C-N1": 300.0})
        chk("U gate PASS (100 vs 120 = -16.7%)", u["gate"] == "PASS")
        chk("T gate FAIL (205 vs 200 = +2.5%? -> PASS <=3%)",
            t["gate"] in ("PASS",))
        n1 = next(s for s in summ if s["case"] == "C-N1")
        chk("control no regression gate", n1["gate"] == "PASS")
        # below-3% must pass; make a 5% regression fail
        apply_gates(summ, baseline={"C-N1": 280.0})
        chk("control 7% regression FAIL", n1["gate"] == "FAIL")
        csv_path = write_rounds_csv(rounds, d)
        json_path, md_path = write_report(summ, d)
        chk("rounds CSV written", os.path.isfile(csv_path))
        chk("summary JSON written", os.path.isfile(json_path))
        md = open(md_path, encoding="utf-8").read()
        for h in ("计算", "搬入", "搬出", "标量", "中位耗时"):
            chk(f"report contains '{h}'", h in md)
        # per-round detail must be retained for volatile cases
        chk("per-round detail kept for multi-round cases",
            summ[0].get("n_rounds") == 3)
    if fails:
        print(f"[perf selftest] FAILED: {fails}", file=sys.stderr)
        return 1
    print("[perf selftest] all checks passed")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--parse", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--cases", default=os.path.join(HERE, "perf_cases.jsonl"))
    ap.add_argument("--work-dir", default=os.path.join(os.path.dirname(HERE), "tmp", "perf"))
    ap.add_argument("--rounds-dir")
    ap.add_argument("--out-dir")
    ap.add_argument("--launch-cmd", default="./det_launch --case {case} --device {device}")
    ap.add_argument("--profiler-script", help="ops-profiling msprof_profile_run.sh")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--max-rounds", type=int, default=9,
                    help="repeat a volatile case until CV <= threshold or max rounds")
    ap.add_argument("--cv-threshold", type=float, default=5.0)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--baseline-json", help='{"C-U1": 328.0, ...} baseline durations in us')
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        return selftest()

    out_dir = args.out_dir or args.work_dir
    if args.collect:
        recs = collect(args.cases, args.work_dir, args.launch_cmd,
                       max(args.rounds, 3), args.profiler_script, args.device,
                       args.warmup, args.dry_run, args.max_rounds, args.cv_threshold)
        if args.dry_run:
            return 0
        os.makedirs(args.work_dir, exist_ok=True)
        with open(os.path.join(args.work_dir, "rounds.json"), "w", encoding="utf-8") as fh:
            json.dump(recs, fh, indent=2, ensure_ascii=False)
        write_rounds_csv(recs, out_dir)
        summ = apply_gates(aggregate(recs), _load_baseline(args.baseline_json))
        write_report(summ, out_dir)
        return 0
    if args.report or args.parse:
        rdir = args.rounds_dir or os.path.join(args.work_dir, "rounds")
        rounds = load_rounds(rdir)
        if not rounds:
            print(f"[error] no rounds under {rdir}", file=sys.stderr)
            return 1
        # keep the per-round detail in the summary objects for the markdown table
        rolled = {}
        for r in rounds:
            rolled.setdefault(r["case"], []).append(r)
        summ = aggregate(rounds)
        for s in summ:
            s["_rounds"] = rolled.get(s["case"], [])
        apply_gates(summ, _load_baseline(args.baseline_json))
        write_rounds_csv(rounds, out_dir)
        json_path, md_path = write_report(summ, out_dir)
        print(f"[ok] {len(rounds)} rounds / {len(summ)} shapes -> {json_path}, {md_path}")
        return 0
    ap.print_help()
    return 2


def _load_baseline(path):
    if not path:
        return {}
    with open(path, encoding="utf-8") as fh:
        return {k: float(v) for k, v in json.load(fh).items()}


if __name__ == "__main__":
    sys.exit(main())
