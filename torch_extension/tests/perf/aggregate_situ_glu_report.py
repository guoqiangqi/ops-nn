#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从已采集的 profiler_trace 目录聚合 op_statistic.csv，生成完整性能报告。

用于首轮运行因偶发崩溃未写出报告时的恢复，也可在补跑个别用例后统一聚合。
"""

from __future__ import annotations

import argparse
import datetime
import os
import sys

import torch
import torch_npu

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from situ_glu_profiler_common import (  # noqa: E402
    PROFILER_SCHEDULE_ACTIVE,
    default_case_file,
    default_trace_root,
    group_results_by_dtype,
    load_cases,
    metric_divisor,
    newest_op_statistic_under,
    render_report_md,
    shape_dtype,
    sum_total_time_us,
)


def collect_case_metric(
    trace_root: str, direction: str, mode: str, case_idx: int, div: float
):
    case_dir = os.path.join(
        trace_root, "situ_glu_torch_npu", direction, mode, f"case_{case_idx:03d}"
    )
    if not os.path.isdir(case_dir):
        return None
    try:
        csv_path, _ = newest_op_statistic_under(case_dir)
    except FileNotFoundError:
        return None
    total_us = sum_total_time_us(csv_path)
    per_us = total_us / div
    return per_us


def main() -> None:
    parser = argparse.ArgumentParser(
        description="从已有 profiler_trace 聚合 situ_glu 性能报告"
    )
    parser.add_argument("--case-file", default=None)
    parser.add_argument("--trace-root", default=None)
    parser.add_argument("--report-md", default=None)
    parser.add_argument(
        "--divisor-mode",
        choices=("active_steps", "active_only"),
        default="active_steps",
    )
    args = parser.parse_args()

    case_file = args.case_file or default_case_file()
    trace_root = args.trace_root or default_trace_root()
    all_cases = load_cases(case_file)
    div = metric_divisor(PROFILER_SCHEDULE_ACTIVE, 1, args.divisor_mode)

    fwd_results = []
    bwd_results = []
    missing = []

    for idx, case in enumerate(all_cases):
        shape_s, dtype_s = shape_dtype(case)
        row = {"case_index": idx, "shape": shape_s, "dtype": dtype_s}
        ok = True
        for direction, bucket in (("forward", fwd_results), ("backward", bwd_results)):
            r = dict(row)
            r["direction"] = direction
            custom = collect_case_metric(trace_root, direction, "custom", idx, div)
            baseline = collect_case_metric(trace_root, direction, "baseline", idx, div)
            if custom is None or baseline is None:
                ok = False
                missing.append((idx, direction, custom is None, baseline is None))
                continue
            r["custom_per_step_us"] = custom
            r["baseline_per_step_us"] = baseline
            r["ratio"] = baseline / custom if custom > 0 else None
            bucket.append(r)
        _ = ok

    generated_at = datetime.datetime.now().isoformat(timespec="seconds")
    md_body = render_report_md(
        title="SituGlu torch_npu.profiler 性能对比",
        generated_at=generated_at,
        case_file=os.path.abspath(case_file),
        trace_root=os.path.abspath(os.path.join(trace_root, "situ_glu_torch_npu")),
        div=float(div),
        divisor_mode=args.divisor_mode,
        fwd_results=fwd_results,
        bwd_results=bwd_results,
    )
    md_path = args.report_md or os.path.join(
        _HERE, "situ_glu_torch_npu_profiler_report.md"
    )
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_body)

    print(f"[INFO] fwd cases={len(fwd_results)} bwd cases={len(bwd_results)}")
    if missing:
        print(f"[WARN] missing cases (idx,dir,custom,baseline): {missing}")
    print(f"[INFO] wrote {md_path}")


if __name__ == "__main__":
    main()
