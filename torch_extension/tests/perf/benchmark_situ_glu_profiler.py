#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SituGlu 性能对比：自定义算子 (torch.ops.cann_ops_nn.situ_glu[_grad]) vs
同设备上小算子拼接标杆 (situ_glu_cpu / situ_glu_grad_cpu，NPU 张量)。

采集必须使用 torch_npu.profiler；warmup/active 固定为 5/5（技能 torch-ops-profiler）。
仅输出 Markdown 报告，不写 *_profiler_results.json。

用法:
  python benchmark_situ_glu_profiler.py                       # 正反向全量
  python benchmark_situ_glu_profiler.py --direction forward   # 仅正向
  python benchmark_situ_glu_profiler.py --direction backward  # 仅反向
  python benchmark_situ_glu_profiler.py --only-case 0         # 仅第 0 条用例
"""

from __future__ import annotations

import argparse
import datetime
import os
import sys

import torch
import torch_npu

# 确保能 import 本目录的公共模块
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from situ_glu_profiler_common import (  # noqa: E402
    PROFILER_SCHEDULE_ACTIVE,
    PROFILER_SCHEDULE_WARMUP,
    default_case_file,
    default_trace_root,
    load_cases,
    render_report_md,
    run_profiler_cases,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SituGlu：自定义算子 vs 小算子拼接标杆（torch_npu.profiler，warmup/active=5）"
    )
    parser.add_argument("--case-file", default=None, help="用例 JSONL（仅 .jsonl）")
    parser.add_argument(
        "--trace-root",
        default=None,
        help="tensorboard_trace_handler 根目录（默认: 本 perf/profiler_trace）",
    )
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--wait", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument(
        "--divisor-mode",
        choices=("active_steps", "active_only"),
        default="active_steps",
        help="sum(Total Time) 的除数：active_steps=active×repeat；active_only=仅 active",
    )
    parser.add_argument("--only-case", type=int, default=None)
    parser.add_argument(
        "--direction",
        choices=("forward", "backward", "both"),
        default="both",
        help="测试方向：forward=仅正向，backward=仅反向，both=正反向",
    )
    parser.add_argument("--report-md", default=None)
    args = parser.parse_args()

    if not torch.npu.is_available():
        print("ERROR: NPU 不可用", file=sys.stderr)
        sys.exit(2)

    case_file = args.case_file or default_case_file()
    if not os.path.isfile(case_file):
        print(f"ERROR: case file not found: {case_file}", file=sys.stderr)
        sys.exit(2)

    all_cases = load_cases(case_file)
    if not all_cases:
        print("ERROR: no cases loaded", file=sys.stderr)
        sys.exit(2)

    if args.only_case is not None:
        if args.only_case < 0 or args.only_case >= len(all_cases):
            print("ERROR: --only-case out of range", file=sys.stderr)
            sys.exit(2)
        idxs = [args.only_case]
    else:
        idxs = None

    trace_root = args.trace_root or default_trace_root()
    device = torch.device(args.device)
    div = (
        PROFILER_SCHEDULE_ACTIVE * args.repeat
        if args.divisor_mode == "active_steps"
        else PROFILER_SCHEDULE_ACTIVE
    )
    directions = ["forward", "backward"] if args.direction == "both" else [args.direction]
    print(f"[INFO] cases={len(idxs or all_cases)} case_file={case_file}")
    print(
        f"[INFO] schedule wait={args.wait} warmup={PROFILER_SCHEDULE_WARMUP} "
        f"active={PROFILER_SCHEDULE_ACTIVE} repeat={args.repeat} divisor_mode={args.divisor_mode} -> /{div}"
    )
    print(f"[INFO] directions={directions}")

    results = run_profiler_cases(
        all_cases=all_cases,
        case_indices=idxs,
        device=device,
        trace_root=trace_root,
        trace_subdir="situ_glu_torch_npu",
        directions=directions,
        modes=["custom", "baseline"],
        wait=args.wait,
        warmup=PROFILER_SCHEDULE_WARMUP,
        active=PROFILER_SCHEDULE_ACTIVE,
        repeat=args.repeat,
        divisor_mode=args.divisor_mode,
    )

    here = os.path.dirname(os.path.abspath(__file__))
    md_path = args.report_md or os.path.join(
        here, "situ_glu_torch_npu_profiler_report.md"
    )
    base_out = os.path.join(trace_root, "situ_glu_torch_npu")
    generated_at = datetime.datetime.now().isoformat(timespec="seconds")

    md_body = render_report_md(
        title="SituGlu torch_npu.profiler 性能对比",
        generated_at=generated_at,
        case_file=os.path.abspath(case_file),
        trace_root=os.path.abspath(base_out),
        div=float(div),
        divisor_mode=args.divisor_mode,
        fwd_results=results.get("forward", []),
        bwd_results=results.get("backward", []),
    )
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_body)

    print(f"[INFO] wrote {md_path}")


if __name__ == "__main__":
    main()
