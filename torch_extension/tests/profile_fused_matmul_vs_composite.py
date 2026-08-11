# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Profile a small-op composition against FusedMatMul fmm_with_scale_add.

For every base shape (B, M, K), two cases are tested:
    square:      x1 = x2 = x3 = (B, M, M)
    rectangular: x1 = (B, M, M), x2 = x3 = (B, M, K)

Both paths compute alpha * bmm(x1, x2) + beta * x3. The composite path uses
torch.bmm with an FP32 output, two scalar multiplications and one elementwise
addition; the fused path calls the current ``fused_mat_mul`` torch extension
with ``fused_op_type="fmm_with_scale_add"``.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


BASE_SHAPES = [
    (1, 512, 4096),
    (1, 4096, 8192),
    (1, 1024, 32768),
    (1, 2048, 4096),
    (1, 4, 16384),
    (2, 4096, 4096),
    (2, 2048, 4096),
    (1, 512, 7168),
    (1, 4096, 24576),
    (1, 1024, 65536),
    (1, 3072, 7168),
    (1, 4, 28672),
    (2, 7168, 7168),
    (2, 3072, 7168),
]
CASE_KINDS = ("square", "rectangular")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("composite", "fused", "report"), required=True
    )
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--beta", type=float, default=-1.25)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument(
        "--base-index",
        "--case-index",
        dest="base_indices",
        type=int,
        action="append",
        help="Zero-based index in the 14 base shapes. May be repeated; default runs all base shapes.",
    )
    parser.add_argument(
        "--case-kind",
        choices=CASE_KINDS,
        action="append",
        help="Run only the selected case kind. May be repeated; default runs both kinds.",
    )
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--composite-json", type=Path)
    parser.add_argument("--fused-json", type=Path)
    parser.add_argument("--msprof-composite", type=Path)
    parser.add_argument("--msprof-fused", type=Path)
    parser.add_argument("--output-report", type=Path)
    return parser.parse_args()


def selected_cases(
    base_indices: list[int] | None, case_kinds: list[str] | None
) -> list[dict[str, Any]]:
    indices = (
        list(range(len(BASE_SHAPES)))
        if base_indices is None
        else list(dict.fromkeys(base_indices))
    )
    invalid = [index for index in indices if index < 0 or index >= len(BASE_SHAPES)]
    if invalid:
        raise ValueError(
            f"base index out of range: {invalid}; valid range is [0, {len(BASE_SHAPES) - 1}]"
        )
    kinds = list(CASE_KINDS) if case_kinds is None else list(dict.fromkeys(case_kinds))
    cases = []
    for base_index in indices:
        batch, m, k = BASE_SHAPES[base_index]
        for case_kind in kinds:
            kind_index = CASE_KINDS.index(case_kind)
            output_n = m if case_kind == "square" else k
            cases.append(
                {
                    "case_id": base_index * len(CASE_KINDS) + kind_index,
                    "base_index": base_index,
                    "case_kind": case_kind,
                    "base_shape": [batch, m, k],
                    "x1_shape": [batch, m, m],
                    "x2_shape": [batch, m, output_n],
                    "x3_shape": [batch, m, output_n],
                    "output_shape": [batch, m, output_n],
                }
            )
    return cases


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[position]


def make_inputs(
    torch: Any, case: dict[str, Any], dtype: Any, device: str
) -> tuple[Any, Any, Any]:
    # Small fixed values avoid overflow while keeping input generation deterministic.
    x1 = torch.full(case["x1_shape"], 0.01, dtype=dtype, device=device)
    x2 = torch.full(case["x2_shape"], 0.02, dtype=dtype, device=device)
    if case["case_kind"] == "rectangular":
        x3 = x2.clone()
    else:
        x3 = torch.full(case["x3_shape"], 0.03, dtype=dtype, device=device)
    return x1, x2, x3


def composite_path(
    torch: Any, x1: Any, x2: Any, x3: Any, alpha: float, beta: float
) -> Any:
    accum = torch.bmm(x1, x2, out_dtype=torch.float32)
    scaled_accum = torch.mul(accum, alpha)
    scaled_x3 = torch.mul(x3, beta)
    return torch.add(scaled_accum, scaled_x3)


def measure_case(
    torch: Any,
    torch_npu: Any,
    operation: Callable[..., Any],
    x1: Any,
    x2: Any,
    x3: Any,
    alpha: Any,
    beta: Any,
    warmup: int,
    iterations: int,
) -> tuple[list[float], float]:
    output = None
    with torch.no_grad():
        for _ in range(warmup):
            output = operation(torch, x1, x2, x3, alpha, beta)
        torch_npu.npu.synchronize()

        start_event = torch_npu.npu.Event(enable_timing=True)
        end_event = torch_npu.npu.Event(enable_timing=True)
        elapsed_ms = []
        for _ in range(iterations):
            start_event.record()
            output = operation(torch, x1, x2, x3, alpha, beta)
            end_event.record()
            end_event.synchronize()
            elapsed_ms.append(float(start_event.elapsed_time(end_event)))

        # Reading one output element prevents the benchmark result from being unused.
        sample = float(output[0, 0, 0].float().cpu().item())
    return elapsed_ms, sample


def run_profile(args: argparse.Namespace) -> int:
    if args.warmup < 0 or args.iterations <= 0:
        raise ValueError("warmup must be non-negative and iterations must be positive")
    if args.output_json is None:
        raise ValueError("--output-json is required in composite/fused mode")

    import torch
    import torch_npu

    torch_npu.npu.set_device(args.device)
    device = f"npu:{args.device}"
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    if args.mode == "composite":
        operation = composite_path
        alpha_arg: Any = args.alpha
        beta_arg: Any = args.beta
    else:
        from cann_ops_nn_custom.ops.matmul.fused_mat_mul import fused_mat_mul

        def operation(
            torch_module: Any, x1: Any, x2: Any, x3: Any, alpha: Any, beta: Any
        ) -> Any:
            del torch_module
            return fused_mat_mul(
                x1,
                x2,
                x3=x3,
                alpha=alpha,
                beta=beta,
                fused_op_type="fmm_with_scale_add",
            )

        # Build the scalar tensors once so scalar construction is outside every profiled invocation.
        alpha_arg = torch.tensor(args.alpha, dtype=torch.float32, device=device)
        beta_arg = torch.tensor(args.beta, dtype=torch.float32, device=device)
    results: list[dict[str, Any]] = []

    cases = selected_cases(args.base_indices, args.case_kind)
    for case in cases:
        case_id = int(case["case_id"])
        base_index = int(case["base_index"])
        batch, m, _ = case["base_shape"]
        output_n = int(case["output_shape"][2])
        x1 = x2 = x3 = None
        print(
            f"START case={case_id:02d} base={base_index:02d} kind={case['case_kind']} mode={args.mode} "
            f"base_shape={tuple(case['base_shape'])} x1={tuple(case['x1_shape'])} "
            f"x2/x3={tuple(case['x2_shape'])}",
            flush=True,
        )
        try:
            x1, x2, x3 = make_inputs(torch, case, dtype, device)
            torch_npu.npu.synchronize()
            timings, sample = measure_case(
                torch,
                torch_npu,
                operation,
                x1,
                x2,
                x3,
                alpha_arg,
                beta_arg,
                args.warmup,
                args.iterations,
            )
            median_ms = statistics.median(timings)
            matmul_flops = 2 * batch * m * m * output_n
            result = {
                **case,
                "status": "PASS",
                "x2_x3_same_values": case["case_kind"] == "rectangular",
                "timings_ms": timings,
                "mean_ms": statistics.fmean(timings),
                "median_ms": median_ms,
                "min_ms": min(timings),
                "max_ms": max(timings),
                "p95_ms": percentile(timings, 0.95),
                "effective_tflops": matmul_flops / median_ms / 1.0e9,
                "sample_output": sample,
            }
            print(
                f"DONE  case={case_id:02d} kind={case['case_kind']} mode={args.mode} median_ms={median_ms:.6f} "
                f"mean_ms={result['mean_ms']:.6f} effective_tflops={result['effective_tflops']:.3f}",
                flush=True,
            )
        except (
            Exception
        ) as error:  # Preserve partial msprof results and continue with the next shape.
            result = {
                **case,
                "status": "ERROR",
                "error": f"{type(error).__name__}: {error}",
            }
            print(
                f"ERROR case={case_id:02d} mode={args.mode}: {result['error']}",
                file=sys.stderr,
                flush=True,
            )
        results.append(result)
        del x1, x2, x3
        gc.collect()
        torch_npu.npu.empty_cache()

    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": args.mode,
        "dtype": args.dtype,
        "alpha": args.alpha,
        "beta": args.beta,
        "warmup": args.warmup,
        "iterations": args.iterations,
        "device_index": args.device,
        "device_name": torch_npu.npu.get_device_name(args.device),
        "torch_version": torch.__version__,
        "torch_npu_version": getattr(torch_npu, "__version__", "unknown"),
        "ascend_custom_opp_path": os.getenv("ASCEND_CUSTOM_OPP_PATH", ""),
        "case_count": len(results),
        "results": results,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    error_count = sum(item["status"] != "PASS" for item in results)
    print(f"RESULT_JSON={args.output_json}", flush=True)
    print(
        f"SUMMARY mode={args.mode} pass={len(results) - error_count} error={error_count}",
        flush=True,
    )
    return int(error_count != 0)


def load_json(path: Path | None, name: str) -> dict[str, Any]:
    if path is None:
        raise ValueError(f"--{name}-json is required in report mode")
    return json.loads(path.read_text(encoding="utf-8"))


def format_shape(shape: list[int]) -> str:
    return "(" + ",".join(str(value) for value in shape) + ")"


def find_msprof_csv(root: Path | None, prefix: str) -> Path:
    if root is None or not root.exists():
        raise ValueError(f"msprof directory does not exist: {root}")
    candidates = sorted(root.rglob(f"{prefix}_*.csv"))
    if not candidates:
        raise ValueError(f"cannot find {prefix}_*.csv under {root}")
    return candidates[-1]


def load_msprof_statistics(root: Path | None) -> tuple[Path, dict[str, dict[str, str]]]:
    csv_path = find_msprof_csv(root, "op_statistic")
    with csv_path.open(newline="", encoding="utf-8-sig") as file:
        rows = {row["OP Type"]: row for row in csv.DictReader(file)}
    return csv_path, rows


def target_msprof_rows(
    mode: str, statistics: dict[str, dict[str, str]]
) -> list[dict[str, str]]:
    op_types = (
        ("BatchMatMulV3", "MatMulV3", "Mul", "Muls", "Add")
        if mode == "composite"
        else ("FusedMatMul",)
    )
    return [statistics[op_type] for op_type in op_types if op_type in statistics]


def load_kernel_measurements(
    root: Path | None, mode: str, profile: dict[str, Any]
) -> tuple[Path, dict[int, dict[str, Any]]]:
    summary_path = find_msprof_csv(root, "op_summary")
    target_ops = (
        {"BatchMatMulV3", "MatMulV3", "Mul", "Muls", "Add"}
        if mode == "composite"
        else {"FusedMatMul"}
    )
    rows = []
    with summary_path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            if row["OP Type"] in target_ops:
                rows.append(row)
    rows.sort(key=lambda row: float(row["Task Start Time(us)"].strip()))

    profile_results = profile["results"]
    failed = [item["case_id"] for item in profile_results if item["status"] != "PASS"]
    if failed:
        raise ValueError(
            f"cannot extract kernel timings for failed {mode} cases: {failed}"
        )
    warmup = int(profile["warmup"])
    iterations = int(profile["iterations"])
    repetitions = warmup + iterations
    tasks_per_call = 4 if mode == "composite" else 1
    expected_count = len(profile_results) * repetitions * tasks_per_call
    if len(rows) != expected_count:
        raise ValueError(
            f"unexpected {mode} target task count: got {len(rows)}, expected {expected_count} "
            f"({len(profile_results)} cases * {repetitions} calls * {tasks_per_call} tasks)"
        )

    measurements: dict[int, dict[str, Any]] = {}
    cursor = 0
    for item in profile_results:
        call_times = []
        op_counts: dict[str, int] = {}
        for _ in range(repetitions):
            call_rows = rows[cursor : cursor + tasks_per_call]
            cursor += tasks_per_call
            call_types = [row["OP Type"] for row in call_rows]
            if mode == "composite":
                matmul_count = sum(
                    op_type in {"MatMulV3", "BatchMatMulV3"} for op_type in call_types
                )
                valid_call = (
                    matmul_count == 1
                    and call_types.count("Mul") == 1
                    and call_types.count("Muls") == 1
                    and call_types.count("Add") == 1
                )
            else:
                valid_call = call_types == ["FusedMatMul"]
            if not valid_call:
                raise ValueError(
                    f"unexpected {mode} task sequence for case {item['case_id']}: {call_types}"
                )
            for op_type in call_types:
                op_counts[op_type] = op_counts.get(op_type, 0) + 1
            call_times.append(sum(float(row["Task Duration(us)"]) for row in call_rows))

        measured_times = call_times[warmup:]
        median_us = statistics.median(measured_times)
        batch, m, output_n = item["output_shape"]
        matmul_flops = 2 * batch * m * m * output_n
        measurements[int(item["case_id"])] = {
            "all_kernel_timings_us": call_times,
            "kernel_timings_us": measured_times,
            "kernel_mean_us": statistics.fmean(measured_times),
            "kernel_median_us": median_us,
            "kernel_min_us": min(measured_times),
            "kernel_max_us": max(measured_times),
            "kernel_effective_tflops": matmul_flops / median_us / 1.0e6,
            "op_counts": op_counts,
        }
    return summary_path, measurements


def geometric_mean(values: list[float]) -> float:
    return (
        math.exp(statistics.fmean(math.log(value) for value in values))
        if values
        else float("nan")
    )


def make_report(args: argparse.Namespace) -> int:
    composite = load_json(args.composite_json, "composite")
    fused = load_json(args.fused_json, "fused")
    if args.output_report is None:
        raise ValueError("--output-report is required in report mode")

    composite_results = {int(item["case_id"]): item for item in composite["results"]}
    fused_results = {int(item["case_id"]): item for item in fused["results"]}
    common_ids = sorted(composite_results.keys() & fused_results.keys())
    composite_summary_path, composite_kernel = load_kernel_measurements(
        args.msprof_composite, "composite", composite
    )
    fused_summary_path, fused_kernel = load_kernel_measurements(
        args.msprof_fused, "fused", fused
    )
    rows = []
    for case_id in common_ids:
        composite_item = composite_results[case_id]
        fused_item = fused_results[case_id]
        if (
            composite_item["base_shape"] != fused_item["base_shape"]
            or composite_item["case_kind"] != fused_item["case_kind"]
            or composite_item["x1_shape"] != fused_item["x1_shape"]
            or composite_item["x2_shape"] != fused_item["x2_shape"]
        ):
            raise ValueError(
                f"composite/fused case metadata mismatch for case {case_id}"
            )
        composite_us = float(composite_kernel[case_id]["kernel_median_us"])
        fused_us = float(fused_kernel[case_id]["kernel_median_us"])
        rows.append(
            {
                "case_id": case_id,
                "item": composite_item,
                "composite": composite_kernel[case_id],
                "fused": fused_kernel[case_id],
                "speedup": composite_us / fused_us,
            }
        )

    valid_speedups = [float(row["speedup"]) for row in rows]
    overall_geomean = geometric_mean(valid_speedups)
    total_composite = sum(float(row["composite"]["kernel_median_us"]) for row in rows)
    total_fused = sum(float(row["fused"]["kernel_median_us"]) for row in rows)
    total_speedup = total_composite / total_fused if total_fused else float("nan")
    faster_count = sum(speedup > 1.0 for speedup in valid_speedups)
    composite_stat_path, composite_statistics = load_msprof_statistics(
        args.msprof_composite
    )
    fused_stat_path, fused_statistics = load_msprof_statistics(args.msprof_fused)
    composite_target_rows = target_msprof_rows("composite", composite_statistics)
    fused_target_rows = target_msprof_rows("fused", fused_statistics)
    composite_target_time = sum(
        float(row["Total Time(us)"]) for row in composite_target_rows
    )
    fused_target_time = sum(float(row["Total Time(us)"]) for row in fused_target_rows)
    composite_target_count = sum(int(row["Count"]) for row in composite_target_rows)
    fused_target_count = sum(int(row["Count"]) for row in fused_target_rows)
    target_kernel_ratio = (
        composite_target_time / fused_target_time if fused_target_time else float("nan")
    )

    lines = [
        "# FusedMatMul fmm_with_scale_add 与小算子拼接性能分析报告",
        "",
        "## 测试方法",
        "",
        f"- 设备：`{fused.get('device_name', 'unknown')}`",
        f"- dtype：`{str(fused.get('dtype', 'unknown')).upper()}`",
        f"- 标量：`alpha={fused.get('alpha')}`，`beta={fused.get('beta')}`",
        f"- 14 个基础 shape，每个展开 Square/Rectangular 两类，共 `{len(rows)}` 个用例",
        "- Square：`x1=x2=x3=(B,M,M)`",
        "- Rectangular：`x1=(B,M,M)`、`x2=x3=(B,M,K)`，并保证 `x2/x3` 数值相同",
        f"- 每个用例预热 `{fused.get('warmup')}` 次、测量 `{fused.get('iterations')}` 次；丢弃预热任务后，对纯 kernel 组合耗时取中位数",
        "- 计算公式：`y = alpha * (x1 @ x2) + beta * x3`",
        "- 小算子拼接：`torch.bmm(out_dtype=torch.float32) -> alpha * accum -> beta * x3 -> elementwise add`，输出保持 FP32",
        '- 融合实现：`fused_mat_mul(x1, x2, x3=x3, alpha=alpha, beta=beta, fused_op_type="fmm_with_scale_add")`',
        "- Composite kernel：同一次调用的 `MatMul/BatchMatMul + Mul(FP32) + Muls(BF16) + Add(FP32)` 的 `Task Duration` 之和",
        "- Fused kernel：同一次调用的 `FusedMatMul` 的 `Task Duration`",
        "- 不计入 GetWorkspaceSize、tiling、ACLNN、Python、任务下发及其他 host 时间",
        f"- Composite OPP：CANN built-in（`ASCEND_CUSTOM_OPP_PATH={composite.get('ascend_custom_opp_path') or '<unset>'}`）",
        f"- Fused OPP：`ASCEND_CUSTOM_OPP_PATH={fused.get('ascend_custom_opp_path') or '<unset>'}`",
        f"- Composite msprof 目录：`{args.msprof_composite or '-'}`",
        f"- Fused msprof 目录：`{args.msprof_fused or '-'}`",
        "",
        "## 28 个用例的 Kernel 结果",
        "",
        "| # | 基础 (B,M,K) | 类型 | x1 | x2/x3 | Composite (us) | Fused (us) | 加速比 | Kernel 降幅 |",
        "|---:|---|---|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        item = row["item"]
        speedup = float(row["speedup"])
        reduction = (1.0 - 1.0 / speedup) * 100.0
        lines.append(
            f"| {row['case_id']} | `{format_shape(item['base_shape'])}` | {item['case_kind']} | "
            f"`{format_shape(item['x1_shape'])}` | `{format_shape(item['x2_shape'])}` | "
            f"{row['composite']['kernel_median_us']:.3f} | {row['fused']['kernel_median_us']:.3f} | "
            f"{speedup:.3f}x | {reduction:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 分类汇总",
            "",
            "| 类型 | 用例数 | Fused 更快 | 几何平均加速 | Kernel 中位数之和比值 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for case_kind in CASE_KINDS:
        kind_rows = [row for row in rows if row["item"]["case_kind"] == case_kind]
        kind_speedups = [float(row["speedup"]) for row in kind_rows]
        kind_composite = sum(
            float(row["composite"]["kernel_median_us"]) for row in kind_rows
        )
        kind_fused = sum(float(row["fused"]["kernel_median_us"]) for row in kind_rows)
        lines.append(
            f"| {case_kind} | {len(kind_rows)} | {sum(value > 1.0 for value in kind_speedups)} | "
            f"{geometric_mean(kind_speedups):.3f}x | {kind_composite / kind_fused:.3f}x |"
        )

    lines.extend(
        [
            "",
            "## msprof 核级统计",
            "",
            "| 路径 | OP Type | Core Type | Count | Total Time (us) | Avg Time (us) |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    for mode, statistics_rows in (
        ("Composite", composite_target_rows),
        ("Fused", fused_target_rows),
    ):
        for row in statistics_rows:
            lines.append(
                f"| {mode} | {row['OP Type']} | {row['Core Type']} | {row['Count']} | "
                f"{float(row['Total Time(us)']):.3f} | {float(row['Avg Time(us)']):.3f} |"
            )
    lines.extend(
        [
            "",
            f"- 包含预热的目标任务数：Composite `{composite_target_count}`；Fused `{fused_target_count}`。",
            f"- 包含预热的目标 kernel 时间合计：Composite `{composite_target_time:.3f} us`，Fused `{fused_target_time:.3f} us`，比值 `{target_kernel_ratio:.3f}x`。",
            f"- Composite op_statistic：`{composite_stat_path or '-'}`",
            f"- Fused op_statistic：`{fused_stat_path or '-'}`",
            f"- Composite op_summary：`{composite_summary_path}`",
            f"- Fused op_summary：`{fused_summary_path}`",
            "- `B=1` 的 batch matmul 在 msprof 中显示为 `MatMulV3`，`B=2` 显示为 `BatchMatMulV3`；两者合计仍是每次 Composite 一次矩阵乘。",
        ]
    )

    lines.extend(
        [
            "",
            "## 汇总与结论",
            "",
            f"- 成功对比：`{len(rows)}/28` 个用例",
            f"- Fused kernel 更快：`{faster_count}/{len(valid_speedups)}` 个用例",
            f"- 28 个用例的几何平均 kernel 加速比：`{overall_geomean:.3f}x`",
            f"- 28 个用例的 kernel 中位数求和：Composite `{total_composite:.3f} us`，Fused `{total_fused:.3f} us`，比值 `{total_speedup:.3f}x`",
            "- 结论仅针对 device kernel 执行时间，不代表包含 host 调用后的端到端延迟。",
            "- 环境说明：为隔离基线与自定义算子包，Composite 明确使用 CANN built-in OPP；Fused 使用 custom OPP。",
            "",
            "## 原始结果",
            "",
            f"- Composite JSON：`{args.composite_json}`",
            f"- Fused JSON：`{args.fused_json}`",
        ]
    )
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"REPORT={args.output_report}")
    print(f"GEOMEAN_KERNEL_SPEEDUP={overall_geomean:.6f}")
    print(f"TOTAL_KERNEL_SPEEDUP={total_speedup:.6f}")
    return int(len(rows) != len(BASE_SHAPES) * len(CASE_KINDS))


def main() -> int:
    args = parse_args()
    if args.mode == "report":
        return make_report(args)
    return run_profile(args)


if __name__ == "__main__":
    raise SystemExit(main())
