#!/usr/bin/env python3
"""Comprehensive AddRmsNorm correctness and performance validation.

The suite compares three paths:

1. Original decomposed Add + RMSNorm implemented with separate torch ops.
2. Add followed by torch_npu.npu_rms_norm.
3. Fused torch_npu.npu_add_rms_norm.

It is intentionally focused on the Timer-S1 target shape and BF16 path, while
also covering a few shape/input edge cases that are useful before submitting an
operator patch.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import torch
import torch_npu


DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


@dataclass(frozen=True)
class TestCase:
    name: str
    shape: tuple[int, ...]
    dtype: str
    pattern: str
    gamma_pattern: str
    epsilon: float
    run_perf: bool = False


def default_cases(include_extra_perf: bool) -> list[TestCase]:
    cases = [
        TestCase(
            name="timer_s1_target_rank3_random_perf",
            shape=(1, 360, 1024),
            dtype="bfloat16",
            pattern="random",
            gamma_pattern="timer_s1_weight",
            epsilon=1e-6,
            run_perf=True,
        ),
        TestCase(
            name="timer_s1_target_rank2_random",
            shape=(360, 1024),
            dtype="bfloat16",
            pattern="random",
            gamma_pattern="timer_s1_weight",
            epsilon=1e-6,
        ),
        TestCase(
            name="timer_s1_target_rank3_trend",
            shape=(1, 360, 1024),
            dtype="bfloat16",
            pattern="trend",
            gamma_pattern="timer_s1_weight",
            epsilon=1e-6,
        ),
        TestCase(
            name="timer_s1_target_rank3_residual_cancel",
            shape=(1, 360, 1024),
            dtype="bfloat16",
            pattern="residual_cancel",
            gamma_pattern="timer_s1_weight",
            epsilon=1e-6,
        ),
        TestCase(
            name="small_batch_rank3",
            shape=(1, 1, 1024),
            dtype="bfloat16",
            pattern="random",
            gamma_pattern="ones",
            epsilon=1e-6,
        ),
        TestCase(
            name="short_hidden_non_target",
            shape=(2, 32, 512),
            dtype="bfloat16",
            pattern="small_scale",
            gamma_pattern="random",
            epsilon=1e-6,
        ),
        TestCase(
            name="non_aligned_hidden_bf16",
            shape=(1, 17, 1000),
            dtype="bfloat16",
            pattern="random",
            gamma_pattern="timer_s1_weight",
            epsilon=1e-6,
        ),
        TestCase(
            name="large_scale_eps_1e_5",
            shape=(1, 64, 1024),
            dtype="bfloat16",
            pattern="large_scale",
            gamma_pattern="timer_s1_weight",
            epsilon=1e-5,
        ),
        TestCase(
            name="fp16_rank3_random",
            shape=(1, 32, 1024),
            dtype="float16",
            pattern="random",
            gamma_pattern="timer_s1_weight",
            epsilon=1e-6,
        ),
        TestCase(
            name="fp32_rank2_random",
            shape=(8, 128),
            dtype="float32",
            pattern="random",
            gamma_pattern="random",
            epsilon=1e-6,
        ),
        TestCase(
            name="zero_input",
            shape=(1, 8, 1024),
            dtype="bfloat16",
            pattern="zeros",
            gamma_pattern="ones",
            epsilon=1e-6,
        ),
    ]

    if include_extra_perf:
        cases.extend(
            [
                TestCase(
                    name="timer_s1_target_rank2_random_perf",
                    shape=(360, 1024),
                    dtype="bfloat16",
                    pattern="random",
                    gamma_pattern="timer_s1_weight",
                    epsilon=1e-6,
                    run_perf=True,
                ),
                TestCase(
                    name="larger_batch_rank3_perf",
                    shape=(2, 360, 1024),
                    dtype="bfloat16",
                    pattern="random",
                    gamma_pattern="timer_s1_weight",
                    epsilon=1e-6,
                    run_perf=True,
                ),
            ]
        )
    return cases


def sync():
    torch.npu.synchronize()


def summarize_us(values: list[float]) -> dict[str, float]:
    return {
        "min_us": min(values) * 1e6,
        "median_us": statistics.median(values) * 1e6,
        "mean_us": statistics.mean(values) * 1e6,
        "max_us": max(values) * 1e6,
    }


def make_inputs(case: TestCase, device: str, seed: int):
    dtype = DTYPES[case.dtype]
    torch.manual_seed(seed)
    shape = case.shape
    cols = shape[-1]

    if case.pattern == "random":
        x1 = torch.randn(shape, device=device, dtype=torch.float32)
        x2 = torch.randn(shape, device=device, dtype=torch.float32) * 0.5
    elif case.pattern == "trend":
        row_count = math.prod(shape[:-1])
        base = torch.linspace(-2.0, 2.0, cols, device=device, dtype=torch.float32)
        row_scale = torch.linspace(0.5, 1.5, row_count, device=device, dtype=torch.float32).reshape(*shape[:-1], 1)
        x1 = base.reshape(*([1] * (len(shape) - 1)), cols) * row_scale
        noise = torch.randn(shape, device=device, dtype=torch.float32) * 0.01
        x2 = torch.sin(base).reshape(*([1] * (len(shape) - 1)), cols) * 0.1 + noise
    elif case.pattern == "residual_cancel":
        x1 = torch.randn(shape, device=device, dtype=torch.float32)
        x2 = -x1 + torch.randn(shape, device=device, dtype=torch.float32) * 0.02
    elif case.pattern == "small_scale":
        x1 = torch.randn(shape, device=device, dtype=torch.float32) * 1e-3
        x2 = torch.randn(shape, device=device, dtype=torch.float32) * 1e-3
    elif case.pattern == "large_scale":
        x1 = torch.randn(shape, device=device, dtype=torch.float32) * 16.0
        x2 = torch.randn(shape, device=device, dtype=torch.float32) * 8.0
    elif case.pattern == "zeros":
        x1 = torch.zeros(shape, device=device, dtype=torch.float32)
        x2 = torch.zeros(shape, device=device, dtype=torch.float32)
    else:
        raise ValueError(f"Unknown pattern: {case.pattern}")

    if case.gamma_pattern == "ones":
        gamma = torch.ones((cols,), device=device, dtype=torch.float32)
    elif case.gamma_pattern == "random":
        gamma = torch.randn((cols,), device=device, dtype=torch.float32)
    elif case.gamma_pattern == "timer_s1_weight":
        gamma = 1.0 + torch.linspace(-0.1, 0.1, cols, device=device, dtype=torch.float32)
    else:
        raise ValueError(f"Unknown gamma pattern: {case.gamma_pattern}")

    return x1.to(dtype), x2.to(dtype), gamma.to(dtype)


def decomposed_add_rms_norm(x1: torch.Tensor, x2: torch.Tensor, gamma: torch.Tensor, eps: float):
    x = x1 + x2
    x_float = x.float()
    rstd = torch.rsqrt(torch.mean(x_float * x_float, dim=-1, keepdim=True) + eps)
    y = (x_float * rstd * gamma.float()).to(x1.dtype)
    return y, rstd.float(), x


def timer_s1_eps_outside_sqrt(x1: torch.Tensor, x2: torch.Tensor, gamma: torch.Tensor, eps: float):
    x = x1 + x2
    x_float = x.float()
    denom = torch.sqrt(torch.mean(x_float * x_float, dim=-1, keepdim=True)) + eps
    y = (x_float / denom * gamma.float()).to(x1.dtype)
    return y, (1.0 / denom).float(), x


def add_then_npu_rms_norm(x1: torch.Tensor, x2: torch.Tensor, gamma: torch.Tensor, eps: float):
    x = x1 + x2
    out = torch_npu.npu_rms_norm(x, gamma, eps)
    y, rstd = out if isinstance(out, (tuple, list)) else (out, None)
    if rstd is None:
        _, rstd, _ = fused_add_rms_norm(torch.zeros_like(x1), x, gamma, eps)
    return y, rstd, x


def fused_add_rms_norm(x1: torch.Tensor, x2: torch.Tensor, gamma: torch.Tensor, eps: float):
    y, rstd, x = torch_npu.npu_add_rms_norm(x1, x2, gamma, eps)
    return y, rstd, x


def compare_tensors(label: str, actual: torch.Tensor, expected: torch.Tensor, atol: float, rtol: float):
    actual_f = actual.detach().float()
    expected_f = expected.detach().float()
    diff = (actual_f - expected_f).abs()
    tolerance = atol + rtol * expected_f.abs()
    fail_mask = diff > tolerance
    fail_count = int(fail_mask.sum().item())
    max_abs = float(diff.max().item())
    max_rel = float((diff / torch.maximum(expected_f.abs(), torch.full_like(expected_f, 1e-12))).max().item())
    max_excess = float(torch.clamp(diff - tolerance, min=0).max().item())
    max_index = int(diff.flatten().argmax().item())
    result = {
        "label": label,
        "max_abs": max_abs,
        "max_rel": max_rel,
        "fail_count": fail_count,
        "total": int(diff.numel()),
        "max_excess": max_excess,
        "max_index": max_index,
        "atol": atol,
        "rtol": rtol,
    }
    print(
        f"    {label}: max_abs={max_abs:.8e} max_rel={max_rel:.8e} "
        f"fail={fail_count}/{result['total']} max_excess={max_excess:.8e}"
    )
    return result


def bench_path(
    label: str,
    fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, float], tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    x1: torch.Tensor,
    x2: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
    warmup: int,
    iters: int,
):
    for _ in range(warmup):
        y, rstd, x = fn(x1, x2, gamma, eps)
        sync()
        del y, rstd, x

    times: list[float] = []
    for _ in range(iters):
        sync()
        start = time.perf_counter()
        y, rstd, x = fn(x1, x2, gamma, eps)
        sync()
        end = time.perf_counter()
        del y, rstd, x
        times.append(end - start)

    summary = summarize_us(times)
    print(
        f"    {label}: median={summary['median_us']:.3f}us "
        f"mean={summary['mean_us']:.3f}us min={summary['min_us']:.3f}us max={summary['max_us']:.3f}us"
    )
    return {"times_sec": times, "summary": summary}


def run_case(case: TestCase, args):
    print(f"\n[CASE] {case.name}")
    print(
        f"  shape={case.shape} dtype={case.dtype} pattern={case.pattern} "
        f"gamma={case.gamma_pattern} eps={case.epsilon} perf={case.run_perf}"
    )

    x1, x2, gamma = make_inputs(case, args.device, args.seed)
    eps = case.epsilon

    with torch.no_grad():
        ref_y, ref_rstd, ref_x = decomposed_add_rms_norm(x1, x2, gamma, eps)
        timer_y, _, _ = timer_s1_eps_outside_sqrt(x1, x2, gamma, eps)
        add_rms_y, add_rms_rstd, add_rms_x = add_then_npu_rms_norm(x1, x2, gamma, eps)
        fused_y, fused_rstd, fused_x = fused_add_rms_norm(x1, x2, gamma, eps)
        sync()

    print("  correctness:")
    comparisons = {
        "fused_y_vs_decomposed_formula": compare_tensors(
            "fused_y_vs_decomposed_formula", fused_y, ref_y, args.atol, args.rtol
        ),
        "fused_rstd_vs_decomposed_formula": compare_tensors(
            "fused_rstd_vs_decomposed_formula", fused_rstd, ref_rstd, args.rstd_atol, args.rstd_rtol
        ),
        "fused_x_vs_decomposed_add": compare_tensors("fused_x_vs_decomposed_add", fused_x, ref_x, args.atol, args.rtol),
        "fused_y_vs_add_plus_npu_rms_norm": compare_tensors(
            "fused_y_vs_add_plus_npu_rms_norm", fused_y, add_rms_y, args.atol, args.rtol
        ),
        "fused_rstd_vs_add_plus_npu_rms_norm": compare_tensors(
            "fused_rstd_vs_add_plus_npu_rms_norm", fused_rstd, add_rms_rstd, args.rstd_atol, args.rstd_rtol
        ),
        "fused_x_vs_add_plus_npu_rms_norm": compare_tensors(
            "fused_x_vs_add_plus_npu_rms_norm", fused_x, add_rms_x, args.atol, args.rtol
        ),
        "fused_y_vs_timer_s1_eps_outside_sqrt": compare_tensors(
            "fused_y_vs_timer_s1_eps_outside_sqrt", fused_y, timer_y, args.timer_s1_atol, args.timer_s1_rtol
        ),
    }

    required = [
        "fused_y_vs_decomposed_formula",
        "fused_rstd_vs_decomposed_formula",
        "fused_x_vs_decomposed_add",
        "fused_y_vs_add_plus_npu_rms_norm",
        "fused_rstd_vs_add_plus_npu_rms_norm",
        "fused_x_vs_add_plus_npu_rms_norm",
    ]
    correctness_pass = all(comparisons[name]["fail_count"] == 0 for name in required)

    performance: dict[str, Any] | None = None
    if case.run_perf and not args.correctness_only:
        print("  performance:")
        gc.collect()
        torch.npu.empty_cache()
        with torch.no_grad():
            decomp = bench_path(
                "original_decomposed_add_rms_norm",
                decomposed_add_rms_norm,
                x1,
                x2,
                gamma,
                eps,
                args.warmup,
                args.iters,
            )
            add_rms = bench_path(
                "torch_add_plus_npu_rms_norm",
                add_then_npu_rms_norm,
                x1,
                x2,
                gamma,
                eps,
                args.warmup,
                args.iters,
            )
            fused = bench_path(
                "fused_npu_add_rms_norm",
                fused_add_rms_norm,
                x1,
                x2,
                gamma,
                eps,
                args.warmup,
                args.iters,
            )

        decomp_median = decomp["summary"]["median_us"]
        add_rms_median = add_rms["summary"]["median_us"]
        fused_median = fused["summary"]["median_us"]
        speedups = {
            "vs_original_decomposed_pct": (decomp_median / fused_median - 1.0) * 100.0,
            "vs_torch_add_plus_npu_rms_norm_pct": (add_rms_median / fused_median - 1.0) * 100.0,
        }
        print(
            "  speedup: "
            f"vs_decomposed={speedups['vs_original_decomposed_pct']:.3f}% "
            f"vs_add_plus_npu_rms_norm={speedups['vs_torch_add_plus_npu_rms_norm_pct']:.3f}%"
        )
        performance = {
            "benchmarks": {
                "original_decomposed_add_rms_norm": decomp,
                "torch_add_plus_npu_rms_norm": add_rms,
                "fused_npu_add_rms_norm": fused,
            },
            "speedups": speedups,
            "pass": (
                speedups["vs_original_decomposed_pct"] >= args.min_speedup_vs_decomposed_pct
                and speedups["vs_torch_add_plus_npu_rms_norm_pct"] >= args.min_speedup_vs_add_rms_pct
            ),
        }

    result = {
        "case": asdict(case),
        "correctness": {
            "pass": correctness_pass,
            "required_comparisons": required,
            "comparisons": comparisons,
        },
        "performance": performance,
    }
    print(f"  correctness_pass={correctness_pass}")
    if performance is not None:
        print(f"  performance_pass={performance['pass']}")
    return result


def parse_shape(text: str) -> tuple[int, ...]:
    values = tuple(int(item) for item in text.replace("x", ",").split(",") if item.strip())
    if len(values) < 2:
        raise argparse.ArgumentTypeError("shape must have at least 2 dims, e.g. 1,360,1024")
    return values


def parse_args():
    parser = argparse.ArgumentParser(description="Validate AddRmsNorm correctness and performance")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--iters", type=int, default=300)
    parser.add_argument("--correctness-only", action="store_true")
    parser.add_argument("--include-extra-perf", action="store_true")
    parser.add_argument("--json-out", default="/tmp/add_rms_norm_correctness_perf_suite.json")
    parser.add_argument("--atol", type=float, default=0.03)
    parser.add_argument("--rtol", type=float, default=0.03)
    parser.add_argument("--rstd-atol", type=float, default=0.002)
    parser.add_argument("--rstd-rtol", type=float, default=0.002)
    parser.add_argument("--timer-s1-atol", type=float, default=0.05)
    parser.add_argument("--timer-s1-rtol", type=float, default=0.05)
    parser.add_argument("--min-speedup-vs-decomposed-pct", type=float, default=30.0)
    parser.add_argument("--min-speedup-vs-add-rms-pct", type=float, default=5.0)
    parser.add_argument("--no-require-speedup", action="store_true")
    parser.add_argument(
        "--single-shape",
        type=parse_shape,
        default=None,
        help="Run one custom BF16 random case, e.g. --single-shape 1,360,1024",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    torch.npu.set_device(args.device)

    print("[ENV]")
    print(f"  torch={torch.__version__}")
    print(f"  torch_npu={getattr(torch_npu, '__version__', 'unknown')}")
    print(f"  npu_available={torch.npu.is_available()}")
    print(f"  device={args.device}")

    print("[SCHEMA]")
    for name in ("npu_rms_norm", "npu_add_rms_norm"):
        op = getattr(torch.ops.npu, name)
        try:
            for overload in op.overloads():
                print(f"  {name}.{overload}: {getattr(op, overload)._schema}")
        except Exception as exc:
            print(f"  {name}: schema unavailable: {exc}")

    if args.single_shape is not None:
        cases = [
            TestCase(
                name="single_custom_bf16_random_perf",
                shape=args.single_shape,
                dtype="bfloat16",
                pattern="random",
                gamma_pattern="timer_s1_weight",
                epsilon=1e-6,
                run_perf=True,
            )
        ]
    else:
        cases = default_cases(args.include_extra_perf)

    results = [run_case(case, args) for case in cases]

    correctness_pass = all(item["correctness"]["pass"] for item in results)
    performance_items = [item["performance"] for item in results if item["performance"] is not None]
    performance_pass = all(item["pass"] for item in performance_items)
    speedup_required = bool(performance_items) and not args.no_require_speedup and not args.correctness_only
    overall_pass = correctness_pass and (performance_pass or not speedup_required)

    output = {
        "config": vars(args) | {"single_shape": list(args.single_shape) if args.single_shape else None},
        "cases": results,
        "summary": {
            "case_count": len(results),
            "correctness_pass": correctness_pass,
            "performance_case_count": len(performance_items),
            "performance_pass": performance_pass,
            "speedup_required": speedup_required,
            "overall_pass": overall_pass,
        },
    }
    Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json_out).write_text(json.dumps(output, indent=2), encoding="utf-8")

    print("\n[SUMMARY]")
    print(f"  cases={len(results)}")
    print(f"  correctness_pass={correctness_pass}")
    print(f"  performance_cases={len(performance_items)}")
    print(f"  performance_pass={performance_pass}")
    print(f"  speedup_required={speedup_required}")
    print(f"  overall_pass={overall_pass}")
    print(f"  json_out={args.json_out}")

    if not overall_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
