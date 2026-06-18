#!/usr/bin/env python3
"""Microbenchmark Add+RMSNorm variants on Timer-S1 target shapes."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Callable

import torch
import torch_npu


def summarize(values: list[float]) -> dict[str, float]:
    return {
        "min_us": min(values) * 1e6,
        "median_us": statistics.median(values) * 1e6,
        "mean_us": statistics.mean(values) * 1e6,
        "max_us": max(values) * 1e6,
    }


def sync():
    torch.npu.synchronize()


def timer_s1_decomposed(x1: torch.Tensor, x2: torch.Tensor, gamma: torch.Tensor, eps: float):
    x = x1 + x2
    y = x * torch.rsqrt(torch.mean(x.pow(2), dim=-1, keepdim=True) + eps)
    y = gamma * y
    return y, x


def torch_add_npu_rms_norm(x1: torch.Tensor, x2: torch.Tensor, gamma: torch.Tensor, eps: float):
    x = x1 + x2
    out = torch_npu.npu_rms_norm(x, gamma, eps)
    y = out[0] if isinstance(out, (tuple, list)) else out
    return y, x


def fused_add_rms_norm(x1: torch.Tensor, x2: torch.Tensor, gamma: torch.Tensor, eps: float):
    y, _, x = torch_npu.npu_add_rms_norm(x1, x2, gamma, eps)
    return y, x


def bench(
    label: str,
    fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, float], tuple[torch.Tensor, torch.Tensor]],
    x1: torch.Tensor,
    x2: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
    warmup: int,
    iters: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
    for _ in range(warmup):
        y, x = fn(x1, x2, gamma, eps)
        sync()
        del y, x

    times: list[float] = []
    y_last = None
    x_last = None
    for _ in range(iters):
        sync()
        start = time.perf_counter()
        y, x = fn(x1, x2, gamma, eps)
        sync()
        end = time.perf_counter()
        times.append(end - start)
        y_last = y
        x_last = x

    if y_last is None or x_last is None:
        raise RuntimeError("No benchmark iteration ran")

    summary = summarize(times)
    print(
        f"{label}: median={summary['median_us']:.3f}us "
        f"mean={summary['mean_us']:.3f}us min={summary['min_us']:.3f}us max={summary['max_us']:.3f}us"
    )
    return y_last, x_last, {"times_sec": times, "summary": summary}


def compare(label: str, actual: torch.Tensor, expected: torch.Tensor, atol: float, rtol: float):
    actual_f = actual.detach().float()
    expected_f = expected.detach().float()
    diff = (actual_f - expected_f).abs()
    tolerance = atol + rtol * expected_f.abs()
    fail_count = int((diff > tolerance).sum().item())
    result = {
        "max_abs": float(diff.max().item()),
        "max_rel": float((diff / torch.maximum(expected_f.abs(), torch.full_like(expected_f, 1e-12))).max().item()),
        "fail_count": fail_count,
        "total": int(diff.numel()),
        "max_excess": float(torch.clamp(diff - tolerance, min=0).max().item()),
    }
    print(
        f"{label}: max_abs={result['max_abs']:.8e} max_rel={result['max_rel']:.8e} "
        f"fail={fail_count}/{result['total']} max_excess={result['max_excess']:.8e}"
    )
    return result


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark Timer-S1 Add+RMSNorm micro paths")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--rows", type=int, default=360)
    parser.add_argument("--cols", type=int, default=1024)
    parser.add_argument("--epsilon", type=float, default=1e-6)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iters", type=int, default=500)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--atol", type=float, default=0.02)
    parser.add_argument("--rtol", type=float, default=0.02)
    parser.add_argument("--json-out", default="")
    return parser.parse_args()


def main():
    args = parse_args()
    dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[args.dtype]

    torch.npu.set_device(args.device)
    torch.manual_seed(args.seed)

    shape = (args.rows, args.cols)
    x1 = torch.randn(shape, device=args.device, dtype=torch.float32).to(dtype)
    x2 = torch.randn(shape, device=args.device, dtype=torch.float32).to(dtype)
    gamma = torch.randn((args.cols,), device=args.device, dtype=torch.float32).to(dtype)

    print("[CONFIG]")
    for key, value in sorted(vars(args).items()):
        print(f"  {key}: {value}")
    print(f"  shape: {shape}")

    print("[SCHEMA]")
    for name in ("npu_rms_norm", "npu_add_rms_norm"):
        op = getattr(torch.ops.npu, name)
        try:
            overloads = op.overloads()
            print(f"  {name}.overloads={overloads}")
            for overload in overloads:
                print(f"  {name}.{overload}: {getattr(op, overload)._schema}")
        except Exception as exc:  # pragma: no cover
            print(f"  {name}: schema unavailable: {exc}")

    print("[BENCH]")
    decomp_y, decomp_x, decomp_bench = bench(
        "timer_s1_decomposed",
        timer_s1_decomposed,
        x1,
        x2,
        gamma,
        args.epsilon,
        args.warmup,
        args.iters,
    )
    add_rms_y, add_rms_x, add_rms_bench = bench(
        "torch_add_plus_npu_rms_norm",
        torch_add_npu_rms_norm,
        x1,
        x2,
        gamma,
        args.epsilon,
        args.warmup,
        args.iters,
    )
    fused_y, fused_x, fused_bench = bench(
        "fused_npu_add_rms_norm",
        fused_add_rms_norm,
        x1,
        x2,
        gamma,
        args.epsilon,
        args.warmup,
        args.iters,
    )

    print("[COMPARE]")
    comparisons = {
        "fused_y_vs_decomposed_y": compare("fused_y_vs_decomposed_y", fused_y, decomp_y, args.atol, args.rtol),
        "fused_x_vs_decomposed_x": compare("fused_x_vs_decomposed_x", fused_x, decomp_x, args.atol, args.rtol),
        "fused_y_vs_add_rms_y": compare("fused_y_vs_add_rms_y", fused_y, add_rms_y, args.atol, args.rtol),
        "fused_x_vs_add_rms_x": compare("fused_x_vs_add_rms_x", fused_x, add_rms_x, args.atol, args.rtol),
    }

    base_decomp = decomp_bench["summary"]["median_us"]
    base_add_rms = add_rms_bench["summary"]["median_us"]
    fused = fused_bench["summary"]["median_us"]
    speedups = {
        "vs_timer_s1_decomposed_pct": (base_decomp / fused - 1.0) * 100.0,
        "vs_torch_add_plus_npu_rms_norm_pct": (base_add_rms / fused - 1.0) * 100.0,
    }
    print("[SPEEDUP]")
    for key, value in speedups.items():
        print(f"  {key}: {value:.3f}%")

    result = {
        "config": vars(args),
        "shape": list(shape),
        "benchmarks": {
            "timer_s1_decomposed": decomp_bench,
            "torch_add_plus_npu_rms_norm": add_rms_bench,
            "fused_npu_add_rms_norm": fused_bench,
        },
        "comparisons": comparisons,
        "speedups": speedups,
    }
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"[JSON] {args.json_out}")


if __name__ == "__main__":
    main()
