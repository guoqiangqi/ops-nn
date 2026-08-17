#!/usr/bin/env python3
"""Benchmark the fixed ApplyCamePart3 cases on CUDA with CUDA Events.

The reported ``gpu_us`` is the median of per-repeat CUDA-stream elapsed times.
Compilation and warmup are completed before any timed event is recorded.
"""

import argparse
import ast
import csv
import statistics
from pathlib import Path


DEFAULT_INPUT = Path(__file__).with_name("ttk_kernel_apply_came_part3_perf_200.csv")
DEFAULT_OUTPUT = Path(__file__).with_name("apply_came_part3_gpu_cuda_events_200.csv")


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=5)
    return parser.parse_args()


def _make_impl(torch, use_first_moment):
    def apply_came_part3(u, m, eps, beta1, clip_threshold, sum_square_u,
                         global_shape=None):
        u_fp32 = u.to(torch.float32)
        m_fp32 = m.to(torch.float32)
        if global_shape is None:
            global_n = u.shape[0]
            global_m = u.shape[1]
        else:
            global_n = global_shape[0].to(torch.float32)
            global_m = global_shape[1].to(torch.float32)

        scale = sum_square_u[0] / (global_n * global_m)
        scale = scale / clip_threshold[0]
        divisor = torch.where(scale > 1.0, scale, torch.ones_like(scale))
        u_hat = u_fp32 / divisor
        beta = beta1[0]
        updated_m = m_fp32 * beta + u_hat * (1.0 - beta)
        difference = u_hat - updated_m
        stat = difference * difference + eps[0]
        m_out = updated_m.to(m.dtype) if use_first_moment else m.clone()
        return m_out, stat.sum(dim=1), stat.sum(dim=0), stat.sum().reshape(1)

    # Each CSV row has fixed shapes. fullgraph makes graph breaks a hard failure
    # instead of silently timing an eager fragment.
    return torch.compile(apply_came_part3, fullgraph=True)


def _inputs(torch, row, device, seed):
    shapes = ast.literal_eval(row["input_shapes"])
    dtypes = ast.literal_eval(row["input_dtypes"])
    attrs = ast.literal_eval(row["attributes"])
    n, m = shapes[0]
    dtype = getattr(torch, dtypes[1])
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    u = torch.rand((n, m), dtype=torch.float32, device=device, generator=generator)
    u = u.mul_(2).sub_(1)
    moment = torch.rand((n, m), dtype=dtype, device=device, generator=generator)
    moment = moment.mul_(2).sub_(1)
    eps = torch.tensor([1.0e-6], dtype=torch.float32, device=device)
    beta1 = torch.tensor([0.9], dtype=torch.float32, device=device)
    clip_threshold = torch.tensor([1.0], dtype=torch.float32, device=device)
    sum_square_u = (u * u).sum().reshape(1)
    global_shape = None
    if shapes[6] is not None:
        global_shape = torch.tensor([n, m], dtype=torch.int64, device=device)
    return (
        (u, moment, eps, beta1, clip_threshold, sum_square_u, global_shape),
        attrs["use_first_moment"],
        n,
        m,
        dtypes[1],
    )


def _measure(torch, impl, inputs, warmup, iterations, repeats):
    for _ in range(warmup):
        impl(*inputs)
    torch.cuda.synchronize()

    samples_us = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            impl(*inputs)
        end.record()
        end.synchronize()
        samples_us.append(start.elapsed_time(end) * 1000.0 / iterations)
    return samples_us


def main():
    args = _arguments()
    if args.warmup < 1 or args.iterations < 1 or args.repeats < 1:
        raise ValueError("warmup, iterations, and repeats must all be positive")

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    device = torch.device(args.device)
    device_name = torch.cuda.get_device_name(device)
    with args.input.open(newline="") as stream:
        cases = list(csv.DictReader(stream))

    fields = [
        "testcase_name", "status", "gpu_us", "gpu_us_mean", "gpu_us_min",
        "gpu_us_max", "warmup", "iterations", "repeats", "dtype", "n", "m",
        "global_shape", "use_first_moment", "device", "torch_version",
        "timing_method", "error",
    ]
    results = []
    for index, row in enumerate(cases):
        result = {name: "" for name in fields}
        result["testcase_name"] = row["testcase_name"]
        result.update({
            "warmup": args.warmup,
            "iterations": args.iterations,
            "repeats": args.repeats,
            "device": device_name,
            "torch_version": torch.__version__,
            "timing_method": "torch.cuda.Event elapsed stream time",
        })
        try:
            inputs, use_first, n, m, dtype = _inputs(torch, row, device, index)
            # Every row intentionally specializes a fixed-shape graph. Reset the
            # process-wide Dynamo counters so a long case list cannot hit the
            # recompilation limit merely because the closure shares a code object.
            torch._dynamo.reset()
            impl = _make_impl(torch, use_first)
            samples = _measure(
                torch, impl, inputs, args.warmup, args.iterations, args.repeats)
            result.update({
                "status": "PASS",
                "gpu_us": f"{statistics.median(samples):.6f}",
                "gpu_us_mean": f"{statistics.fmean(samples):.6f}",
                "gpu_us_min": f"{min(samples):.6f}",
                "gpu_us_max": f"{max(samples):.6f}",
                "dtype": dtype,
                "n": n,
                "m": m,
                "global_shape": inputs[-1] is not None,
                "use_first_moment": use_first,
            })
        except Exception as exc:  # preserve a row so missing measurements are visible
            result["status"] = "FAIL"
            result["error"] = f"{type(exc).__name__}: {exc}"
        results.append(result)
        print(f"[{index + 1}/{len(cases)}] {result['testcase_name']}: {result['status']}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    failures = sum(row["status"] != "PASS" for row in results)
    print(f"wrote {len(results)} rows to {args.output} ({failures} failures)")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
