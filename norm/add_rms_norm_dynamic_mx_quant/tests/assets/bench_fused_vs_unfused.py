#!/usr/bin/env python3
"""Benchmark fused (V2 with x0) vs unfused (add + V1 without x0).

Fused:   npu_add_rms_norm_dynamic_mx_quant(x1, x2, gamma, x0=x0, ...)
Unfused: x_sum = torch.add(x0, x1)
         npu_add_rms_norm_dynamic_mx_quant(x_sum, x2, gamma, ...)

Both compute (x0+x1)+x2 then RMS norm + MX quant.
Fused does the addition in fp32 inside the kernel.
Unfused does the addition in fp16 via torch.add (separate kernel launch).
"""
import time
import torch
import torch_npu

WARMUP = 10
ITERS = 100

SHAPES = [
    ("FULL_LOAD 4x4096", (4, 4096)),
    ("FULL_LOAD 4x8192", (4, 8192)),
    ("SPLIT_R 4x16384", (4, 16384)),
    ("SPLIT_R 4x32768", (4, 32768)),
    ("SPLIT_R 8x32768", (8, 32768)),
]


def bench_fn(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.npu.synchronize()
    t1 = time.perf_counter()
    return (t1 - t0) / iters * 1000  # ms per call


def run_bench(label, shape):
    N, D = shape
    x1 = torch.randn(N, D, dtype=torch.float16).npu()
    x2 = torch.randn(N, D, dtype=torch.float16).npu()
    gamma = torch.randn(D, dtype=torch.float16).npu()
    x0 = torch.randn(N, D, dtype=torch.float16).npu()
    kwargs = dict(epsilon=1e-6, scale_alg=0, round_mode="rint")

    # Fused: single op with x0
    def fused():
        return torch_npu.npu_add_rms_norm_dynamic_mx_quant(x1, x2, gamma, x0=x0, **kwargs)

    # Unfused: add(x0, x1) then rms_norm_dynamic_mx_quant without x0
    def unfused():
        x_sum = torch.add(x0, x1)
        return torch_npu.npu_add_rms_norm_dynamic_mx_quant(x_sum, x2, gamma, **kwargs)

    fused_ms = bench_fn(fused, WARMUP, ITERS)
    unfused_ms = bench_fn(unfused, WARMUP, ITERS)
    speedup = unfused_ms / fused_ms if fused_ms > 0 else float("inf")

    print(f"{label:25s} | fused={fused_ms:7.3f}ms  unfused={unfused_ms:7.3f}ms  speedup={speedup:.2f}x")

    # Verify outputs match (fused does fp32 add, unfused does fp16 add → may differ slightly)
    y_f, x_f, mx_f, rstd_f = fused()
    y_u, x_u, mx_u, rstd_u = unfused()
    y_match = torch.equal(y_f, y_u)
    x_match = torch.equal(x_f, x_u)
    print(f"{'':25s} | y_equal={y_match}  x_equal={x_match}")
    if not y_match:
        diff = (y_f.float() - y_u.float()).abs()
        print(f"{'':25s} | y max_diff={diff.max().item():.6f}  y_mismatch_rate={(diff > 0).float().mean().item():.4f}")
    if not x_match:
        diff = (x_f.float() - x_u.float()).abs()
        print(f"{'':25s} | x max_diff={diff.max().item():.6f}")


if __name__ == "__main__":
    print(f"Warmup={WARMUP}, Iters={ITERS}, dtype=fp16, dst_type=default(FP4_E2M1 packed)")
    print("-" * 80)
    for label, shape in SHAPES:
        run_bench(label, shape)
    print("-" * 80)
