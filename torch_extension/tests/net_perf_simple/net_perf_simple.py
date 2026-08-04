#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SituGlu 性能对比（精简版）：自定义算子 vs NPU 小算子拼接标杆。

测量 torch.ops.cann_ops_nn.situ_glu / situ_glu_grad 与其等价的
小算子拼接标杆（tanh + sigmoid + split + cat + 逐元素乘，NPU 张量）的
单次平均耗时，并输出对比结果。

用法:
    python net_perf_simple.py
    python net_perf_simple.py --iters 50 --warmup 10
    python net_perf_simple.py --dtype float16
"""

from __future__ import annotations

import argparse
import time

import torch
import torch_npu
import cann_ops_nn


# ---- 测试配置（网络场景）----------------------------------------------------
SHAPES = [(130816, 6144), (262528, 6144)]
DIM = -1
BETA = 4.0
LINEAR_BETA = 25.0
ACTIVATE_LEFT = True
DTYPE_DEFAULT = "bfloat16"
DTYPE_MAP = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


# ---- 小算子拼接标杆（NPU 张量上运行）-----------------------------------------
def situ_glu_baseline(x, dim=-1, beta=1.0, linear_beta=0.0, activate_left=True):
    d = x.shape[dim] // 2
    left, right = x.split(d, dim=dim)
    gate, up = (left, right) if activate_left else (right, left)
    gate = gate.to(torch.float32)
    up = up.to(torch.float32)
    situ_a = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
    if linear_beta is not None and linear_beta > 0:
        up = linear_beta * torch.tanh(up / linear_beta)
    return (situ_a * up).to(x.dtype)


def situ_glu_grad_baseline(grad_y, x, dim=-1, beta=1.0, linear_beta=0.0, activate_left=True):
    d = x.shape[dim] // 2
    left, right = x.split(d, dim=dim)
    gate, up = (left, right) if activate_left else (right, left)
    gate = gate.to(torch.float32)
    up = up.to(torch.float32)
    grad_y = grad_y.to(torch.float32)

    t = torch.tanh(gate / beta)
    s = torch.sigmoid(gate)
    situ_a = beta * t * s
    up_prime = linear_beta * torch.tanh(up / linear_beta) if linear_beta > 0 else up

    grad_situ_a = grad_y * up_prime
    grad_up_prime = grad_y * situ_a
    grad_gate = grad_situ_a * s * ((1 - t * t) + beta * t * (1 - s))
    grad_up = grad_up_prime * (1 - torch.tanh(up / linear_beta) ** 2) if linear_beta > 0 else grad_up_prime

    grad_gate = grad_gate.to(x.dtype)
    grad_up = grad_up.to(x.dtype)
    return torch.cat([grad_gate, grad_up], dim=dim) if activate_left else torch.cat([grad_up, grad_gate], dim=dim)


# ---- 计时工具 ---------------------------------------------------------------
def bench(fn, warmup=5, iters=20):
    """返回单次平均耗时（ms）。用 NPU 同步 + perf_counter 计时。"""
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1000.0  # ms


def make_x(shape, dtype, device):
    x = torch.randn(shape, dtype=torch.float32, device="cpu")
    if dtype != torch.float32:
        x = x.to(dtype)
    return x.to(device)


def make_grad_y(x, dim):
    shape = list(x.shape)
    idx = dim if dim >= 0 else dim + len(x.shape)
    shape[idx] = x.shape[idx] // 2
    return torch.randn(shape, dtype=x.dtype, device=x.device)


def run_case(shape, dtype, device, warmup, iters):
    x = make_x(shape, dtype, device)
    grad_y = make_grad_y(x, DIM)
    kw = dict(dim=DIM, beta=BETA, linear_beta=LINEAR_BETA, activate_left=ACTIVATE_LEFT)

    fwd_custom = bench(lambda: torch.ops.cann_ops_nn.situ_glu(x, **kw), warmup, iters)
    fwd_base = bench(lambda: situ_glu_baseline(x, **kw), warmup, iters)

    bwd_custom = bench(lambda: torch.ops.cann_ops_nn.situ_glu_grad(grad_y, x, **kw), warmup, iters)
    bwd_base = bench(lambda: situ_glu_grad_baseline(grad_y, x, **kw), warmup, iters)

    return {
        "shape": shape,
        "fwd_custom": fwd_custom,
        "fwd_base": fwd_base,
        "fwd_speedup": fwd_base / fwd_custom if fwd_custom > 0 else float("inf"),
        "bwd_custom": bwd_custom,
        "bwd_base": bwd_base,
        "bwd_speedup": bwd_base / bwd_custom if bwd_custom > 0 else float("inf"),
    }


def fmt_ms(v):
    return f"{v:8.3f}"


def main():
    parser = argparse.ArgumentParser(description="SituGlu 性能对比（精简版）")
    parser.add_argument("--dtype", choices=list(DTYPE_MAP), default=DTYPE_DEFAULT)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--device", default="npu:0")
    args = parser.parse_args()

    if not torch.npu.is_available():
        raise SystemExit("ERROR: NPU 不可用")
    device = torch.device(args.device)
    dtype = DTYPE_MAP[args.dtype]

    header = (
        f"============ SituGlu 性能对比 ============\n"
        f"dtype={args.dtype}  beta={BETA}  linear_beta={LINEAR_BETA}  "
        f"dim={DIM}  activate_left={ACTIVATE_LEFT}\n"
        f"warmup={args.warmup}  iters={args.iters}  device={args.device}\n"
        f"标杆 = 小算子拼接 (tanh+sigmoid+split+cat+逐元素乘, NPU 张量)\n"
        f"------------------------------------------"
    )
    print(header)

    rows = []
    for shape in SHAPES:
        r = run_case(shape, dtype, device, args.warmup, args.iters)
        rows.append(r)
        print(
            f"shape={str(shape):<16}\n"
            f"  [forward ] custom {fmt_ms(r['fwd_custom'])} ms | baseline {fmt_ms(r['fwd_base'])} ms | speedup {r['fwd_speedup']:.2f}x\n"
            f"  [backward] custom {fmt_ms(r['bwd_custom'])} ms | baseline {fmt_ms(r['bwd_base'])} ms | speedup {r['bwd_speedup']:.2f}x"
        )

    print("------------------------------------------")
    # 汇总：正反向加速比
    print("[summary] forward  speedup: " + ", ".join(
        f"{r['shape']}={r['fwd_speedup']:.2f}x" for r in rows))
    print("[summary] backward speedup: " + ", ".join(
        f"{r['shape']}={r['bwd_speedup']:.2f}x" for r in rows))
    print("==========================================")


if __name__ == "__main__":
    main()
