#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Per-call latency of every fast Hadamard op, via torch.ops.

One table for the whole family, so the vector and cube implementations of the same
transform are always measured on the same buffers in the same run:

    copy_us  plain device-to-device copy of the same bytes -- the memory-bound floor
    vec_us   fast_hadamard                 (vector, UB butterfly, n <= 16384)
    one_us   fast_hadamard_onesided        (cube, Y = X * H_n, 64 <= n <= 512)
    two_us   fast_hadamard_twosided        (cube, Y = H_R * X * H_C, 256 <= n <= 32768)
    dyn_us   fast_hadamard_dynamic_quant   (vector, + int4 dynamic quant, 64 <= n <= 16384)
    rotq_us  rotate_quant                  (cube matmul rotate + int8 dynamic quant)

A column reads '-' where the op does not support that n, or is not in this build. Two
batch tiers per n: a small one the host launch dominates, and a large one device time
dominates -- see the trailer under the table.

rotq_us is an external baseline and shows '-' unless rotate_quant is built+installed:
    bash build.sh --pkg --soc=ascend910b --ops=rotate_quant && ./build_out/*.run

Run on the NPU server, after installing the ascend_ops_nn extension:
    ASCEND_RT_VISIBLE_DEVICES=<free-id> python3 benchmark.py
"""

import os
from pathlib import Path

import torch
import torch_npu
import ascend_ops_nn

torch_npu.__name__
ascend_ops_nn.__name__

WARMUP, REPEATS, POOL = 10, 50, 4
DIMS = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]

SMALL_BATCH = 64
LARGE_ELEMS = 2**24

MAX_VECTOR_N = 16384
ONESIDED_RANGE = (64, 512)
TWOSIDED_RANGE = (256, 32768)
DYNAMIC_QUANT_RANGE = (64, 16384)
ROTATE_QUANT_RANGE = (128, 1024)


def bench_us(call):
    """Mean us/launch over a rotating buffer pool, timed with NPU events."""
    for i in range(WARMUP):
        call(i)
    torch.npu.synchronize()
    start, end = (
        torch.npu.Event(enable_timing=True),
        torch.npu.Event(enable_timing=True),
    )
    start.record()
    for i in range(REPEATS):
        call(WARMUP + i)
    end.record()
    torch.npu.synchronize()
    return start.elapsed_time(end) / REPEATS * 1e3  # ms -> us


def pool(factory):
    return [factory() for _ in range(POOL)]


def in_range(n, bounds):
    return bounds[0] <= n <= bounds[1]


def hadamard_matrix(n, dev):
    """n x n Sylvester (+-1) Hadamard rotation matrix, fp16 on device (rotate_quant input)."""
    h = torch.ones(1, 1, dtype=torch.float16)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h.to(dev)


def load_rotate_quant():
    """JIT-build the optional rotate_quant baseline binding. Returns the op or None."""
    from torch.utils.cpp_extension import load

    ascend = (
        os.environ.get("ASCEND_TOOLKIT_HOME")
        or os.environ.get("ASCEND_HOME_PATH")
        or "/usr/local/Ascend/cann"
    )
    api = f"{ascend}/opp/vendors/custom_nn/op_api"
    try:
        src = Path(__file__).with_name("rotate_quant_binding.cc")
        load(
            name="rotate_baseline_ext",
            sources=[str(src)],
            extra_include_paths=[f"{ascend}/include", f"{api}/include"],
            extra_ldflags=[
                f"-L{ascend}/lib64",
                "-lascendcl",
                "-lnnopbase",
                "-lacl_op_compiler",
                f"-L{api}/lib",
                "-lcust_opapi",
                f"-Wl,-rpath,{api}/lib",
            ],
            extra_cflags=["-O2", "-std=c++17"],
            verbose=False,
            is_python_module=False,
        )
        return torch.ops.rotate_baseline.rotate_quant
    except (ImportError, OSError, RuntimeError) as e:
        print(
            f"[INFO] rotate_quant baseline off ({type(e).__name__}); "
            f"build it with: build.sh --pkg --soc=ascend910b --ops=rotate_quant"
        )
        return None


def bench_shape(n, b, dev, rotate_quant, npu_stream):
    """us per launch for every op that supports this (n, batch); missing where it does not."""
    ops = torch.ops.ascend_ops_nn
    x = pool(lambda: torch.randn(b, n, device=dev, dtype=torch.float16))
    y = pool(lambda: torch.empty(b, n, device=dev, dtype=torch.float16))
    out = {"copy": bench_us(lambda i: y[i % POOL].copy_(x[i % POOL]))}

    if n <= MAX_VECTOR_N:
        out["vec"] = bench_us(lambda i: ops.fast_hadamard(x[i % POOL], y[i % POOL]))
    if in_range(n, ONESIDED_RANGE):
        h = ops.fast_hadamard_onesided_operand(x[0])
        out["one"] = bench_us(
            lambda i: ops.fast_hadamard_onesided(x[i % POOL], h, y[i % POOL])
        )
    if in_range(n, TWOSIDED_RANGE):
        hl, hr = ops.fast_hadamard_twosided_operand(x[0])
        out["two"] = bench_us(
            lambda i: ops.fast_hadamard_twosided(x[i % POOL], hl, hr, y[i % POOL])
        )
    if in_range(n, DYNAMIC_QUANT_RANGE):
        dy = pool(lambda: torch.empty(b, n // 2, device=dev, dtype=torch.int8))
        ds = pool(lambda: torch.empty(b, device=dev, dtype=torch.float32))
        out["dyn"] = bench_us(
            lambda i: ops.fast_hadamard_dynamic_quant(
                x[i % POOL], 0, dy[i % POOL], ds[i % POOL]
            )
        )
    if rotate_quant is not None and in_range(n, ROTATE_QUANT_RANGE):
        rot = hadamard_matrix(n, dev)
        rq_y = pool(lambda: torch.empty(b, n, device=dev, dtype=torch.int8))
        rq_s = pool(lambda: torch.empty(b, device=dev, dtype=torch.float32))
        out["rotq"] = bench_us(
            lambda i: rotate_quant(
                x[i % POOL], rot, rq_y[i % POOL], rq_s[i % POOL], npu_stream
            )
        )
    return out


def main():
    torch.npu.set_device(0)  # physical NPU chosen via ASCEND_RT_VISIBLE_DEVICES
    dev = "npu:0"
    rotate_quant = load_rotate_quant()
    npu_stream = torch.npu.current_stream().npu_stream

    cols = ("copy", "vec", "one", "two", "dyn", "rotq")
    hdr = f"{'N':>6} {'batch':>8}" + "".join(f"{c + '_us':>9}" for c in cols)
    print(hdr)
    print("-" * len(hdr))

    for n in DIMS:
        for b in (SMALL_BATCH, max(1, LARGE_ELEMS // n)):
            r = bench_shape(n, b, dev, rotate_quant, npu_stream)
            torch.npu.empty_cache()
            cells = "".join(f"{r[c]:>9.2f}" if c in r else f"{'-':>9}" for c in cols)
            print(f"{n:>6} {b:>8}{cells}")


if __name__ == "__main__":
    main()
