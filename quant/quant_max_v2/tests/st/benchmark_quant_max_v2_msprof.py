#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Run a cache-controlled QuantMaxV2 workload under ``msprof op``.

Two protocols are supported:

``--protocol legacy`` (historical, kept for cross-batch comparability)
    Per measured call: flush L2 -> rewrite X (hot input) -> target.  Discard
    ``--warmup`` calls, then take hot median.  ``bound_stats.py --warmup 10``.

``--protocol new`` (B0 protocol, user-specified)
    1. matmul warmup: one (10240,10240)x(10240,10240) fp16 multiply for
       device/frequency ramp (both operands ND, no transpose; this operator has
       no weight input, the matmul is only the warm-up workload);
    2. flush L2 once (matmul + large reduce, same tensors as legacy);
    3. simulate real use: run the target once with the real input (untimed) so
       instruction cache / hardware state is enabled;
    4. measure 10 times, keep the best 5 (mean) -- plus the legacy median as a
       comparison column in bound_stats.
"""

import argparse

import torch
import torch_npu  # noqa: F401 - registers the NPU backend

try:
    from cann_ops_nn_custom.ops.quant.quant_max_v2 import quant_max
except RuntimeError:
    from cann_ops_nn.ops.quant.quant_max_v2 import quant_max

from benchmark_quant_max_v2 import CASES


DEFAULT_GROUPS = 48
DEFAULT_ROWS = 8192
DEFAULT_COLS = 2048
PRIME_MATMUL_SHAPE = 10240
NEW_PROTOCOL_MEASURED = 10
NEW_PROTOCOL_BEST = 5


def make_group_boundaries(rows, groups):
    """Return monotonic cumulative row ends, allowing empty groups."""
    # Preserve the established 8K/48 routed benchmark's exact partition.
    if rows == DEFAULT_ROWS and groups == DEFAULT_GROUPS:
        return [index * 171 for index in range(1, 48)] + [rows]
    return [((index + 1) * rows) // groups for index in range(groups)]


def allocate_l2_flush_tensors(device):
    """Match the established MHC benchmark's cache-thrashing workload."""
    return (
        torch.rand((10240, 10240), dtype=torch.float16, device=device),
        torch.rand((10240, 10240), dtype=torch.float16, device=device),
        torch.rand((96, 1024, 1024), dtype=torch.float16, device=device),
    )


@torch.no_grad()
def flush_l2(l2_tensors):
    mm1, mm2, reduce_input = l2_tensors
    torch.matmul(mm1, mm2)
    torch.max(reduce_input)
    torch.npu.synchronize()


@torch.no_grad()
def prime_matmul(l2_tensors):
    """Step 1: one 10240x10240 fp16 matmul as the device/frequency ramp."""
    mm1, mm2, _ = l2_tensors
    torch.matmul(mm1, mm2)
    torch.npu.synchronize()


@torch.no_grad()
def refresh_hot_input(x, zeros):
    """Write X immediately before the target so it is resident in L2."""
    hot_x = x + zeros
    torch.npu.synchronize()
    return hot_x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--dst-type", type=int, choices=(34, 35, 36), default=36)
    parser.add_argument(
        "--warmup",
        type=int,
        default=10,
        help="frequency/JIT/L2 warmup calls; excluded by bound_stats.py",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=20,
        help="measured target calls; use 20 for the standard bound stats",
    )
    parser.add_argument("--seed", type=int, default=20261031)
    parser.add_argument(
        "--protocol",
        choices=("legacy", "new"),
        default="legacy",
        help="legacy: per-call flush + 10 warmup + 20 measured (median). "
        "new: matmul ramp -> flush once -> one untimed target -> 10 measured (best 5)",
    )
    args = parser.parse_args()

    if args.warmup < 0 or args.repeat <= 0:
        parser.error("warmup must be >= 0 and repeat must be > 0")
    if args.repeat < 10:
        parser.error("repeat must be >= 10 for meaningful statistics")

    shape, dtype, scales, boundaries = CASES[args.case]
    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(str(device))
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    x = (torch.randn(shape, generator=generator) * 2).to(dtype).to(device)
    zeros = torch.zeros_like(x)

    scale = (
        None
        if scales is None
        else torch.tensor(scales, dtype=torch.float32, device=device)
    )
    groups = (
        None
        if boundaries is None
        else torch.tensor(boundaries, dtype=torch.int64, device=device)
    )

    l2_tensors = allocate_l2_flush_tensors(device)
    torch.npu.synchronize()
    print(
        f"CONFIG case={args.case} device={device} shape={list(shape)} "
        f"dtype={dtype} dst_type={args.dst_type} protocol={args.protocol} "
        f"warmup={args.warmup} measured={args.repeat} seed={args.seed}",
        flush=True,
    )

    def run_target(hot_x, target_scale, target_groups):
        return quant_max(
            hot_x,
            target_scale,
            target_groups,
            round_mode="round" if args.dst_type == 34 else "rint",
            dst_type=args.dst_type,
            dst_type_max=15.0,
        )

    if args.protocol == "new":
        # Step 1: (10240,10240) x (10240,10240) fp16 matmul -- device/frequency
        # ramp. Both operands are ND and not transposed; this operator has no
        # weight input, so the matmul is purely the warm-up workload.
        prime_matmul(l2_tensors)
        print(
            f"STEP1_MM_WARMUP shape={PRIME_MATMUL_SHAPE}x{PRIME_MATMUL_SHAPE} dtype=fp16 "
            "layout=ND transpose=no",
            flush=True,
        )
        # Step 2: clear L2 once.
        flush_l2(l2_tensors)
        print("STEP2_L2_FLUSH done", flush=True)
        # Step 3: simulate real use -- one untimed target call with the real
        # input so the instruction cache / hardware state is enabled.
        hot_x = refresh_hot_input(x, zeros)
        outputs = run_target(hot_x, scale, groups)
        torch.npu.synchronize()
        del outputs, hot_x
        print("STEP3_TARGET_PRIME untimed target call done", flush=True)
        # Step 4: 10 measured calls; bound_stats keeps the best 5 by duration.
        for iteration in range(NEW_PROTOCOL_MEASURED):
            hot_x = refresh_hot_input(x, zeros)
            outputs = run_target(hot_x, scale, groups)
            torch.npu.synchronize()
            del outputs, hot_x
            print(
                f"PROFILE_ITER {iteration + 1}/{NEW_PROTOCOL_MEASURED}", flush=True
            )
        print(
            f"PROFILE_COMPLETE case={args.case} calls={NEW_PROTOCOL_MEASURED} "
            f"protocol=new best_kept={NEW_PROTOCOL_BEST}",
            flush=True,
        )
    else:
        print(
            "L2_MODEL: flush large tensors, then refresh x so target input is hot.",
            flush=True,
        )
        print(
            "FREQUENCY_WARMUP: repeated target work is intended to raise frequency to a steady state; "
            "hardware frequency is not explicitly locked or sampled.",
            flush=True,
        )

        for iteration in range(args.warmup):
            flush_l2(l2_tensors)
            hot_x = refresh_hot_input(x, zeros)
            outputs = run_target(hot_x, scale, groups)
            torch.npu.synchronize()
            del outputs, hot_x
            print(f"WARMUP_ITER {iteration + 1}/{args.warmup}", flush=True)

        print("WARMUP_COMPLETE measured phase starts", flush=True)
        for iteration in range(args.repeat):
            flush_l2(l2_tensors)
            hot_x = refresh_hot_input(x, zeros)
            outputs = run_target(hot_x, scale, groups)
            torch.npu.synchronize()
            del outputs, hot_x
            print(f"PROFILE_ITER {iteration + 1}/{args.repeat}", flush=True)

        print(
            f"PROFILE_COMPLETE case={args.case} calls={args.repeat} warmup_calls={args.warmup}",
            flush=True,
        )
    del l2_tensors, x, zeros, scale, groups
    torch.npu.empty_cache()


if __name__ == "__main__":
    main()
