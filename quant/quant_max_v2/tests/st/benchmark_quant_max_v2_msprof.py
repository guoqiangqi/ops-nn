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

Each process issues warmup calls first, then the measured calls.  Both phases
flush L2 and rewrite the input immediately before QuantMaxV2 so that X is the
hot/cached input while unrelated data has been evicted.  The summarizer must
discard the first ``--warmup`` operator rows before taking fastest-K timing.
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
        f"dtype={dtype} dst_type={args.dst_type} "
        f"warmup={args.warmup} measured={args.repeat} seed={args.seed}",
        flush=True,
    )
    print(
        "L2_MODEL: flush large tensors, then refresh x so target input is hot.",
        flush=True,
    )
    print(
        "FREQUENCY_WARMUP: repeated target work is intended to raise frequency to a steady state; "
        "hardware frequency is not explicitly locked or sampled.",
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
