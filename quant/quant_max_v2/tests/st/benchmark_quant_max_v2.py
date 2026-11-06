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
"""Event-timing benchmark for QuantMaxV2 (quant_max) with L2 control.

Each measured call is preceded by an L2 flush and a hot-input refresh so the
target kernel sees a cold L2 (for unrelated data) with X freshly resident.
Warmup calls raise frequency to steady state and are not measured. Event times
include ACLNN/Python scheduling, so they are trend data only - kernel-level
acceptance numbers come from the msprof flow.
"""

import argparse
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401 - registers the NPU backend

try:
    from cann_ops_nn_custom.ops.quant.quant_max_v2 import quant_max
except RuntimeError:
    # Source-tree runs register once through the canonical package scan.
    from cann_ops_nn.ops.quant.quant_max_v2 import quant_max


BIG = (8192, 2048)
SMALL = (96, 256)
XL = (32768, 2048)


def _cumsum_groups(total_rows, g):
    step = total_rows // g
    return [step * (i + 1) if i < g - 1 else total_rows for i in range(g)]


GROUPS_48 = _cumsum_groups(8192, 48)
GROUPS_64 = _cumsum_groups(8192, 64)
GROUPS_96 = _cumsum_groups(8192, 96)
GROUPS_128 = _cumsum_groups(8192, 128)
GROUPS_256 = _cumsum_groups(8192, 256)
GROUPS_384 = _cumsum_groups(8192, 384)
GROUPS_4 = _cumsum_groups(8192, 4)
GROUPS_384_SMALL = _cumsum_groups(96, 384)
GROUPS_48_XL = _cumsum_groups(32768, 48)

# name -> (shape, dtype, scales, boundaries); None scales = dynamic mode.
CASES = {
    "shared_dynamic_bf16": (BIG, torch.bfloat16, None, None),
    "shared_static_bf16": (BIG, torch.bfloat16, [0.125], None),
    "routed_dynamic_bf16": (BIG, torch.bfloat16, None, GROUPS_48),
    "routed_static_bf16": (BIG, torch.bfloat16, [0.125] * 48, GROUPS_48),
    "static_bf16_g64": (BIG, torch.bfloat16, [0.125] * 64, GROUPS_64),
    "static_bf16_g96": (BIG, torch.bfloat16, [0.125] * 96, GROUPS_96),
    "static_bf16_g128": (BIG, torch.bfloat16, [0.125] * 128, GROUPS_128),
    "static_bf16_g256": (BIG, torch.bfloat16, [0.125] * 256, GROUPS_256),
    "static_bf16_g384": (BIG, torch.bfloat16, [0.125] * 384, GROUPS_384),
    "dynamic_bf16_g384": (BIG, torch.bfloat16, None, GROUPS_384),
    "static_fp16_g1": (BIG, torch.float16, [0.125], None),
    "static_fp32_g1": (BIG, torch.float32, [0.125], None),
    "static_fp16_g384": (BIG, torch.float16, [0.125] * 384, GROUPS_384),
    "static_fp32_g384": (BIG, torch.float32, [0.125] * 384, GROUPS_384),
    "dynamic_fp16_small_g384": (SMALL, torch.float16, None, GROUPS_384_SMALL),
    "dynamic_fp32_small_g384": (SMALL, torch.float32, None, GROUPS_384_SMALL),
    "static_bf16_small_g384": (SMALL, torch.bfloat16, [0.125] * 384, GROUPS_384_SMALL),
    "dynamic_bf16_small_g384": (SMALL, torch.bfloat16, None, GROUPS_384_SMALL),
    "dynamic_bf16_xl_g48": (XL, torch.bfloat16, None, GROUPS_48_XL),
    "static_bf16_xl_g48": (XL, torch.bfloat16, [0.125] * 48, GROUPS_48_XL),
    "dynamic_fp16_g1": (BIG, torch.float16, None, None),
    "dynamic_fp16_g48": (BIG, torch.float16, None, GROUPS_48),
    "dynamic_fp16_g384": (BIG, torch.float16, None, GROUPS_384),
    "dynamic_fp32_g1": (BIG, torch.float32, None, None),
    "dynamic_fp32_g384": (BIG, torch.float32, None, GROUPS_384),
    "dynamic_bf16_g4": (BIG, torch.bfloat16, None, GROUPS_4),
}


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
    hot_x = x + zeros
    torch.npu.synchronize()
    return hot_x


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument(
        "--implementation", choices=("fused", "small_ops"), default="fused"
    )
    parser.add_argument("--dst-type", type=int, choices=(34, 35, 36), default=36)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--calls", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    shape, dtype, scales, boundaries = CASES[args.case]
    x = torch.randn(shape, dtype=torch.float32).to(dtype).npu()
    zeros = torch.zeros_like(x)
    scale = None if scales is None else torch.tensor(scales, dtype=torch.float32).npu()
    groups = (
        None
        if boundaries is None
        else torch.tensor(boundaries, dtype=torch.int64).npu()
    )

    def fused(hot_x):
        return quant_max(
            hot_x,
            scale,
            groups,
            round_mode="round" if args.dst_type == 34 else "rint",
            dst_type=args.dst_type,
            dst_type_max=15.0,
        )

    def small_ops(hot_x):
        result = []
        maxima = []
        starts = [0] + ([] if boundaries is None else boundaries[:-1])
        ends = [shape[0]] if boundaries is None else boundaries
        for g, (start, end) in enumerate(zip(starts, ends)):
            part = hot_x[start:end].float()
            amax = part.abs().amax() if scale is None else None
            q = scale[g] if scale is not None else 15.0 / torch.clamp_min(amax, 1e-30)
            result.append((part * q).to(torch.float8_e4m3fn))
            if amax is not None:
                maxima.append(amax.to(dtype))
        y = torch.cat(result, dim=0)
        return y, (torch.stack(maxima) if maxima else None), None

    call = fused if args.implementation == "fused" else small_ops

    l2_tensors = allocate_l2_flush_tensors(x.device)

    # Warmup: raise frequency, warm JIT paths, establish the L2 flush cycle.
    for _ in range(args.warmup):
        flush_l2(l2_tensors)
        hot_x = refresh_hot_input(x, zeros)
        call(hot_x)
        del hot_x
    torch.npu.synchronize()

    def make_event():
        try:
            return torch.npu.Event(enable_timing=True)
        except AttributeError:
            return torch.cuda.Event(enable_timing=True)

    events = []
    for _ in range(args.calls):
        flush_l2(l2_tensors)
        hot_x = refresh_hot_input(x, zeros)
        start = make_event()
        end = make_event()
        start.record()
        result = call(hot_x)
        end.record()
        torch.npu.synchronize()
        elapsed_ms = (
            start.synchronize_torch() if hasattr(start, "synchronize_torch") else None
        )
        if elapsed_ms is None:
            # torch_npu Event: use elapsed_time
            try:
                elapsed_ms = start.elapsed_time(end)
            except Exception:
                elapsed_ms = float("nan")
        events.append({"start_ms": elapsed_ms, "result_shape": str(result[0].shape)})
        del hot_x, result

    times = sorted(e["start_ms"] for e in events)
    best10 = times[: min(10, len(times))]
    summary = {
        "case": args.case,
        "implementation": args.implementation,
        "dst_type": args.dst_type,
        "shape": list(shape),
        "dtype": str(dtype),
        "grouped": boundaries is not None,
        "groups": len(boundaries) if boundaries else 1,
        "mode": "dynamic" if scales is None else "static",
        "l2_controlled": True,
        "warmup": args.warmup,
        "calls": args.calls,
        "mean_ms": sum(times) / len(times),
        "best10_mean_ms": sum(best10) / len(best10),
        "min_ms": min(times),
        "max_ms": max(times),
    }
    with open(args.output, "a") as f:
        f.write(json.dumps(summary) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
