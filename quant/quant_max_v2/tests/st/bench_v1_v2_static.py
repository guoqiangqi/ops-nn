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
"""Static-mode performance comparison: GroupedQuantMax (V1) vs quant_max (V2).

Both operators implement y = Cast(x * scale[g]) with an amax output, so the
same tensors feed both. Event timing: warmup 3 + 20 measured calls, best-10
mean. --verify additionally checks y/amax equality (expected bit-exact).
"""

import argparse
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from cann_ops_nn_custom.ops.quant.grouped_quant_max import grouped_quant_max_v1

try:
    from cann_ops_nn_custom.ops.quant.quant_max_v2 import quant_max
except RuntimeError:
    from cann_ops_nn.ops.quant.quant_max_v2 import quant_max


BIG = (8192, 2048)


def _cumsum_groups(total_rows, g):
    step = total_rows // g
    return [step * (i + 1) if i < g - 1 else total_rows for i in range(g)]


CASES = {
    "g1": (
        [8192],
        [0.125],
    ),  # V1 aclnn rejects null groupList; explicit single group is equivalent
    "g48": (_cumsum_groups(8192, 48), [0.125] * 48),
    "g384": (_cumsum_groups(8192, 384), [0.125] * 384),
}


def make_event():
    try:
        return torch.npu.Event(enable_timing=True)
    except AttributeError:
        return torch.cuda.Event(enable_timing=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--impl", choices=("v1", "v2"), required=True)
    parser.add_argument("--dst-type", type=int, choices=(34, 35, 36), default=36)
    parser.add_argument("--calls", type=int, default=20)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    boundaries, scales = CASES[args.case]
    torch.manual_seed(20261029)
    x = torch.randn(BIG, dtype=torch.float32).to(torch.bfloat16).npu()
    scale = torch.tensor(scales, dtype=torch.float32).npu()
    groups = (
        None
        if boundaries is None
        else torch.tensor(boundaries, dtype=torch.int64).npu()
    )

    def call():
        if args.impl == "v1":
            return grouped_quant_max_v1(
                x, scale, groups, round_mode="rint", dst_type=args.dst_type
            )
        return quant_max(
            x,
            scale,
            groups,
            round_mode="rint",
            dst_type=args.dst_type,
            dst_type_max=15.0,
        )

    call()
    torch.npu.synchronize()

    if args.verify:
        y1, a1 = grouped_quant_max_v1(
            x, scale, groups, round_mode="rint", dst_type=args.dst_type
        )
        y2, ys2, a2 = quant_max(
            x,
            scale,
            groups,
            round_mode="rint",
            dst_type=args.dst_type,
            dst_type_max=15.0,
        )
        torch.npu.synchronize()
        same_y = bool(torch.equal(y1.view(torch.uint8), y2.view(torch.uint8)))
        same_amax = bool(torch.allclose(a1.float(), a2.float(), rtol=0, atol=0))
        print(
            json.dumps({"verify": {"y_bit_equal": same_y, "amax_equal": same_amax}}),
            flush=True,
        )

    for _ in range(3):
        call()
    torch.npu.synchronize()
    timings = []
    for _ in range(args.calls):
        start, end = make_event(), make_event()
        start.record()
        call()
        end.record()
        torch.npu.synchronize()
        timings.append(start.elapsed_time(end))
    timings_ms = sorted(timings)
    best10 = timings_ms[:10]
    summary = {
        "case": args.case,
        "impl": args.impl,
        "dst_type": args.dst_type,
        "shape": list(BIG),
        "dtype": "torch.bfloat16",
        "groups": 1 if boundaries is None else len(boundaries),
        "mode": "static",
        "best10_mean_ms": sum(best10) / len(best10),
        "min_ms": timings_ms[0],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(summary, ensure_ascii=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
