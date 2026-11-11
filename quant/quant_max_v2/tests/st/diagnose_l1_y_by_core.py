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
"""Compare dynamic BF16 HiFloat8 output with CPU golden by AIV row segment."""

import argparse
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401

try:
    from cann_ops_nn_custom.ops.quant.quant_max_v2 import quant_max
except RuntimeError:
    # Source-tree runs register once through the canonical package scan.
    from cann_ops_nn.ops.quant.quant_max_v2 import quant_max

from accuracy_quant_max_v2 import cpu_golden


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=1024)
    parser.add_argument("--cols", type=int, default=2048)
    parser.add_argument("--cores", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    generator = torch.Generator().manual_seed(20261015)
    x_cpu = (torch.randn((args.rows, args.cols), generator=generator) * 2).to(
        torch.bfloat16
    )
    x_cpu[0] = 0
    prequant_cpu, amax_cpu, y_scale_cpu = cpu_golden(x_cpu, None, None, 15.0)
    fused_y, fused_y_scale, fused_amax = quant_max(
        x_cpu.npu(),
        None,
        None,
        round_mode="round",
        dst_type=34,
        dst_type_max=15.0,
    )
    torch.npu.synchronize()
    fused_bits = fused_y.cpu().numpy()
    fused_amax_cpu = fused_amax.cpu()
    fused_scale_cpu = fused_y_scale.cpu()

    import numpy as np
    from en_dtypes import hifloat8

    golden_bits = (
        prequant_cpu.numpy().astype(np.float32).astype(hifloat8).view(np.uint8)
    )
    per_core = []
    for core in range(args.cores):
        start = core * args.rows // args.cores
        end = (core + 1) * args.rows // args.cores
        actual = fused_bits[start:end]
        expected = golden_bits[start:end]
        per_core.append(
            {
                "core": core,
                "rows": [start, end],
                "equal_rate": float(np.mean(actual == expected)),
                "fused_first_16": actual.reshape(-1)[:16].tolist(),
                "golden_first_16": expected.reshape(-1)[:16].tolist(),
            }
        )

    result = {
        "shape": [args.rows, args.cols],
        "cores": args.cores,
        "amax_fused": fused_amax_cpu.float().tolist(),
        "amax_cpu": amax_cpu.float().tolist(),
        "y_scale_fused": fused_scale_cpu.tolist(),
        "y_scale_cpu": y_scale_cpu.tolist(),
        "overall_equal_rate": float(np.mean(fused_bits == golden_bits)),
        "per_core": per_core,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "overall_equal_rate": result["overall_equal_rate"],
                "per_core_equal_rate": [
                    round(item["equal_rate"], 6) for item in per_core
                ],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
