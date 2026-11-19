# Copyright (c) 2026 CANN Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Small, standalone NPU event benchmark. No training framework is imported."""

import argparse
import importlib
import json
import os
import statistics
import torch
import torch_npu


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=128)
    parser.add_argument("--columns", type=int, default=155648)
    parser.add_argument("--repeat", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    package = os.environ.get("CE_TORCH_PACKAGE", "cann_ops_nn")
    f = importlib.import_module(f"{package}.ops.loss.cross_entropy_loss_v2")
    b = importlib.import_module(f"{package}.ops.loss.cross_entropy_loss_grad_v2")
    torch.manual_seed(42)
    x = torch.randn(args.rows, args.columns, dtype=torch.bfloat16, device="npu")
    target = torch.randint(args.columns, (args.rows,), device="npu")
    loss, lse = f.cross_entropy_loss_v2(x, target)
    grad = torch.ones_like(loss)
    dx = torch.empty_like(x)

    def measure(fn):
        for _ in range(args.warmup):
            fn()
        torch.npu.synchronize()
        samples = []
        for _ in range(args.repeat):
            start, end = (
                torch.npu.Event(enable_timing=True),
                torch.npu.Event(enable_timing=True),
            )
            start.record()
            fn()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) * 1000)
        return {
            "median_us": statistics.median(samples),
            "min_us": min(samples),
            "samples_us": samples,
        }

    result = {
        "shape": [args.rows, args.columns],
        "seed": 42,
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
    }
    result["v2_forward_out"] = measure(
        lambda: f.cross_entropy_loss_v2_out(x, target, loss, lse)
    )
    result["v2_backward_out"] = measure(
        lambda: b.cross_entropy_loss_grad_v2_out(x, target, grad, lse, dx)
    )
    result["original_forward"] = measure(
        lambda: torch_npu.npu_cross_entropy_loss(x, target, reduction="none")
    )
    native, *_ = torch_npu.npu_cross_entropy_loss(x, target, reduction="none")
    result["loss_bitwise_equal"] = torch.equal(
        loss.cpu().view(torch.int32), native.float().cpu().view(torch.int32)
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
