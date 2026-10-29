#!/usr/bin/env python3
"""Launch quant_max exactly 20 times for msprof op_summary."""

import argparse

import torch
import torch_npu  # noqa: F401 - registers the NPU backend

from cann_ops_nn_custom.ops.quant.quant_max_v2 import quant_max


GROUPS_48 = [i * 171 for i in range(1, 48)] + [8192]
CASES = {
    "shared_dynamic_bf16": (None, None),
    "shared_static_bf16": ([0.125], None),
    "routed_dynamic_bf16": (None, GROUPS_48),
    "routed_static_bf16": ([0.125] * 48, GROUPS_48),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--rows", type=int, default=8192)
    parser.add_argument("--cols", type=int, default=2048)
    args = parser.parse_args()

    scales, boundaries = CASES[args.case]
    x = torch.randn((args.rows, args.cols), dtype=torch.float32).to(torch.bfloat16).npu()
    scale = None if scales is None else torch.tensor(scales, dtype=torch.float32).npu()
    groups = None if boundaries is None else torch.tensor(boundaries, dtype=torch.int64).npu()

    for _ in range(20):
        quant_max(x, scale, groups, round_mode="round", dst_type=34, dst_type_max=15.0)
    torch.npu.synchronize()
    print(f"case={args.case} calls=20", flush=True)


if __name__ == "__main__":
    main()
