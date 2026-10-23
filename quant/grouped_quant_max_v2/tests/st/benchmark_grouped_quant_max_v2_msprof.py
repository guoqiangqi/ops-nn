#!/usr/bin/env python3
"""Launch GroupedQuantMaxV2 exactly 20 times for msprof op_summary."""

import argparse

import torch
import torch_npu  # noqa: F401 - registers the NPU backend

from cann_ops_nn_custom.ops.quant.grouped_quant_max_v2 import grouped_quant_max_v2


GROUPS_48 = [i * 171 for i in range(1, 48)] + [8192]
CASES = {
    "shared_dynamic_bf16": (None, None, True),
    "shared_static_amax_bf16": ([0.125], None, True),
    "shared_static_no_amax_bf16": ([0.125], None, False),
    "routed_dynamic_bf16": (None, GROUPS_48, True),
    "routed_static_amax_bf16": ([0.125] * 48, GROUPS_48, True),
    "routed_static_no_amax_bf16": ([0.125] * 48, GROUPS_48, False),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--rows", type=int, default=8192)
    parser.add_argument("--cols", type=int, default=2048)
    args = parser.parse_args()

    scales, boundaries, output_amax = CASES[args.case]
    x = torch.randn((args.rows, args.cols), dtype=torch.float32).to(torch.bfloat16).npu()
    scale = None if scales is None else torch.tensor(scales, dtype=torch.float32).npu()
    groups = None if boundaries is None else torch.tensor(boundaries, dtype=torch.int64).npu()

    for _ in range(20):
        grouped_quant_max_v2(x, scale, groups, output_amax=output_amax,
                             round_mode="round", dst_type=34, dst_type_max=15.0)
    torch.npu.synchronize()
    print(f"case={args.case} calls=20", flush=True)


if __name__ == "__main__":
    main()
