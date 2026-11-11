#!/usr/bin/env python3
"""Launch quant_max exactly 20 times inside one process for msprof op_summary."""

import argparse

import torch
import torch_npu  # noqa: F401

try:
    from cann_ops_nn_custom.ops.quant.grouped_quant_max_v2 import quant_max
except RuntimeError:
    from cann_ops_nn.ops.quant.grouped_quant_max_v2 import quant_max

from benchmark_grouped_quant_max_v2 import CASES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--dst-type", type=int, choices=(34, 35, 36), default=36)
    parser.add_argument("--calls", type=int, default=20)
    args = parser.parse_args()

    shape, dtype, scales, boundaries = CASES[args.case]
    x = torch.randn(shape, dtype=torch.float32).to(dtype).npu()
    scale = None if scales is None else torch.tensor(scales, dtype=torch.float32).npu()
    groups = None if boundaries is None else torch.tensor(boundaries, dtype=torch.int64).npu()

    for _ in range(args.calls):
        quant_max(x, scale, groups,
                  round_mode="round" if args.dst_type == 34 else "rint",
                  dst_type=args.dst_type, dst_type_max=15.0)
    torch.npu.synchronize()
    print(f"case={args.case} dst_type={args.dst_type} calls={args.calls}", flush=True)


if __name__ == "__main__":
    main()
