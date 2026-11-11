#!/usr/bin/env python3
"""One msprof run executes precisely 20 measured operator calls."""

import argparse
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from cann_ops_nn_custom.ops.quant.grouped_quant_max_v2 import grouped_quant_max_v2


CASES = {
    "shared_dynamic_bf16": ((8192, 2048), torch.bfloat16, None, None, True),
    "shared_static_amax_bf16": ((8192, 2048), torch.bfloat16, [0.125], None, True),
    "shared_static_no_amax_bf16": ((8192, 2048), torch.bfloat16, [0.125], None, False),
    "routed_dynamic_bf16": ((8192, 2048), torch.bfloat16, None, [i * 171 for i in range(1, 48)] + [8192], True),
    "routed_static_amax_bf16": ((8192, 2048), torch.bfloat16, [0.125] * 48, [i * 171 for i in range(1, 48)] + [8192], True),
    "routed_static_no_amax_bf16": ((8192, 2048), torch.bfloat16, [0.125] * 48, [i * 171 for i in range(1, 48)] + [8192], False),
    "routed_static_bf16": ((8192, 2048), torch.bfloat16, [0.125] * 48, [i * 171 for i in range(1, 48)] + [8192], False),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--implementation", choices=("fused", "small_ops"), default="fused")
    parser.add_argument("--dst-type", type=int, choices=(34, 36), default=36)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.dst_type == 34 and args.implementation == "small_ops":
        parser.error("HIFLOAT8 small-op cast is unavailable through native PyTorch")
    shape, dtype, scales, boundaries, output_amax = CASES[args.case]
    x = torch.randn(shape, dtype=torch.float32).to(dtype).npu()
    scale = None if scales is None else torch.tensor(scales, dtype=torch.float32).npu()
    groups = None if boundaries is None else torch.tensor(boundaries, dtype=torch.int64).npu()

    def fused():
        return grouped_quant_max_v2(x, scale, groups, output_amax=output_amax,
                                    round_mode="round" if args.dst_type == 34 else "rint",
                                    dst_type=args.dst_type, dst_type_max=15.0)

    def small_ops():
        result = []
        maxima = []
        starts = [0] + ([] if boundaries is None else boundaries[:-1])
        ends = [shape[0]] if boundaries is None else boundaries
        for g, (start, end) in enumerate(zip(starts, ends)):
            part = x[start:end].float()
            amax = part.abs().amax() if scale is None or output_amax else None
            q = scale[g] if scale is not None else 15.0 / torch.clamp_min(amax, 1e-30)
            result.append((part * q).to(torch.float8_e4m3fn))
            if output_amax:
                maxima.append(amax.to(dtype))
        y = torch.cat(result, dim=0)
        return y, torch.stack(maxima) if output_amax else None

    call = fused if args.implementation == "fused" else small_ops

    # Keep exactly 20 invocations inside msprof, including the first JIT load.
    starts = [torch.npu.Event(enable_timing=True) for _ in range(20)]
    ends = [torch.npu.Event(enable_timing=True) for _ in range(20)]
    for i in range(20):
        starts[i].record()
        call()
        ends[i].record()
    torch.npu.synchronize()
    durations_us = [a.elapsed_time(b) * 1000.0 for a, b in zip(starts, ends)]
    best10 = sorted(durations_us)[:10]
    result = {"case": args.case, "implementation": args.implementation,
              "shape": shape, "dtype": str(dtype), "dst_type": args.dst_type,
              "calls": 20, "best10_mean_us_event": sum(best10) / 10,
              "durations_us_event": durations_us,
              "note": "Event times include ACLNN/Python scheduling; extract kernel durations from msprof CSV separately."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
