#!/usr/bin/env python3
"""Event-timing benchmark for GroupedQuantMaxV2 (quant_max).

Case matrix follows the P0-3 prescription: dtype x group-count x shape x mode.
20 measured calls per process; the summary averages the fastest 10. Event times
include ACLNN/Python scheduling, so they are trend data only - kernel-level
acceptance numbers come from the msprof flow in the README.
"""

import argparse
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401 - registers the NPU backend

try:
    from cann_ops_nn_custom.ops.quant.grouped_quant_max_v2 import quant_max
except RuntimeError:
    # Source-tree runs register once through the canonical package scan.
    from cann_ops_nn.ops.quant.grouped_quant_max_v2 import quant_max


BIG = (8192, 2048)
SMALL = (96, 256)
XL = (32768, 2048)


def _cumsum_groups(total_rows, g):
    step = total_rows // g
    return [step * (i + 1) if i < g - 1 else total_rows for i in range(g)]


GROUPS_48 = _cumsum_groups(8192, 48)          # ~171 rows per group (historic case)
GROUPS_96 = _cumsum_groups(8192, 96)
GROUPS_128 = _cumsum_groups(8192, 128)
GROUPS_256 = _cumsum_groups(8192, 256)
GROUPS_384 = _cumsum_groups(8192, 384)
GROUPS_384_SMALL = _cumsum_groups(96, 384)
GROUPS_48_XL = _cumsum_groups(32768, 48)

# name -> (shape, dtype, scales, boundaries); None scales = dynamic mode.
CASES = {
    # --- historic names (kept) ---
    "shared_dynamic_bf16": (BIG, torch.bfloat16, None, None),
    "shared_static_bf16": (BIG, torch.bfloat16, [0.125], None),
    "routed_dynamic_bf16": (BIG, torch.bfloat16, None, GROUPS_48),
    "routed_static_bf16": (BIG, torch.bfloat16, [0.125] * 48, GROUPS_48),
    # --- P0-2 / P1-1 static curve over G ---
    "static_bf16_g96": (BIG, torch.bfloat16, [0.125] * 96, GROUPS_96),
    "static_bf16_g128": (BIG, torch.bfloat16, [0.125] * 128, GROUPS_128),
    "static_bf16_g256": (BIG, torch.bfloat16, [0.125] * 256, GROUPS_256),
    "static_bf16_g384": (BIG, torch.bfloat16, [0.125] * 384, GROUPS_384),
    "dynamic_bf16_g384": (BIG, torch.bfloat16, None, GROUPS_384),
    # --- P1-3 dtype comparison (static) ---
    "static_fp16_g1": (BIG, torch.float16, [0.125], None),
    "static_fp32_g1": (BIG, torch.float32, [0.125], None),
    "static_fp16_g384": (BIG, torch.float16, [0.125] * 384, GROUPS_384),
    "static_fp32_g384": (BIG, torch.float32, [0.125] * 384, GROUPS_384),
    # --- P0-1 deadlock region: dynamic fp16/fp32 large shapes hang on HEAD;
    #     only the small-shape variants are runnable. ---
    "dynamic_fp16_small_g384": (SMALL, torch.float16, None, GROUPS_384_SMALL),
    "dynamic_fp32_small_g384": (SMALL, torch.float32, None, GROUPS_384_SMALL),
    # --- P1-1(b) merge-dominated small shape ---
    "static_bf16_small_g384": (SMALL, torch.bfloat16, [0.125] * 384, GROUPS_384_SMALL),
    "dynamic_bf16_small_g384": (SMALL, torch.bfloat16, None, GROUPS_384_SMALL),
    # --- L2-overflow ratio (x = 128 MiB) ---
    "dynamic_bf16_xl_g48": (XL, torch.bfloat16, None, GROUPS_48_XL),
    "static_bf16_xl_g48": (XL, torch.bfloat16, [0.125] * 48, GROUPS_48_XL),
    # --- P0-1 unlock region (ran with a shell timeout before the fix) ---
    "dynamic_fp16_g1": (BIG, torch.float16, None, None),
    "dynamic_fp16_g48": (BIG, torch.float16, None, GROUPS_48),
    "dynamic_fp16_g384": (BIG, torch.float16, None, GROUPS_384),
    "dynamic_fp32_g1": (BIG, torch.float32, None, None),
    "dynamic_fp32_g384": (BIG, torch.float32, None, GROUPS_384),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--implementation", choices=("fused", "small_ops"), default="fused")
    parser.add_argument("--dst-type", type=int, choices=(34, 35, 36), default=36)
    parser.add_argument("--calls", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    shape, dtype, scales, boundaries = CASES[args.case]
    x = torch.randn(shape, dtype=torch.float32).to(dtype).npu()
    scale = None if scales is None else torch.tensor(scales, dtype=torch.float32).npu()
    groups = None if boundaries is None else torch.tensor(boundaries, dtype=torch.int64).npu()

    def fused():
        return quant_max(x, scale, groups,
                         round_mode="round" if args.dst_type == 34 else "rint",
                         dst_type=args.dst_type, dst_type_max=15.0)

    def small_ops():
        result = []
        maxima = []
        starts = [0] + ([] if boundaries is None else boundaries[:-1])
        ends = [shape[0]] if boundaries is None else boundaries
        for g, (start, end) in enumerate(zip(starts, ends)):
            part = x[start:end].float()
            amax = part.abs().amax() if scale is None else None
            q = scale[g] if scale is not None else 15.0 / torch.clamp_min(amax, 1e-30)
            result.append((part * q).to(torch.float8_e4m3fn))
            if amax is not None:
                maxima.append(amax.to(dtype))
        y = torch.cat(result, dim=0)
        return y, (torch.stack(maxima) if maxima else None), None

    call = fused if args.implementation == "fused" else small_ops

    for _ in range(3):  # warmup, not measured
        call()
    torch.npu.synchronize()

    def make_event():
        try:
            return torch.npu.Event(enable_timing=True)
        except AttributeError:
            return torch.cuda.Event(enable_timing=True)

    events = []
    for _ in range(args.calls):
        start = make_event()
        end = make_event()
        start.record()
        call()
        end.record()
        torch.npu.synchronize()
        events.append(start.elapsed_time(end))  # ms

    events_ms = sorted(events)
    fastest10 = events_ms[:10]
    summary = {
        "case": args.case,
        "implementation": args.implementation,
        "dst_type": args.dst_type,
        "shape": list(shape),
        "dtype": str(dtype),
        "grouped": boundaries is not None,
        "groups": 1 if boundaries is None else len(boundaries),
        "mode": "static" if scale is not None else "dynamic",
        "calls": args.calls,
        "mean_ms": sum(events_ms) / len(events_ms),
        "best10_mean_ms": sum(fastest10) / len(fastest10),
        "min_ms": events_ms[0],
        "max_ms": events_ms[-1],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(summary, ensure_ascii=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
