#!/usr/bin/env python3
"""Run a cache-controlled QuantMaxV2 workload under ``msprof op``.

Each process issues warmup calls first, then the measured calls.  Both phases
flush L2 and rewrite the input immediately before QuantMaxV2 so that X is the
hot/cached input while unrelated data has been evicted.  The summarizer must
discard the first ``--warmup`` operator rows before taking fastest-K timing.
"""

import argparse

import torch
import torch_npu  # noqa: F401 - registers the NPU backend

from cann_ops_nn_custom.ops.quant.quant_max_v2 import quant_max


DEFAULT_GROUPS = 48
DEFAULT_ROWS = 8192
DEFAULT_COLS = 2048
CASES = (
    "shared_dynamic_bf16",
    "shared_static_bf16",
    "routed_dynamic_bf16",
    "routed_static_bf16",
)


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
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    parser.add_argument("--cols", type=int, default=DEFAULT_COLS)
    parser.add_argument("--groups", type=int, default=DEFAULT_GROUPS)
    parser.add_argument("--warmup", type=int, default=10,
                        help="frequency/JIT warmup calls; excluded by summarize_msprof.py")
    parser.add_argument("--repeat", type=int, default=20,
                        help="measured target calls; use 20 for the standard fastest-10 metric")
    parser.add_argument("--seed", type=int, default=20261031)
    args = parser.parse_args()

    if args.rows <= 0 or args.cols <= 0 or args.groups <= 0:
        parser.error("rows, cols, and groups must be positive")
    if args.warmup < 0 or args.repeat <= 0:
        parser.error("warmup must be >= 0 and repeat must be > 0")
    if args.repeat < 10:
        parser.error("repeat must be >= 10 for the fastest-10 metric")
    if not args.case.startswith("routed_") and args.groups != DEFAULT_GROUPS:
        parser.error("--groups is only used by routed cases")

    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(str(device))
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    x = (torch.randn((args.rows, args.cols), generator=generator) * 2).to(torch.bfloat16).to(device)
    zeros = torch.zeros_like(x)

    is_dynamic = args.case.endswith("dynamic_bf16")
    is_grouped = args.case.startswith("routed_")
    if is_grouped:
        boundaries = make_group_boundaries(args.rows, args.groups)
        group_list = torch.tensor(boundaries, dtype=torch.int64, device=device)
        scale_values = None if is_dynamic else [0.125] * args.groups
    else:
        group_list = None
        scale_values = None if is_dynamic else [0.125]
    scale = None if scale_values is None else torch.tensor(scale_values, dtype=torch.float32, device=device)

    l2_tensors = allocate_l2_flush_tensors(device)
    torch.npu.synchronize()
    print(
        f"CONFIG case={args.case} device={device} shape=[{args.rows},{args.cols}] "
        f"groups={args.groups if is_grouped else 1} dtype=bf16 dst_type=34 "
        f"warmup={args.warmup} measured={args.repeat} seed={args.seed}",
        flush=True,
    )
    print("L2_MODEL: flush large tensors, then refresh x so target input is hot.", flush=True)
    print("FREQUENCY_WARMUP: repeated target work is intended to raise frequency to a steady state; "
          "hardware frequency is not explicitly locked or sampled.", flush=True)

    for iteration in range(args.warmup):
        flush_l2(l2_tensors)
        hot_x = refresh_hot_input(x, zeros)
        outputs = quant_max(hot_x, scale, group_list, round_mode="round", dst_type=34, dst_type_max=15.0)
        torch.npu.synchronize()
        del outputs, hot_x
        print(f"WARMUP_ITER {iteration + 1}/{args.warmup}", flush=True)

    print("WARMUP_COMPLETE measured phase starts", flush=True)
    for iteration in range(args.repeat):
        flush_l2(l2_tensors)
        hot_x = refresh_hot_input(x, zeros)
        outputs = quant_max(hot_x, scale, group_list, round_mode="round", dst_type=34, dst_type_max=15.0)
        torch.npu.synchronize()
        del outputs, hot_x
        print(f"PROFILE_ITER {iteration + 1}/{args.repeat}", flush=True)

    print(f"PROFILE_COMPLETE case={args.case} calls={args.repeat} warmup_calls={args.warmup}", flush=True)
    del l2_tensors, x, zeros, scale, group_list
    torch.npu.empty_cache()


if __name__ == "__main__":
    main()
