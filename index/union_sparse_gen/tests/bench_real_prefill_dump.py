# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Run UnionSparseGen on a prefill top-k dump."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time

import torch
import torch_npu  # noqa: F401

try:
    import cann_ops_nn as ops

    if not hasattr(ops, "union_sparse_gen"):
        raise ImportError
except ImportError:
    import cann_ops_nn_custom as ops

from golden import build_union_sparse_gen_fast


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump", required=True)
    parser.add_argument("--q-length", type=int, default=16384)
    parser.add_argument("--heads", type=int, default=1)
    parser.add_argument("--kv-length", type=int, default=16384)
    parser.add_argument(
        "--layout",
        choices=("rank2", "token-major", "head-major"),
        default="rank2",
        help="Rank-2 [T,K], flattened [T,H,K], or flattened [H,T,K] layout",
    )
    parser.add_argument("--union-size", type=int, default=32)
    parser.add_argument(
        "--block-y",
        type=int,
        choices=(8, 16, 128),
        default=8,
        help="Logical block width of this dump; does not convert its indices",
    )
    parser.add_argument(
        "--append-current-region",
        action="store_true",
        help="Append token's current logical region as the final sparse entry",
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--groups", type=int, default=3)
    parser.add_argument("--skip-golden", action="store_true")
    return parser.parse_args()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    args = parse_args()
    torch.set_num_threads(16)
    raw = torch.load(args.dump, map_location="cpu", weights_only=True)
    if raw.dim() < 2:
        raise ValueError(
            f"dump must have at least two dimensions, got {tuple(raw.shape)}"
        )
    if raw.dtype != torch.int32:
        raise ValueError(f"dump dtype {raw.dtype} != torch.int32")

    if args.layout == "rank2":
        expected_shape = (args.q_length, raw.shape[-1])
        if args.heads != 1:
            raise ValueError("rank2 layout requires --heads 1")
        sparse_idx = raw.unsqueeze(0).contiguous()
    elif args.layout == "token-major":
        expected_shape = (args.q_length * args.heads, raw.shape[-1])
        sparse_idx = (
            raw.reshape(args.q_length, args.heads, raw.shape[-1])
            .permute(1, 0, 2)
            .contiguous()
        )
    else:
        expected_shape = (args.heads * args.q_length, raw.shape[-1])
        sparse_idx = raw.reshape(args.heads, args.q_length, raw.shape[-1]).contiguous()
    if tuple(raw.shape) != expected_shape:
        raise ValueError(f"dump shape {tuple(raw.shape)} != expected {expected_shape}")
    sparse_count = (sparse_idx >= 0).sum(dim=2, dtype=torch.int32)
    if args.append_current_region:
        if sparse_idx.shape[0] != 1:
            raise ValueError("--append-current-region currently requires --heads 1")
        top_k = sparse_idx.shape[2]
        appended = torch.full(
            (1, args.q_length, top_k + 1),
            -1,
            dtype=sparse_idx.dtype,
        )
        appended[:, :, :top_k] = sparse_idx
        rows = torch.arange(args.q_length)
        appended[0, rows, sparse_count[0].to(torch.int64)] = (
            rows.to(torch.int32) // args.block_y
        )
        sparse_idx = appended
        sparse_count += 1
    positions = torch.arange(sparse_idx.shape[2])[None, None, :]
    if not torch.equal((positions < sparse_count[:, :, None]), sparse_idx >= 0):
        raise ValueError("dump violates the dense-prefix sparseIdx contract")
    cu_q = torch.tensor([0, args.q_length], dtype=torch.int32)
    cu_kv = torch.tensor([0, args.kv_length], dtype=torch.int32)
    seq_used_kv = torch.tensor([args.kv_length], dtype=torch.int32)
    max_logical_blocks = (args.kv_length + args.block_y - 1) // args.block_y
    capacity = min(args.union_size * sparse_idx.shape[2], max_logical_blocks)

    common = {
        "heads": args.heads,
        "q_length": args.q_length,
        "kv_length": args.kv_length,
        "top_k": sparse_idx.shape[2],
        "block_y": args.block_y,
        "append_current_region": args.append_current_region,
        "max_logical_blocks": max_logical_blocks,
        "union_size": args.union_size,
        "capacity": capacity,
        "count_min": int(sparse_count.min()),
        "count_max": int(sparse_count.max()),
        "count_mean": float(sparse_count.float().mean()),
    }

    npu_inputs = (
        sparse_idx.npu(),
        sparse_count.npu(),
        cu_q,
        cu_kv,
    )
    actual = ops.union_sparse_gen(
        *npu_inputs,
        seq_used_kv=seq_used_kv,
        block_y=args.block_y,
        union_size=args.union_size,
    )
    torch.npu.synchronize()

    precision = "skipped"
    if not args.skip_golden:
        expected = build_union_sparse_gen_fast(
            sparse_idx,
            sparse_count,
            cu_q,
            cu_kv,
            seq_used_kv=seq_used_kv,
            block_y=args.block_y,
            union_size=args.union_size,
        )
        for name, got, want in zip(
            ("unionSparseIdx", "unionSparseCount", "exactMask"),
            actual,
            (
                expected.union_sparse_idx,
                expected.union_sparse_count,
                expected.exact_mask,
            ),
        ):
            got_cpu = got.cpu()
            if not torch.equal(got_cpu, want):
                mismatch = (got_cpu != want).nonzero()
                first = mismatch[0].tolist() if mismatch.numel() else None
                raise AssertionError(f"{name} mismatch at {first}")
        precision = "bit_exact"

    for _ in range(args.warmup):
        ops.union_sparse_gen(
            *npu_inputs,
            seq_used_kv=seq_used_kv,
            block_y=args.block_y,
            union_size=args.union_size,
        )
    torch.npu.synchronize()
    samples = []
    for _ in range(args.groups):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        for _ in range(args.repeats):
            ops.union_sparse_gen(
                *npu_inputs,
                seq_used_kv=seq_used_kv,
                block_y=args.block_y,
                union_size=args.union_size,
            )
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / args.repeats)

    payload = {
        "device": torch.npu.get_device_name(0),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "dump": args.dump,
        "dump_sha256": sha256_file(args.dump),
        "dump_shape": tuple(raw.shape),
        "layout": args.layout,
        "input": common,
        "output_shapes": [tuple(tensor.shape) for tensor in actual],
        "output_mib": [
            tensor.numel() * tensor.element_size() / (1 << 20) for tensor in actual
        ],
        "precision": precision,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "groups": args.groups,
        "p50_ms": statistics.median(samples),
        "samples_ms": samples,
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
