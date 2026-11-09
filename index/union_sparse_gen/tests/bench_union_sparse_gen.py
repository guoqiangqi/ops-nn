# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""A5 latency baseline for UnionSparseGen."""

from __future__ import annotations

import json
import statistics
import time
import argparse

import torch
import torch_npu  # noqa: F401

try:
    import cann_ops_nn as ops

    if not hasattr(ops, "union_sparse_gen"):
        raise ImportError("cann_ops_nn does not expose union_sparse_gen")
except ImportError:
    import cann_ops_nn_custom as ops


CASES = [
    {
        "name": "tiny",
        "q_lengths": [3],
        "kv_lengths": [10],
        "heads": 1,
        "top_k": 2,
        "union_size": 8,
    },
    {
        "name": "P1",
        "q_lengths": [4096],
        "kv_lengths": [4096],
        "heads": 8,
        "top_k": 64,
        "union_size": 8,
    },
    {
        "name": "P2",
        "q_lengths": [2048, 2048, 2048, 2048],
        "kv_lengths": [4096, 3072, 2048, 4096],
        "heads": 16,
        "top_k": 128,
        "union_size": 16,
    },
    {
        "name": "P3",
        "q_lengths": [1024] * 8,
        "kv_lengths": [8192] * 8,
        "heads": 32,
        "top_k": 256,
        "union_size": 32,
    },
    {
        "name": "P2e",
        "q_lengths": [2048, 2048, 2048, 2048],
        "kv_lengths": [4096, 3072, 2048, 4096],
        "seq_q_lengths": [1536, 1024, 768, 512],
        "seq_kv_lengths": [3072, 2560, 1536, 3584],
        "heads": 16,
        "top_k": 128,
        "union_size": 16,
    },
    {
        "name": "P3e",
        "q_lengths": [1024] * 8,
        "kv_lengths": [8192] * 8,
        "seq_q_lengths": [768, 640, 512, 384, 256, 192, 128, 64],
        "seq_kv_lengths": [7168, 6656, 6144, 5632, 5120, 4608, 4096, 3584],
        "heads": 32,
        "top_k": 256,
        "union_size": 32,
    },
    {
        "name": "GBSA",
        "q_lengths": [16384],
        "kv_lengths": [16384],
        "heads": 1,
        "top_k": 513,
        "union_size": 8,
    },
]


def make_case(case):
    q_lengths = case["q_lengths"]
    kv_lengths = case["kv_lengths"]
    top_k = case["top_k"]
    total_q = sum(q_lengths)
    max_blocks = max(1, max((length + 7) // 8 for length in kv_lengths))
    row = torch.arange(total_q, dtype=torch.int64)[:, None]
    slot = torch.arange(top_k, dtype=torch.int64)[None, :]
    head = torch.arange(case["heads"], dtype=torch.int64)[:, None, None]
    if top_k <= max_blocks:
        start = (row[None, :, :] + head) % (max_blocks - top_k + 1)
        blocks = (start + slot[None, :, :]).to(torch.int32)
    else:
        blocks = (row[None, :, :] + slot[None, :, :] + head) % max_blocks
        blocks = blocks.sort(dim=-1).values.to(torch.int32)
    counts = torch.full((case["heads"], total_q), top_k, dtype=torch.int32)
    q_offsets = [0]
    for length in q_lengths:
        q_offsets.append(q_offsets[-1] + length)
    kv_offsets = [0]
    for length in kv_lengths:
        kv_offsets.append(kv_offsets[-1] + length)
    return (
        blocks.npu(),
        counts.npu(),
        torch.tensor(q_offsets, dtype=torch.int32),
        torch.tensor(kv_offsets, dtype=torch.int32),
    )


def measure(case, warmup=5, repeats=50, groups=3):
    inputs = make_case(case)
    launch_inputs = list(inputs)
    launch_inputs.extend(
        [
            torch.tensor(case["seq_q_lengths"], dtype=torch.int32)
            if "seq_q_lengths" in case
            else None,
            torch.tensor(case["seq_kv_lengths"], dtype=torch.int32)
            if "seq_kv_lengths" in case
            else None,
        ]
    )
    kwargs = {
        "union_size": case["union_size"],
    }
    for _ in range(warmup):
        ops.union_sparse_gen(*launch_inputs, **kwargs)
    torch.npu.synchronize()
    samples = []
    for _ in range(groups):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        for _ in range(repeats):
            ops.union_sparse_gen(*launch_inputs, **kwargs)
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / repeats)
    return {
        "name": case["name"],
        "p50_ms": statistics.median(samples),
        "samples_ms": samples,
        "shape": {
            "B": len(case["q_lengths"]),
            "H": case["heads"],
            "T": sum(case["q_lengths"]),
            "K": case["top_k"],
            "U": min(
                case["union_size"] * case["top_k"],
                max(
                    (v + 7) // 8 for v in case.get("seq_kv_lengths", case["kv_lengths"])
                ),
            ),
            "union_size": case["union_size"],
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=[case["name"] for case in CASES])
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--groups", type=int, default=3)
    args = parser.parse_args()
    selected = (
        CASES
        if args.case is None
        else [case for case in CASES if case["name"] == args.case]
    )
    results = [
        measure(case, repeats=args.repeats, groups=args.groups) for case in selected
    ]
    payload = {
        "device": torch.npu.get_device_name(0),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "warmup": 5,
        "repeats": args.repeats,
        "groups": args.groups,
        "results": results,
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
