# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compare complete external-sort and fused Qwen metadata pipelines."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np
import torch
import torch_npu  # noqa: F401

try:
    import cann_ops_nn as ops

    if not hasattr(ops, "union_sparse_gen"):
        raise ImportError
except ImportError:
    import cann_ops_nn_custom as ops

from golden import build_union_sparse_gen_fast


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--q", type=int, default=16384)
    parser.add_argument("--kv", type=int, default=16384)
    parser.add_argument("--top-k", type=int, default=512)
    parser.add_argument("--pattern", choices=("random", "overlap"), default="random")
    parser.add_argument("--sort-dtype", choices=("int32", "float32"), required=True)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.q <= args.kv <= 2147483647 or args.top_k <= 0:
        parser.error("require 0 < Q <= KV <= INT32_MAX and top-k > 0")
    logical = (args.kv + 3) // 4
    if args.sort_dtype == "float32" and logical > 2**24:
        parser.error("float32 sorting requires all IDs and the sentinel to be exact")
    rng = np.random.default_rng(20261109)
    indices = np.full((1, args.q, args.top_k), -1, dtype=np.int32)
    counts = np.zeros((1, args.q), dtype=np.int32)
    shared = None
    for row in range(args.q):
        bound = (args.kv - args.q + row + 1) // 4
        if args.pattern == "random" or row % 8 == 0:
            shared = rng.choice(bound, min(args.top_k, bound), replace=False).astype(
                np.int32
            )
        selected = shared.copy()
        if args.pattern == "overlap":
            rng.shuffle(selected)
        indices[0, row, : len(selected)] = selected
        counts[0, row] = len(selected)
    indices, counts = torch.from_numpy(indices), torch.from_numpy(counts)
    cu_q = torch.tensor([0, args.q], dtype=torch.int32)
    cu_kv = torch.tensor([0, args.kv], dtype=torch.int32)
    reference = build_union_sparse_gen_fast(
        indices,
        counts,
        cu_q,
        cu_kv,
        block_y=4,
        is_input_idx_sorted=False,
        residual_block_mode=1,
    )
    expected = (
        reference.union_sparse_idx,
        reference.union_sparse_count,
        reference.exact_mask,
    )
    idx, count = indices.npu(), counts.npu()
    visible = (torch.arange(args.q, dtype=torch.int32) + args.kv - args.q + 1).npu()
    columns = torch.arange(args.top_k, dtype=torch.int32).npu()

    def fused():
        return ops.union_sparse_gen(
            idx,
            count,
            cu_q,
            cu_kv,
            block_y=4,
            is_input_idx_sorted=False,
            residual_block_mode=1,
        )

    def split():
        valid = (
            (columns < count[:, :, None])
            & (idx >= 0)
            & (idx < visible[None, :, None] // 4)
        )
        tail_present = visible % 4 != 0
        values = torch.cat(
            (
                torch.where(valid, idx, logical),
                torch.where(tail_present, visible // 4, logical)[None, :, None],
            ),
            dim=-1,
        )
        if args.sort_dtype == "float32":
            values = values.float()
        ordered = values.sort(dim=-1).values
        ordered = torch.where(ordered == logical, -1, ordered).int()
        sizes = valid.sum(dim=-1, dtype=torch.int32) + tail_present.int()[None, :]
        return ops.union_sparse_gen(ordered, sizes, cu_q, cu_kv, block_y=4)

    records = []
    pipelines = [("external_sort", split), ("fused", fused)]
    if args.reverse:
        pipelines.reverse()
    for name, function in pipelines:
        for actual, wanted in zip(function(), expected):
            assert actual.dtype == torch.int32 and torch.equal(actual.cpu(), wanted)
        for _ in range(5):
            function()
        torch.npu.synchronize()
        samples = []
        for _ in range(3):
            start, end = (
                torch.npu.Event(enable_timing=True),
                torch.npu.Event(enable_timing=True),
            )
            start.record()
            for _ in range(50):
                function()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) * 1000 / 50)
        records.append(
            dict(pipeline=name, event_us=samples, median_us=statistics.median(samples))
        )
    digest = hashlib.sha256()
    for tensor in (indices, counts, cu_q, cu_kv):
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())
    payload = dict(
        parameters={
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        seed=20261109,
        input_sha256=digest.hexdigest(),
        harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        device=torch.npu.get_device_name(0),
        output_shapes=[list(t.shape) for t in expected],
        output_sha256=[
            hashlib.sha256(t.numpy().tobytes()).hexdigest() for t in expected
        ],
        warmup=5,
        repeat=50,
        groups=3,
        precision="three complete int32 outputs equal",
        records=records,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
