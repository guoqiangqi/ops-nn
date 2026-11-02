"""Compare a >2 GiB full output through the production W8 vector backend."""
import argparse
import json
import os
import time
from pathlib import Path

import torch
from bench_simd_backends import ops, provenance


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    heads, qlen, k, width, by, logical = 128, 1024, 513, 8, 8, 131072
    groups, capacity = qlen // width, width * k
    idx = torch.arange(k, dtype=torch.int32).view(1, 1, k).expand(heads, qlen, k).contiguous().npu()
    count = torch.full((heads, qlen), k, dtype=torch.int32).npu()
    cuq = torch.tensor([0, qlen], dtype=torch.int32)
    cukv = torch.tensor([0, logical * by], dtype=torch.int32)
    start = time.perf_counter()
    actual = ops.union_sparse_meta(idx, count, cuq, cukv, union_size=width,
                                  block_y=by, max_union_sparse_count=capacity)
    torch.npu.synchronize()
    assert actual[2].numel() * 4 > 2**31
    assert torch.equal(actual[1].cpu(), torch.full((heads, groups), k, dtype=torch.int32))
    # Every row selects0..512. These tokens precede every causal boundary;
    # membership is255. Build the independent answer from periodic positions,
    # including every padding entry and every head/group boundary.
    for tensor, period, valid, is_mask in ((actual[0], capacity, k, False),
                                          (actual[2], capacity * by, k * by, True)):
        flat = tensor.view(-1)
        for begin in range(0, flat.numel(), 4 * 1024 * 1024):
            end = min(begin + 4 * 1024 * 1024, flat.numel())
            positions = torch.arange(begin, end, dtype=torch.int64) % period
            expected = (torch.where(positions < valid, 255, 0) if is_mask else
                        torch.where(positions < valid, positions, -1)).to(torch.int32)
            assert torch.equal(flat[begin:end].cpu(), expected), (is_mask, begin, end)
    report = dict(passed=True, physical=os.getenv('ASCEND_RT_VISIBLE_DEVICES'),
                  spec=dict(h=heads, q=qlen, k=k, w=width, y=by, L=logical, U=capacity, G=groups),
                  shapes=[list(t.shape) for t in actual],
                  output_bytes=sum(t.numel() * 4 for t in actual),
                  compared_int32=sum(t.numel() for t in actual),
                  elapsed_s=time.perf_counter() - start, provenance=provenance())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
