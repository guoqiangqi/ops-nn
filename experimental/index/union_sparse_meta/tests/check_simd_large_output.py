"""Execute and compare every int32 in a real >2 GiB output allocation."""
import json
import argparse
import os
import time
from pathlib import Path
import torch
from bench_simd_backends import ops, provenance

parser = argparse.ArgumentParser()
parser.add_argument('output', nargs='?', type=Path)
parser.add_argument('--out', type=Path)
parser.add_argument('--heads', type=int, default=1, help='Use5 to exercise nonzero output beyond2^31 elements')
options = parser.parse_args()
destination = options.out or options.output
if destination is None:
    parser.error('provide --out or a positional output path')

torch.set_num_threads(4)
heads = options.heads
assert heads > 0
y = 128
u = (2**31 // (4*y)) + 17
idx = torch.zeros((heads,1,1), dtype=torch.int32).npu()
count = torch.ones((heads,1), dtype=torch.int32).npu()
q = torch.tensor([0,1],dtype=torch.int32)
kv = torch.tensor([0,128],dtype=torch.int32)
start = time.perf_counter()
actual = ops.union_sparse_meta(idx,count,q,kv,union_size=32,block_y=y,max_union_sparse_count=u)
torch.npu.synchronize()
assert actual[2].numel()*4 > 2**31
assert actual[1].cpu().tolist() == [[1]]*heads
for tensor, fill, prefix in ((actual[0], -1, [0]), (actual[2], 0, [1]*y)):
    flat = tensor.view(-1)
    for begin in range(0,flat.numel(),4*1024*1024):
        end = min(begin+4*1024*1024,flat.numel())
        host = flat[begin:end].cpu()
        expected = torch.full_like(host, fill)
        stride = flat.numel() // heads
        for head in range(heads):
            prefix_start = head * stride
            lo, hi = max(begin, prefix_start), min(end, prefix_start + len(prefix))
            if lo < hi:
                expected[lo-begin:hi-begin] = torch.tensor(prefix[lo-prefix_start:hi-prefix_start],dtype=torch.int32)
        assert torch.equal(host, expected), (begin,end)
report = dict(passed=True, heads=heads, highest_nonzero_mask_byte_offset=((heads-1)*u*y+y-1)*4, mask_elements=actual[2].numel(), physical=os.getenv('ASCEND_RT_VISIBLE_DEVICES'),U=u,
    provenance=provenance(),
    shapes=[list(t.shape) for t in actual],output_bytes=sum(t.numel()*4 for t in actual),
    compared_int32=sum(t.numel() for t in actual),elapsed_s=time.perf_counter()-start)
destination.parent.mkdir(parents=True, exist_ok=True)
destination.write_text(json.dumps(report,indent=2))
print(json.dumps(report),flush=True)
