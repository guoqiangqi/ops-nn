"""Unchanged blockY8 model dump, complete golden, formal/public A/B windows."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import numpy as np
import torch
from bench_simd_backends import ops, measure, provenance
from golden import build_union_sparse_meta_fast

p = argparse.ArgumentParser()
p.add_argument('--dump', type=Path, required=True)
p.add_argument('--out', type=Path, required=True)
p.add_argument('--candidate', required=True)
p.add_argument('--reverse', action='store_true')
p.add_argument('--widths', default='8,16,32')
a = p.parse_args()
torch.set_num_threads(4)
raw = torch.load(a.dump, map_location='cpu', weights_only=True)
assert raw.dtype == torch.int32 and tuple(raw.shape) == (16384,512)
count = (raw >= 0).sum(-1, dtype=torch.int32).unsqueeze(0)
base = raw.unsqueeze(0).contiguous()
cases = list(itertools.product(map(int,a.widths.split(',')),(False,True)))
if a.reverse: cases.reverse()
data = dict(candidate=a.candidate, provenance=provenance(), reverse=a.reverse,
    physical=os.getenv('ASCEND_RT_VISIBLE_DEVICES'), device=torch.npu.get_device_name(0),
    dump_sha256=hashlib.sha256(a.dump.read_bytes()).hexdigest(), block_y=8,
    timing='warmup5/repeat50/3 groups, formal launcher+allocation; public wrapper separately', records=[])
for width, append in cases:
    idx, ct = base, count
    if append:
        idx = torch.full((1,16384,513), -1, dtype=torch.int32)
        idx[:,:,:512] = base
        rows = torch.arange(16384)
        idx[0,rows,ct[0].long()] = rows.to(torch.int32)//8
        ct = ct+1
    positions = torch.arange(idx.shape[-1])[None,None,:]
    assert torch.equal(positions < ct[:,:,None], idx >= 0), 'dense-prefix contract'
    valid_pairs = positions[:,:,1:] < ct[:,:,None]
    assert bool(torch.all((idx[:,:,1:] >= idx[:,:,:-1]) | ~valid_pairs)), 'sorted-prefix contract'
    cq = torch.tensor([0,16384],dtype=torch.int32); ck = cq.clone()
    sk = torch.tensor([16384],dtype=torch.int32)
    groups, length = (16384+width-1)//width, 2048
    capacity = min(width*idx.shape[-1], length)
    gpu_idx, gpu_ct = idx.npu(), ct.npu()
    d_cq,d_ck,d_sk = cq.npu(),ck.npu(),sk.npu()
    public = lambda: ops.union_sparse_meta(gpu_idx,gpu_ct,cq,ck,seq_used_kv=sk,
        block_y=8,union_size=width,max_union_sparse_count=capacity)
    formal = lambda: torch.ops.cann_ops_nn.union_sparse_meta_launch(gpu_idx,gpu_ct,
        d_cq,d_ck,None,d_sk,1,8,width,True,capacity,groups,length)
    expected = build_union_sparse_meta_fast(idx,ct,cq,ck,seq_used_kv=sk,
        block_y=8,union_size=width,max_union_sparse_count=capacity)
    wants = (expected.union_sparse_idx,expected.union_sparse_count,expected.exact_mask)
    for call in (public,formal):
        for got,want in zip(call(),wants):
            assert got.dtype == torch.int32 and torch.equal(got.cpu(),want)
    union = int(expected.union_sparse_count.long().sum())
    record = dict(w=width,k=idx.shape[-1],append_current_region=append,precision=True,
        E=int(ct.long().sum()),actual_union_count=union,U=capacity,G=groups,
        output_bytes=4*groups*(capacity*9+1),padding_ratio=1-union/(groups*capacity),
        formal=measure(formal),public=measure(public))
    data['records'].append(record)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(data,indent=2))
    print(width,idx.shape[-1],record['formal']['event_median_us'],'PASS',flush=True)
print('PASS',len(cases),flush=True)
