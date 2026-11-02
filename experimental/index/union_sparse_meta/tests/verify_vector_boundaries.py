"""Formal-call regressions for integer encoding, tiny tails and segmented bits.

The reference accumulates bits per query independently of the SIMD algorithm.
Run with the same asserted vendor environment as bench_simd_backends.py.
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from bench_simd_backends import ops, prefix, provenance, reference


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--candidate', required=True)
    a = parser.parse_args()
    torch.set_num_threads(4)
    records = []
    cases = [dict(y=y,w=w,k=k,length=146,pattern='edges')
             for y,w,k in itertools.product((8,16,128),(8,16,32),(128,129,512,513))]
    cases += [dict(y=y,w=w,k=513,length=(1<<24)+257,pattern='edges')
              for y,w in itertools.product((8,16),(8,16,32))]
    cases += [dict(y=y,w=w,k=513,length=1,pattern='overlap')
              for y,w in itertools.product((8,16,128),(8,16,32))]
    for spec in cases:
        y,w,k,length = (spec[x] for x in ('y','w','k','length'))
        qcaps, used = [w+3,0,w+1], [w+1,0,w-1]
        kv = length*y-1
        cq,ck = prefix(qcaps),prefix([kv,0,kv])
        sq,sk = torch.tensor(used,dtype=torch.int32),torch.tensor([kv,0,kv],dtype=torch.int32)
        rng = np.random.default_rng(1102)
        ids = np.full((1,sum(qcaps),k),2147483647,dtype=np.int32)
        counts = np.full((1,sum(qcaps)),k,dtype=np.int32)
        pool = np.array([-2147483648,-1,0,1,length//2,length-1,length,length+1,2147483647],dtype=np.int64)
        for row in range(sum(qcaps)):
            if spec['pattern']=='overlap':
                values=np.zeros(k,dtype=np.int32)
            else:
                values=rng.choice(pool,k).astype(np.int32)
                # Exercise every 128-ID window's last lane and one-ID suffix.
                values[-1]=length-1
                values.sort()
            ids[0,row]=values
        idx,ct = torch.from_numpy(ids),torch.from_numpy(counts)
        args=(idx,ct,cq,ck,sq,sk)
        capacity=min(w*k,length)
        expected=reference(args,spec,capacity)
        gpu_idx,gpu_count=idx.npu(),ct.npu()
        gpu_meta=[x.npu() for x in (cq,ck,sq,sk)]
        public=lambda:ops.union_sparse_meta(gpu_idx,gpu_count,cq,ck,sq,sk,
            block_y=y,union_size=w,max_union_sparse_count=capacity)
        formal=lambda:torch.ops.cann_ops_nn.union_sparse_meta_launch(gpu_idx,gpu_count,
            *gpu_meta,1,y,w,True,capacity,3,length)
        for call in (public,formal):
            for got,want in zip(call(),expected):
                assert got.dtype==torch.int32
                np.testing.assert_array_equal(got.cpu().numpy(),want,err_msg=str(spec))
        records.append(dict(spec=spec,precision=True,int32_checked=sum(x.size for x in expected)))
        print('PASS',len(records),spec,flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(candidate=a.candidate,provenance=provenance(),records=records),indent=2))
    print('PASS',len(records),'complete three-output boundary cases',flush=True)


if __name__=='__main__':
    main()
