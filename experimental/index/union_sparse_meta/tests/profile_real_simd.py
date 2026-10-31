"""Profile the unchanged real Y8/W8/K513 input; verify all outputs first."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from bench_simd_backends import ops, provenance
from golden import build_union_sparse_meta_fast

p=argparse.ArgumentParser()
p.add_argument('--dump',type=Path,required=True)
p.add_argument('--cores',type=int,default=40,help='A2 AIV count measured by BasicInfo; CPU work model only')
a=p.parse_args()
torch.set_num_threads(4)
sha=hashlib.sha256(a.dump.read_bytes()).hexdigest()
assert sha=='c45b24bc2c8ab3d868b63f849c902dbbffd0b326f29f2936c34895df9f3fa7ef'
raw=torch.load(a.dump,map_location='cpu',weights_only=True)
assert raw.dtype==torch.int32 and tuple(raw.shape)==(16384,512)
ct=(raw>=0).sum(-1,dtype=torch.int32).unsqueeze(0)
idx=torch.full((1,16384,513),-1,dtype=torch.int32)
idx[:,:,:512]=raw.unsqueeze(0)
rows=torch.arange(16384)
idx[0,rows,ct[0].long()]=rows.to(torch.int32)//8
ct=ct+1
positions=torch.arange(513)[None,None,:]
assert torch.equal(positions<ct[:,:,None],idx>=0)
assert bool(torch.all((idx[:,:,1:]>=idx[:,:,:-1]) | ~(positions[:,:,1:]<ct[:,:,None])))
cq=torch.tensor([0,16384],dtype=torch.int32)
ck=cq.clone()
sk=torch.tensor([16384],dtype=torch.int32)
expected=build_union_sparse_meta_fast(idx,ct,cq,ck,seq_used_kv=sk,
    block_y=8,union_size=8,max_union_sparse_count=2048)
wants=(expected.union_sparse_idx,expected.union_sparse_count,expected.exact_mask)
gpu_idx,gpu_ct=idx.npu(),ct.npu()
dcq,dck,dsk=cq.npu(),ck.npu(),sk.npu()
public=lambda:ops.union_sparse_meta(gpu_idx,gpu_ct,cq,ck,seq_used_kv=sk,
    block_y=8,union_size=8,max_union_sparse_count=2048)
formal=lambda:torch.ops.cann_ops_nn.union_sparse_meta_launch(
    gpu_idx,gpu_ct,dcq,dck,None,dsk,1,8,8,True,2048,2048,2048)
for call in (public,formal):
    for got,want in zip(call(),wants):
        assert got.dtype==torch.int32 and torch.equal(got.cpu(),want)
for _ in range(8):
    formal()
torch.npu.synchronize()
union=int(expected.union_sparse_count.long().sum())
group_e=ct.view(2048,8).long().sum(-1).tolist()
group_union=expected.union_sparse_count.reshape(-1).tolist()
core_work=[]
for core in range(a.cores):
    n=2048//a.cores+(core<2048%a.cores)
    start=core*(2048//a.cores)+min(core,2048%a.cores)
    core_work.append(dict(core=core,groups=n,E=sum(group_e[start:start+n]),
        union=sum(group_union[start:start+n]),strided_E=sum(group_e[core::a.cores]),
        strided_union=sum(group_union[core::a.cores])))
print(json.dumps(dict(provenance=provenance(),dump_sha256=sha,precision=True,
    y=8,w=8,k=513,G=2048,U=2048,E=int(ct.long().sum()),actual_union_count=union,
    padding_ratio=1-union/(2048*2048),output_bytes=151003136,
    cpu_work_model=core_work)),flush=True)
