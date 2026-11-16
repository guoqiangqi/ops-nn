"""Exercise rebuilt SFA against unchanged ASC SFA golden and comparator."""
import argparse
import importlib.util
import json
import logging
import os
from pathlib import Path
import sys
import time
from types import ModuleType
from unittest.mock import patch

import torch
import torch_npu
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "samples" / "sparse_flash_attention"))
import sparse_flash_attention as sfa

ROOT = Path(os.environ.get("SFA_TEST_OUTPUT_DIR", "/home/z00957671/sfa_dsl_perf/sfa_record/0000_sfa_asc_parity/09_merge_qsfa_rebase"))
(ROOT / "results").mkdir(parents=True, exist_ok=True)
ASC = Path(os.environ.get("SFA_ASC_GOLDEN_DIR", "/home/z00957671/sfa_dsl_perf/ops-transformer_1029/attention/sparse_flash_attention/tests/pytest"))

def load(name):
    spec=importlib.util.spec_from_file_location(name,ASC/(name+'.py'))
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

with patch.dict(sys.modules, {'generate_tensor_data':ModuleType('generate_tensor_data')}):
    golden=load('sparse_flash_attention_golden')._t_increattention_bnsd
with patch('logging.basicConfig'):
    compare=load('result_compare_method').check_result

def run(heads,layout='TND',topk=128,page=128,kvlen=256,sparse_mode=0,sink=True,
        tail=False,empty=False,padding=False,strided=False,stats=True,seed=13,dtype='bf16',rows=2,
        address_span=None):
    started=time.monotonic()
    dt=torch.bfloat16 if dtype=='bf16' else torch.float16
    gen=torch.Generator().manual_seed(seed)
    batch=2 if padding or sparse_mode==3 else 1
    storage_s1=rows
    qlens=[rows-(1 if padding and b==batch-1 else 0) for b in range(batch)]
    kvlens=[kvlen-b*min(13,kvlen//4) for b in range(batch)]
    pages_per=(kvlen+page-1)//page
    pages=batch*pages_per
    q=torch.randn(batch,storage_s1,heads,512,generator=gen).to(dt)
    qr=torch.randn(batch,storage_s1,heads,64,generator=gen).to(dt)
    k=torch.randn(pages,page,1,512,generator=gen).to(dt)
    kr=torch.randn(pages,page,1,64,generator=gen).to(dt)
    table=torch.arange(pages,dtype=torch.int32).flip(0).reshape(batch,pages_per)
    logical=torch.cat((k,kr),-1)[table.long()].reshape(batch,pages_per*page,1,576).transpose(1,2)
    idx=torch.full((batch,storage_s1,1,topk),-1,dtype=torch.int32)
    counts=[]
    for b in range(batch):
        for r in range(storage_s1):
            visible=kvlens[b] if sparse_mode==0 else kvlens[b]-qlens[b]+r+1
            valid=max(0,min(topk,visible)) if r<qlens[b] else 0
            if tail:
                valid=min(valid,[1,63,65,127,129,topk][r%6])
            if empty and r==0:
                valid=0
            if valid:
                # Arbitrary ordering and duplicate logical tokens, all within mask.
                idx[b,r,0,:valid]=torch.randint(visible,(valid,),generator=gen,dtype=torch.int32)
            counts.append(valid)
    sinks=torch.linspace(-1,1,heads) if sink else None
    params=dict(b=batch,numHeads=heads,numKeyValueHeads=1,actualSeqLengths_q=qlens,
                actualSeqLengths_kv=kvlens,scaleValue=576**-0.5,sparse_blocksize=1,
                sparse_blockcount=topk,sparse_indices_bnsd_tensor=idx.permute(0,2,1,3),
                sparse_mode=sparse_mode,sinks_tensor=sinks,q_bnsd_shape=[batch,heads,storage_s1,512],
                v_bnsd_shape=[batch,1,pages_per*page,512],q_bnsd_tensor=torch.cat((q,qr),-1).transpose(1,2),
                k_bnsd_tensor=logical,q_dtype='bfloat16' if dtype=='bf16' else 'float16',
                softmax_max_shape=(batch,1,storage_s1,heads) if layout=='BSND' else (1,sum(qlens),heads),
                softmax_sum_shape=(batch,1,storage_s1,heads) if layout=='BSND' else (1,sum(qlens),heads),
                return_softmax_lse=True,layout_query=layout)
    expected=golden(params)
    refout=expected[0].transpose(1,2)
    if layout=='TND':
        q=torch.cat([q[b,:qlens[b]] for b in range(batch)])
        qr=torch.cat([qr[b,:qlens[b]] for b in range(batch)])
        idx=torch.cat([idx[b,:qlens[b]] for b in range(batch)])
        refout=torch.cat([refout[b,:qlens[b]] for b in range(batch)])
        actualq=torch.tensor(qlens,dtype=torch.int32).cumsum(0).to(torch.int32)
    else:
        actualq=torch.tensor(qlens,dtype=torch.int32)
    keydev,ropedev=k.npu(),kr.npu()
    if strided:
        keybase=torch.empty((pages*2,page,1,512),dtype=dt,device='npu')
        ropebase=torch.empty((pages*3,page,1,64),dtype=dt,device='npu')
        keydev=keybase[::2];ropedev=ropebase[::3]
        keydev.copy_(k);ropedev.copy_(kr)
    if address_span is not None:
        # Allocate page gaps without constructing a huge CPU golden tensor.
        # Only the actual payload pages are initialized or read.
        key_stride_bytes=(1<<31)+page*1024
        rope_stride_bytes=(1<<30)+page*128
        def storage_with_stride(data,stride_bytes):
            elements=(pages-1)*(stride_bytes//2)+page*data.shape[-1]
            storage=torch.empty((elements,),device='npu',dtype=dt)
            view=storage.as_strided(data.shape,(stride_bytes//2,data.shape[-1],data.shape[-1],1))
            view.copy_(data)
            return view
        keydev=storage_with_stride(k,key_stride_bytes)
        ropedev=storage_with_stride(kr,rope_stride_bytes)
    inputs=dict(query=q.contiguous().npu(),key=keydev,value=None,sparse_indices=idx.contiguous().npu(),
                scale_value=576**-0.5,block_table=table.npu(),actual_seq_lengths_query=actualq.npu(),
                actual_seq_lengths_kv=torch.tensor(kvlens,dtype=torch.int32,device='npu'),
                query_rope=qr.contiguous().npu(),key_rope=ropedev,sinks=sinks.npu() if sink else None,
                sparse_mode=sparse_mode,layout_query=layout,layout_kv='PA_BSND',return_softmax_lse=stats)
    print('LAUNCH',dict(heads=heads,layout=layout,K=topk,page=page,mode=sparse_mode,sink=sink),flush=True)
    actual=sfa.sparse_flash_attention(**inputs)
    torch.npu.synchronize()
    checks={}
    for name,ref,got in zip(('out','max','sum'),(refout,expected[1],expected[2]),actual):
        if name!='out' and not stats:
            assert got.numel()==0
            continue
        got=got.float().cpu()
        assert ref.shape==got.shape,(name,ref.shape,got.shape)
        status,rate,*_=compare(ref,got)
        checks[name]=dict(status=status,pass_percent=rate,max_abs_error=float((ref-got).abs().max()))
        assert status=='Pass',(name,checks[name])
    if sfa._LAST_PA_CONFIG['mode']!='off':
        address=sfa._LAST_ADDR_TABLE.cpu()
        narrow=sfa._LAST_PA_CONFIG['narrow']
        address=address.view(torch.int32 if narrow else torch.int64).to(torch.int64)
        if narrow:
            address=address & 0xffffffff
        cols=(topk+127)//128*128
        address=address.reshape(-1,2*cols)
        flatidx=idx.reshape(-1,topk)
        row=0
        for b in range(batch):
            for r in range(qlens[b] if layout=='TND' else storage_s1):
                valid=counts[b*storage_s1+r]
                tokens=flatidx[row,:valid].long()
                phys=table[b,tokens//page].long()
                for side,tensor,width in ((0,keydev,1024),(1,ropedev,128)):
                    expected_addr=phys*tensor.stride(0)*2+(tokens%page)*width
                    assert torch.equal(address[row,side*cols:side*cols+valid],expected_addr),(row,side,'address mismatch')
                row+=1
        checks['addresses']=dict(status='Pass',valid_columns_only=True)
    result=dict(heads=heads,layout=layout,K=topk,page=page,kvlen=kvlen,sparse_mode=sparse_mode,
                sink=sink,tail=tail,empty=empty,padding=padding,strided=strided,stats=stats,dtype=dtype,address_span=address_span,
                pa=sfa._LAST_PA_CONFIG,checks=checks,seconds=time.monotonic()-started)
    print(json.dumps(result),flush=True)
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--heads',type=int,default=64)
    p.add_argument('--case',default='smoke')
    a=p.parse_args()
    torch.set_num_threads(2)
    torch.npu.set_device(0)
    cases={
      'smoke':{},
      'k2048':dict(topk=2048,kvlen=4096,rows=3),
      'tails':dict(topk=2048,kvlen=4096,rows=6,tail=True),
      'causal':dict(layout='BSND',topk=257,kvlen=512,rows=4,sparse_mode=3,padding=True),
      'empty':dict(topk=257,kvlen=512,rows=3,empty=True),
      'nosink':dict(topk=257,kvlen=512,rows=3,sink=False,empty=True),
      'strided':dict(topk=2048,kvlen=3072,page=96,rows=3,strided=True),
      'fp16':dict(topk=257,kvlen=512,dtype='fp16'),
      'nostats':dict(stats=False),
      'zero_causal':dict(layout='TND',kvlen=2,topk=5,rows=4,sparse_mode=3),
      'narrow_span':dict(kvlen=256,topk=257,address_span='above_2GiB'),
      'wide_span':dict(kvlen=512,topk=257,address_span='above_4GiB'),
      'groups':dict(topk=2048,kvlen=4096,rows=65,sparse_mode=3),
      'kv128k':dict(topk=2048,kvlen=131072,rows=8),
    }
    if a.case=='extended':
        results=[]
        for name in ('groups','kv128k','narrow_span'):
            result=run(a.heads,**cases[name])
            result['case']=name
            results.append(result)
            (ROOT/'results'/f'n{a.heads}_extended.json').write_text(json.dumps(results,indent=2)+'\n')
        result=run(a.heads,**cases['fp16'])
        result['case']='fp16'
        results.append(result)
        (ROOT/'results'/f'n{a.heads}_extended.json').write_text(json.dumps(results,indent=2)+'\n')
        return
    if a.case=='suite':
        results=[]
        for name in ('smoke','k2048','tails','causal','empty','strided','nostats','zero_causal','nosink'):
            result=run(a.heads,**cases[name])
            result['case']=name
            results.append(result)
            (ROOT/'results'/f'n{a.heads}_suite.json').write_text(json.dumps(results,indent=2)+'\n')
        # The same compiled vector variant handles a two-window K=2048 call.
        os.environ['SFA_PA_WINDOW']='1024'
        result=run(a.heads,**cases['k2048'])
        result['case']='k2048_window1024'
        results.append(result)
        (ROOT/'results'/f'n{a.heads}_suite.json').write_text(json.dumps(results,indent=2)+'\n')
        return
    result=run(a.heads,**cases[a.case])
    suffix='_'.join([os.environ.get('SFA_PA_MODE','auto'),os.environ.get('SFA_PA_OFFSET_WIDTH','auto'),os.environ.get('SFA_PA_WINDOW','0')])
    (ROOT/'results'/f'n{a.heads}_{a.case}_{suffix}.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':
    main()


import pytest

@pytest.mark.parametrize("heads", [64, 96, 128])
def test_sfa_asc_smoke(heads):
    torch.set_num_threads(2)
    torch.npu.set_device(0)
    run(heads)
