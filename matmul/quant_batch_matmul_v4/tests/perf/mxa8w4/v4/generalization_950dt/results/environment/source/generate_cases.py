#!/usr/bin/env python3
"""Fixed-seed 8 x 300 MXA8W4 cases, with auditable alignment coverage."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random

SEED = 20260918
PREFILL_EDGES = [256,257,259,287,288,289,319,320,321,383,384,385,
                 447,448,449,511,512,513,639,640,641,767,768,769,
                 895,896,897,959,960,961,1021,1023,1024]
TIERS = [('small','small'),('small','large'),('large','small'),('medium','medium'),
         ('medium','large'),('large','medium'),('large','large'),('mixed','mixed')]
ANCHORS = [(8,8),(16,24),(24,16),(32,40),(56,72),(64,64),(72,56),(120,136),
 (128,128),(136,120),(248,264),(256,256),(264,248),(504,520),(512,512),(520,504),
 (1016,1032),(1024,1024),(1032,1016),(2048,4096),(4096,2048),(4096,4096),
 (8192,8192),(8,32768),(32768,8),(64,32760),(32760,64),(10000,10008),
 (12288,16384),(16384,12288),(16384,16384),(24576,24576),(30000,30008),
 (32768,32768),(32760,32760),(32776,32776),(36864,7168),(7168,36864),
 (30000,12288),(12288,30000),(16384,32768),(32768,16384),(8192,32768),(32768,8192)]

def dimension(rng, band, remainder):
    if band == 'mixed': band = rng.choice(['small','medium','large'])
    base = 0 if band == 'small' else 1024*rng.randint(*( (1,7) if band=='medium' else (10,31) ))
    value = base + remainder
    return 1024 if value == 0 else value

def base_cases(phase):
    rng = random.Random(SEED + (phase=='prefill'))
    tiers_by_dtype = {}
    for dtype in ['fp16','bf16']:
        tiers = TIERS*16
        rng.shuffle(tiers)
        tiers_by_dtype[dtype] = iter(tiers)
    result=[]
    for i in range(300):
        if i < 256:
            x,y=i%16,i//16
            kr=8*(x+16*(y%4)+64*(y//8))
            nr=8*(y+16*(x//4)+64*((x%4)//2))
            dtype='fp16' if (x+y+y//4)%2==0 else 'bf16'
            kb,nb=next(tiers_by_dtype[dtype])
            k,n=dimension(rng,kb,kr),dimension(rng,nb,nr)
            tier=f'{kb}_k_{nb}_n'
        else:
            k,n=ANCHORS[i-256]
            dtype='fp16' if i%2==0 else 'bf16'
            tier='boundary_anchor'
        if phase=='decode':m=1+(i*17)%256
        elif i < len(PREFILL_EDGES) or i%2==0:m=PREFILL_EDGES[i%len(PREFILL_EDGES)]
        else:
            lo,hi=rng.choice([(256,511),(512,767),(768,1024)])
            m=rng.randint(lo,hi)
        if i>=256 and phase=='decode':m=[1,1,3,7,15,16,17,31,32,33,63,64,65,127,128,129,191,192,193,255,256,1][(i-256)%22]
        row=dict(shape_id=f'{phase.upper()}{i:03d}',phase=phase,m=m,k=k,n=n,dtype=dtype,
                 stratum=tier,k_mod_64=k%64,n_mod_64=n%64,k_mod_128=k%128,n_mod_128=n%128,
                 k_mod_256=k%256,n_mod_256=n%256,k_mod_512=k%512,n_mod_512=n%512,
                 k_mod_1024=k%1024,n_mod_1024=n%1024)
        result.append(row)
    return result

def coverage(rows):
    assert len(rows)==300 and len({(r['m'],r['k'],r['n'],r['dtype']) for r in rows})==300
    assert Counter(r['dtype'] for r in rows)=={'fp16':150,'bf16':150}
    assert all(r['k']%8==r['n']%8==0 for r in rows)
    lo,hi=(1,256) if rows[0]['phase']=='decode' else (256,1024)
    assert min(r['m'] for r in rows)==lo and max(r['m'] for r in rows)==hi
    assert len({(r['k']%128,r['n']%128) for r in rows})==256
    marginal={}
    for dtype in ['fp16','bf16']:
        selected=[r for r in rows if r['dtype']==dtype]
        for axis in ['k','n']:
            for alignment in [64,128,256,512,1024]:
                found=sorted({r[axis]%alignment for r in selected})
                assert found==list(range(0,alignment,8)),(dtype,axis,alignment,found)
                marginal[f'{dtype}_{axis}_mod_{alignment}']=len(found)
    return dict(count=len(rows),dtype_counts=dict(Counter(r['dtype'] for r in rows)),
                m_range=[min(r['m'] for r in rows),max(r['m'] for r in rows)],
                k_range=[min(r['k'] for r in rows),max(r['k'] for r in rows)],
                n_range=[min(r['n'] for r in rows),max(r['n'] for r in rows)],
                distinct_m=len({r['m'] for r in rows}),joint_mod128_pairs=256,
                dtype_alignment_marginals=marginal,
                stratum_counts=dict(Counter(r['stratum'] for r in rows)),
                reference_bytes=sum(r['m']*r['n']*2 for r in rows))

def generate():
    rows=[];groups={}
    for phase in ['decode','prefill']:
        base=base_cases(phase)
        for layout in ['nd','nz']:
            for bias in [False,True]:
                group=f"{phase}_{layout}_{'bias' if bias else 'nobias'}"
                subset=[dict(r,group=group,layout=layout,bias=bias,tag=f'{group.upper()}_{i:03d}') for i,r in enumerate(base)]
                groups[group]=coverage(subset);rows.extend(subset)
    assert len(rows)==2400
    return rows,dict(seed=SEED,decode='1 <= M <= 256',prefill='256 <= M <= 1024 (256 intentionally overlaps)',
                     group_definition='phase x ND/NZ x bias/no-bias; dtype balanced within each group',groups=groups)

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    rows,info=generate()
    payload=json.dumps(rows,indent=2)+'\n'
    (a.output/'cases2400.json').write_text(payload)
    with (a.output/'cases2400.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    info['cases_sha256']=hashlib.sha256(payload.encode()).hexdigest()
    (a.output/'coverage.json').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps(info,indent=2))
if __name__=='__main__':main()
