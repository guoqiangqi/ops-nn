"""72 specifications x50 repetitions x2 call paths; not an official ATK DC50 run."""
import argparse
import itertools
import json
import time
from pathlib import Path
import numpy as np
import torch
from bench_simd_backends import make_case, prepare, provenance, reference

p = argparse.ArgumentParser()
p.add_argument('--out', type=Path, required=True)
p.add_argument('--subset', choices=('all','main','fallback','strided'), default='all')
a = p.parse_args()
torch.set_num_threads(4)
data = dict(provenance=provenance(), repetitions=50, official_atk_dc50=False, records=[])
specs=[]
if a.subset in ('all','main'):
    specs += [dict(y=y,w=w,k=k,pattern=pattern,seed=6103150)
        for y,w,k,pattern in itertools.product((8,16,128),(8,16,32),(512,513),('random','overlap','mixed'))]
if a.subset in ('all','fallback'):
    specs += [dict(y=y,w=8,k=513,pattern=pattern,seed=6103150,h=2,q=[11],kv=[131072*y])
        for y,pattern in itertools.product((8,16,128),('random','overlap','mixed'))]
    specs += [dict(y=y,w=32,k=128,pattern='large_id',seed=6103150,h=2,q=[33],kv=[2147483647])
        for y in (8,16,128)]
if a.subset in ('all','strided'):
    specs += [dict(y=y,w=w,k=17,pattern='random',seed=610317200,h=h,q=[w*40+1],kv=[131072*y])
        for y in (8,16,128) for w,h in ((8,1),(32,2))]
for spec in specs:
    public,formal,record = prepare(spec)
    expected = reference(make_case(spec),spec,record['U'])
    tick = time.perf_counter()
    for call in (public,formal):
        for iteration in range(50):
            for got,want in zip(call(),expected):
                assert got.dtype == torch.int32
                np.testing.assert_array_equal(got.cpu().numpy(),want)
    record.update(repeated_calls=100,stress_elapsed_s=time.perf_counter()-tick)
    data['records'].append(record)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(data,indent=2))
    print(len(data['records']),spec['y'],spec['w'],spec['k'],spec['pattern'],'100 calls PASS',flush=True)
print('PASS',len(specs),'x50 x2',flush=True)
