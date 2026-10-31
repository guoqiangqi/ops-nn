"""Focused diagnosis of the empty-input formal-call envelope, full outputs checked."""
import argparse
import json
from pathlib import Path
import torch
from bench_simd_backends import prepare, measure, provenance

p=argparse.ArgumentParser()
p.add_argument('--out',type=Path,required=True)
p.add_argument('--candidate',required=True)
p.add_argument('--reverse',action='store_true')
a=p.parse_args()
torch.set_num_threads(4)
widths=[8,16,32]
if a.reverse: widths.reverse()
data=dict(candidate=a.candidate,provenance=provenance(),records=[])
for w in widths:
    spec=dict(y=8,w=w,k=513,pattern='empty',h=1,q=[w*64],kv=[65536])
    public,formal,record=prepare(spec)
    record.update(formal=measure(formal),public=measure(public))
    data['records'].append(record)
    a.out.write_text(json.dumps(data,indent=2))
    print(w,record['formal']['event_us'],flush=True)
print('PASS 3',flush=True)
