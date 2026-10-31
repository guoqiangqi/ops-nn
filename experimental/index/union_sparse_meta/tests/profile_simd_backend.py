"""Short formal calls for profiler/sanitizer, with independent full comparison."""
import argparse
import json
import torch
from bench_simd_backends import prepare, provenance

p = argparse.ArgumentParser()
p.add_argument('--case', choices=('gbsa', 'stream', 'boundary', 'padding', 'single', 'empty8', 'empty16'), default='gbsa')
p.add_argument('--launches', type=int, default=1)
p.add_argument('--small', action='store_true', help='One-group sanitizer workload, same K and data path')
a = p.parse_args()
specs = {
    'gbsa': dict(y=8, w=8, k=513, pattern='random', h=1, q=[512], kv=[16384]),
    'stream': dict(y=8, w=32, k=1025, pattern='disjoint', h=1, q=[32], kv=[32*1025*8]),
    'boundary': dict(y=128, w=32, k=513, pattern='random', h=1, q=[33, 0, 35],
        kv=[513*128-1, 0, 100*128+3], sq=[31, 0, 3], sk=[65*128+1, 0, 127]),
    'padding': dict(y=16, w=32, k=513, pattern='overlap', h=1, q=[64], kv=[16384], u=8192),
    'single': dict(y=8, w=32, k=513, pattern='single', h=1, q=[32], kv=[16384]),
    'empty8': dict(y=8,w=8,k=513,pattern='empty',h=1,q=[512],kv=[65536]),
    'empty16': dict(y=8,w=16,k=513,pattern='empty',h=1,q=[1024],kv=[65536]),
}
torch.set_num_threads(4)
if a.small and a.case == 'gbsa':
    specs[a.case]['q'] = [8]
print(json.dumps({'provenance':provenance()}), flush=True)
public, formal, record = prepare(specs[a.case])
for _ in range(a.launches):
    formal()
torch.npu.synchronize()
print(json.dumps(record), flush=True)
