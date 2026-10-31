"""Short formal calls for profiler/sanitizer, with independent full comparison."""
import argparse
import json
import torch
from bench_simd_backends import prepare

p = argparse.ArgumentParser()
p.add_argument('--case', choices=('gbsa', 'stream', 'boundary', 'padding', 'single'), default='gbsa')
p.add_argument('--launches', type=int, default=1)
a = p.parse_args()
specs = {
    'gbsa': dict(y=8, w=8, k=513, pattern='random', h=1, q=[512], kv=[16384]),
    'stream': dict(y=8, w=32, k=1025, pattern='disjoint', h=1, q=[32], kv=[32*1025*8]),
    'boundary': dict(y=128, w=32, k=513, pattern='random', h=1, q=[33, 0, 35],
        kv=[513*128-1, 0, 100*128+3], sq=[31, 0, 3], sk=[65*128+1, 0, 127]),
    'padding': dict(y=16, w=32, k=513, pattern='overlap', h=1, q=[64], kv=[16384], u=8192),
    'single': dict(y=8, w=32, k=513, pattern='single', h=1, q=[32], kv=[16384]),
}
torch.set_num_threads(4)
public, formal, record = prepare(specs[a.case])
for _ in range(a.launches):
    formal()
torch.npu.synchronize()
print(json.dumps(record), flush=True)
