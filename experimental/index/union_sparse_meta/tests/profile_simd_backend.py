"""Short formal calls for profiler/sanitizer, with independent full comparison."""
import argparse
import json
import torch
from bench_simd_backends import prepare, provenance

p = argparse.ArgumentParser()
p.add_argument('--case', choices=('gbsa', 'stream', 'boundary', 'padding', 'single', 'empty8', 'empty16', 'empty32',
    'vector_large8', 'vector_lowcount8', 'guard_tiny', 'guard_tree', 'guard_stream', 'stream8', 'vector_y128', 'stream16', 'vector_bit31', 'vector_unaligned', 'resident', 'resident_overlap', 'resident_bit31', 'reuse', 'headwrap', 'unaligned', 'compact_tail', 'metadata', 'lowcount8', 'lowcount16'), default='gbsa')
p.add_argument('--launches', type=int, default=1)
p.add_argument('--small', action='store_true', help='One-group sanitizer workload, same K and data path')
a = p.parse_args()
specs = {
    'vector_large8': dict(y=8,w=8,k=513,pattern='large_id',h=1,q=[9],kv=[2147483647]),
    'vector_lowcount8': dict(y=8,w=8,k=513,pattern='random',h=1,q=[8],kv=[1048576],count_limit=129,seed=6103172),
    'guard_tiny': dict(y=16,w=16,k=16,pattern='random',h=1,q=[1024],kv=[16384],seed=31591),
    'guard_tree': dict(y=128,w=16,k=513,pattern='random',h=1,q=[48],kv=[16777216],count_limit=129,seed=6103172),
    'guard_stream': dict(y=8,w=16,k=513,pattern='random',h=1,q=[896],kv=[1048576],seed=61031),
    'stream8': dict(y=8,w=8,k=1025,pattern='disjoint',h=1,q=[8],kv=[1048576]),
    'vector_y128': dict(y=128,w=8,k=513,pattern='random',h=1,q=[9],kv=[131071],sq=[7],sk=[130945]),
    'stream16': dict(y=8,w=16,k=1025,pattern='disjoint',h=1,q=[16],kv=[1048576]),
    'vector_bit31': dict(y=8,w=32,k=17,pattern='large_id',h=1,q=[33],kv=[2147483647]),
    'vector_unaligned': dict(y=16,w=8,k=513,pattern='mixed',h=2,q=[11,0,9],kv=[16383,0,16401],sq=[9,0,7],sk=[16131,0,15999]),
    'gbsa': dict(y=8, w=8, k=513, pattern='random', h=1, q=[512], kv=[16384]),
    'stream': dict(y=8, w=32, k=1025, pattern='disjoint', h=1, q=[32], kv=[32*1025*8]),
    'boundary': dict(y=128, w=32, k=513, pattern='random', h=1, q=[33, 0, 35],
        kv=[513*128-1, 0, 100*128+3], sq=[31, 0, 3], sk=[65*128+1, 0, 127]),
    'padding': dict(y=16, w=32, k=513, pattern='overlap', h=1, q=[64], kv=[16384], u=8192),
    'single': dict(y=8, w=32, k=513, pattern='single', h=1, q=[32], kv=[16384]),
    'empty8': dict(y=8,w=8,k=513,pattern='empty',h=1,q=[512],kv=[65536]),
    'empty16': dict(y=8,w=16,k=513,pattern='empty',h=1,q=[1024],kv=[65536]),
    'empty32': dict(y=8,w=32,k=513,pattern='empty',h=1,q=[2048],kv=[65536]),
    'resident': dict(y=8,w=8,k=513,pattern='random',h=1,q=[512],kv=[1048576]),
    'resident_overlap': dict(y=8,w=8,k=513,pattern='overlap',h=1,q=[512],kv=[1048576]),
    'resident_bit31': dict(y=8,w=32,k=128,pattern='large_id',h=1,q=[33],kv=[2147483647]),
    'reuse': dict(y=128,w=8,k=17,pattern='mixed',h=1,q=[640],kv=[131*128-1],u=256),
    'lowcount8': dict(y=8,w=8,k=513,pattern='random',h=1,q=[512],kv=[1048576],count_limit=17,seed=6103172),
    'lowcount16': dict(y=16,w=8,k=513,pattern='random',h=1,q=[480],kv=[2097152],count_limit=17,seed=6103172),
    'metadata': dict(y=8,w=8,k=513,pattern='random',h=1,q=[0]*4096+[512],kv=[0]*4096+[16384]),
    'compact_tail': dict(y=128,w=8,k=513,pattern='random',h=1,q=[8],kv=[16384]),
    'headwrap': dict(y=8,w=32,k=17,pattern='random',h=2,q=[1281],kv=[1048576]),
    'unaligned': dict(y=16,w=32,k=129,pattern='mixed',h=2,q=[1539],kv=[16384],sq=[1281],sk=[1263]),
}
torch.set_num_threads(4)
if a.small and a.case in ('gbsa', 'resident', 'resident_overlap'):
    specs[a.case]['q'] = [8]
print(json.dumps({'provenance':provenance()}), flush=True)
public, formal, record = prepare(specs[a.case])
for _ in range(a.launches):
    formal()
torch.npu.synchronize()
print(json.dumps(record), flush=True)
