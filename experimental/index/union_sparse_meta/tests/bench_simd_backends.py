"""Formal SIMD precision/performance evidence; same inputs for every candidate.

Event times include the formal ACLNN launcher and allocation; they are not pure
kernel times. Use msprof separately for kernel/pipe/core metrics.
"""
import argparse
import hashlib
import inspect
import itertools
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch_npu  # noqa: F401
# torch_npu plugins can prepend their own vendors during import. Bind this
# experiment before device initialization and before building the ACLNN bridge.
if os.getenv('USM_EXPECTED_VENDOR'):
    os.environ['ASCEND_CUSTOM_OPP_PATH'] = os.environ['USM_EXPECTED_VENDOR']
import cann_ops_nn_custom as ops


def provenance():
    vendor = Path(os.environ['USM_EXPECTED_VENDOR']).resolve()
    actual = os.environ.get('ASCEND_CUSTOM_OPP_PATH', '').split(':')
    assert actual and Path(actual[0]).resolve() == vendor, (str(vendor), actual)
    files = list(vendor.glob('op_impl/ai_core/tbe/kernel/*/union_sparse_meta/*'))
    files += [vendor/'op_impl/ai_core/tbe/op_tiling/liboptiling.so']
    assert files and all(p.is_file() for p in files)
    return dict(vendor=str(vendor), custom_opp=actual,
                sha256={str(p.relative_to(vendor)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


def prefix(values):
    return torch.tensor([0, *itertools.accumulate(values)], dtype=torch.int32)


def make_case(spec):
    y, w, k = spec['y'], spec['w'], spec['k']
    rng = np.random.default_rng(spec.get('seed', 20261031))
    qc = spec.get('q', [w + 3, 0, w - 1])
    kc = spec.get('kv', [(k + 17) * y - 1, 0, 129 * y + 3])
    sq, sk = spec.get('sq', qc), spec.get('sk', kc)
    h = spec.get('h', 2)
    idx = np.full((h, sum(qc), k), -1, dtype=np.int32)
    counts = np.zeros((h, sum(qc)), dtype=np.int32)
    qbase = 0
    mode = spec.get('pattern', 'random')
    for b, (qcap, qused, kvused) in enumerate(zip(qc, sq, sk)):
        length = (kvused + y - 1) // y
        for head in range(h):
            for row in range(qcap):
                n = k
                if mode == 'mixed':
                    n = (0, 1, k // 2, k)[(head + row + b) % 4]
                elif mode == 'empty':
                    n = 0
                elif mode == 'single' and row % w != w - 1:
                    n = 0
                n = min(n, spec.get('count_limit', k))
                if row % w >= spec.get('active_rows', w):
                    n = 0
                if row >= qused:
                    # Query padding and hidden suffix are poisoned deliberately.
                    idx[head, qbase + row] = 2147483647
                    counts[head, qbase + row] = k
                    continue
                if mode == 'overlap':
                    values = np.arange(n, dtype=np.int64) % max(1, min(17, length))
                elif mode == 'unique':
                    values = np.arange(n, dtype=np.int64) + (row % w) * max(1, n // w)
                elif mode == 'disjoint':
                    values = np.arange(n, dtype=np.int64) + (row % w) * k
                elif mode in ('switch', 'phase'):
                    values = (rng.integers(-3, length + 3, n) if row % w < w // 2 else
                              np.arange(n, dtype=np.int64) % max(1, min(7, length)))
                    if mode == 'phase':
                        values = (rng.integers(-3, length+3, n) if row < qused//2 else
                                  np.arange(n, dtype=np.int64) % max(1, min(7,length)))
                elif mode == 'large_id':
                    values = rng.integers(max(0, length - 257), length + 3, n)
                else:
                    values = rng.integers(-3, length + 3, n)
                idx[head, qbase + row, :n] = np.sort(values).astype(np.int32)
                idx[head, qbase + row, n:] = 2147483647
                counts[head, qbase + row] = n
        qbase += qcap
    return torch.from_numpy(idx), torch.from_numpy(counts), prefix(qc), prefix(kc), (
        torch.tensor(sq, dtype=torch.int32) if 'sq' in spec else None), (
        torch.tensor(sk, dtype=torch.int32) if 'sk' in spec else None)


def reference(args, spec, capacity, stats=None):
    """Independent per-query bit accumulation; no causal partition formula."""
    idx, count, cq, ck, sq, sk = args
    y, w = spec['y'], spec['w']
    qlens = sq.tolist() if sq is not None else torch.diff(cq).tolist()
    klens = sk.tolist() if sk is not None else torch.diff(ck).tolist()
    groups = sum((q + w - 1) // w for q in qlens)
    h = idx.shape[0]
    out_idx = np.full((h, groups, capacity), -1, dtype=np.int32)
    out_count = np.zeros((h, groups), dtype=np.int32)
    out_mask = np.zeros((h, groups, capacity * y), dtype=np.uint32)
    ix, ct = idx.numpy(), count.numpy()
    distinct, active, entries = [], [], 0
    for head in range(h):
        group = 0
        for request, (q, kv) in enumerate(zip(qlens, klens)):
            for start in range(0, q, w):
                row_ids = []
                for r in range(min(w, q - start)):
                    row = int(cq[request]) + start + r
                    values = ix[head, row, :int(ct[head, row])]
                    entries += max(0, min(int(ct[head,row]), idx.shape[-1]))
                    row_ids.append(set(int(v) for v in values if 0 <= v < (kv + y - 1) // y))
                distinct.append(sum(map(len,row_ids)))
                active.append(sum(bool(v) for v in row_ids))
                union = sorted(set().union(*row_ids))
                out_idx[head, group, :len(union)] = union
                out_count[head, group] = len(union)
                positions = np.asarray(union, dtype=np.int64)[:, None] * y + np.arange(y)
                masks = np.zeros(positions.shape, dtype=np.uint32)
                for r, selected in enumerate(row_ids):
                    selected_mask = np.asarray([v in selected for v in union], dtype=np.bool_)[:, None]
                    keep = selected_mask & (positions < kv) & (positions <= kv - q + start + r)
                    masks |= np.where(keep, np.uint32(1 << r), np.uint32(0))
                out_mask[head, group, :len(union) * y] = masks.reshape(-1)
                group += 1
    if stats is not None:
        stats.update(E_effective=entries, D_row_unique=sum(distinct),
            D_group_min=min(distinct,default=0), D_group_max=max(distinct,default=0),
            active_rows_min=min(active,default=0), active_rows_max=max(active,default=0))
    return out_idx, out_count, out_mask.view(np.int32)


def prepare(spec):
    args = make_case(spec)
    idx, count, cq, ck, sq, sk = args
    ql = sq.tolist() if sq is not None else torch.diff(cq).tolist()
    kl = sk.tolist() if sk is not None else torch.diff(ck).tolist()
    length = max(1, max(((v + spec['y'] - 1) // spec['y'] for v in kl), default=0))
    capacity = spec.get('u', min(spec['w'] * spec['k'], length))
    groups = sum((q + spec['w'] - 1) // spec['w'] for q in ql)
    gpu_idx, gpu_count = idx.npu(), count.npu()
    public = lambda: ops.union_sparse_meta(gpu_idx, gpu_count, cq, ck, sq, sk,
        block_y=spec['y'], union_size=spec['w'], max_union_sparse_count=capacity)
    # Formal C++ extension/ACLNN entry with metadata already on device. This
    # isolates CPU wrapper metadata validation/copies from the launcher window.
    metadata = [t.npu() if t is not None else None for t in (cq, ck, sq, sk)]
    formal = lambda: torch.ops.cann_ops_nn.union_sparse_meta_launch(
        gpu_idx, gpu_count, *metadata, 1, spec['y'], spec['w'], True, capacity, groups, length)
    stats = {}
    cache = os.getenv('USM_GOLDEN_CACHE')
    if cache:
        digest = hashlib.sha256(inspect.getsource(reference).encode())
        digest.update(json.dumps(dict(spec=spec,capacity=capacity,numpy=np.__version__),sort_keys=True).encode())
        for tensor in args:
            digest.update(str(None if tensor is None else tuple(tensor.shape)).encode())
            if tensor is not None: digest.update(tensor.numpy().tobytes())
        cache_key = digest.hexdigest()
        folder = Path(cache);folder.mkdir(parents=True,exist_ok=True)
        path = folder/(cache_key+'.npz')
        if path.exists():
            with np.load(path,allow_pickle=False) as stored:
                expected = tuple(stored['arr'+str(i)] for i in range(3))
                stats = json.loads(str(stored['stats'].item()))
        else:
            expected = reference(args,spec,capacity,stats)
            temporary = folder/(cache_key+'.'+str(os.getpid())+'.npz')
            np.savez(temporary,**{'arr'+str(i):v for i,v in enumerate(expected)},stats=json.dumps(stats))
            os.replace(temporary,path)
        stats['golden_cache_key'] = cache_key
    else:
        expected = reference(args,spec,capacity,stats)
    assert all(v.dtype==np.int32 for v in expected)
    assert [v.shape for v in expected]==[(idx.shape[0],groups,capacity),(idx.shape[0],groups),
        (idx.shape[0],groups,capacity*spec['y'])]
    tick = time.perf_counter()
    got = public()
    torch.npu.synchronize()
    first_public_us = (time.perf_counter()-tick)*1e6
    for actual, want in zip(got, expected):
        assert actual.dtype == torch.int32
        np.testing.assert_array_equal(actual.cpu().numpy(), want)
    tick = time.perf_counter()
    got = formal()
    torch.npu.synchronize()
    first_formal_us = (time.perf_counter()-tick)*1e6
    for actual, want in zip(got, expected):
        np.testing.assert_array_equal(actual.cpu().numpy(), want)
    union_count = int(expected[1].astype(np.int64).sum())
    output_bytes = 4 * idx.shape[0] * groups * (capacity * (1 + spec['y']) + 1)
    record = dict(spec=spec, E=int(count.sum()), actual_union_count=union_count,
        U=capacity, G=groups, output_bytes=output_bytes,
        padding_ratio=1-union_count/max(1, idx.shape[0]*groups*capacity), precision=True,
        first_public_wall_us=first_public_us, first_formal_wall_us=first_formal_us, **stats)
    return public, formal, record


def precision_cases():
    for y, w, k, pattern in itertools.product((8, 16, 128), (8, 16, 32),
            (16, 17, 128, 129, 512, 513, 1025), ('random', 'overlap', 'mixed', 'single', 'switch')):
        yield dict(y=y, w=w, k=k, pattern=pattern)
    for y, w in itertools.product((8, 16, 128), (8, 16, 32)):
        yield dict(y=y, w=w, k=513, pattern='disjoint', h=1, q=[w], kv=[w*513*y], u=w*513+3)
        yield dict(y=y, w=w, k=129, pattern='random', q=[w+3, 0, w+1],
            kv=[129*y-1, 0, 511*y+3], sq=[w+1, 0, 3], sk=[65*y+1, 0, y-1])
        yield dict(y=y, w=w, k=513, pattern='empty', q=[w, w], kv=[100*y, 100*y], sq=[0, 0])
        yield dict(y=y, w=w, k=513, pattern='random', h=1,
            q=[0 if b % 3 == 0 else 1 for b in range(4097)], kv=[y]*4097)
    for y, w in itertools.product((8, 16), (8, 16, 32)):
        yield dict(y=y, w=w, k=513, pattern='large_id', h=1, q=[w+1], kv=[2147483647])


def strided_cases():
    for y,w,pattern in itertools.product((8,16,128),(8,16,32),('random','mixed')):
        yield dict(y=y,w=w,k=513,pattern=pattern,h=2,q=[w*48+3],kv=[1024*y],
            sq=[w*40+1],sk=[79*y-1],seed=6103140)
    for y,w in itertools.product((8,16,128),(8,16,32)):
        yield dict(y=y,w=w,k=17,pattern='random',h=2,q=[w*40+1],kv=[131072*y],seed=6103141)


def count_guard_cases():
    for y,w,k in itertools.product((8,16,128),(8,16,32),(512,513)):
        u=w*k
        g=max(1,min(64,(16*1024*1024)//(4*(u*(y+1)+1))))
        for limit in (17,129,257):
            yield dict(y=y,w=w,k=k,pattern='random',h=1,q=[w*g],
                kv=[131072*y],seed=6103172,count_limit=limit)
        if w == 8:
            for extra in (dict(pattern='mixed'),dict(pattern='overlap',count_limit=129),
                          dict(pattern='random',active_rows=2)):
                yield dict(y=y,w=w,k=k,h=1,q=[w*g],kv=[131072*y],seed=6103172,**extra)


def perf_cases():
    # A held-out seed and abrupt within-group distribution switch guard dispatch.
    for y, w, k, pattern in itertools.product((8,16,128), (8,16,32), (512,513),
            ('random','overlap','unique','switch')):
        yield dict(y=y,w=w,k=k,pattern=pattern,h=1,q=[w*64],kv=[16384],seed=99137)
    for w in (8,16,32):
        yield dict(y=8,w=w,k=513,pattern='random',h=1,q=[w],kv=[16384])
        yield dict(y=8,w=w,k=513,pattern='empty',h=1,q=[w*64],kv=[65536])
        yield dict(y=8,w=w,k=513,pattern='random',h=1,q=[w*64],kv=[65536])
        yield dict(y=8,w=w,k=513,pattern='random',h=1,q=[w]*257,kv=[16384]*257)
    # The priority GBSA packed shape, with overlapping and random top-k.
    for pattern in ('random','overlap','switch'):
        yield dict(y=8,w=8,k=513,pattern=pattern,h=1,q=[16384],kv=[16384])


def measure(fn):
    for _ in range(5): fn()
    torch.npu.synchronize()
    result, wall = [], []
    for _ in range(3):
        start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        tick = time.perf_counter()
        start.record()
        for _ in range(50): fn()
        end.record(); end.synchronize()
        result.append(start.elapsed_time(end)*1000/50)
        wall.append((time.perf_counter()-tick)*1e6/50)
    return dict(event_us=result, event_median_us=statistics.median(result), wall_us=wall,
        wall_median_us=statistics.median(wall))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--suite', choices=('precision','perf'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--candidate', required=True)
    parser.add_argument('--reverse', action='store_true')
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--kind', choices=('main','edge','strided','all'), default='all')
    parser.add_argument('--case-set', choices=('all','gbsa','priority-small','guards','heldout','complete','fallback','final-candidates','count-guards','acceptance'), default='all')
    options = parser.parse_args()
    torch.set_num_threads(4)
    cases = list(precision_cases() if options.suite == 'precision' else perf_cases())
    if options.suite == 'perf':
        guards = [dict(y=y,w=w,k=k,pattern='random',h=1,q=[w*64],kv=[16384],seed=31591)
                  for y,w,k in itertools.product((8,16,128),(8,16,32),(16,17,128,129,1025))]
        heldout = [dict(y=8,w=w,k=k,pattern=pattern,h=1,q=[w*64],kv=[16384],seed=seed)
                   for w,k,pattern,seed in itertools.product((8,16,32),(512,513),('random','phase'),(42,71071))]
        fallback = []
        for y,w,k,pattern in itertools.product((8,16,128),(8,16,32),(128,512,513),('random','overlap','disjoint')):
            # Large L cannot fit the bounded table. Limit only the benchmark's
            # output footprint, not any supported public shape or algorithm.
            u = min(w*k, 131072)
            g = max(1, min(64, (16*1024*1024)//(4*(u*(y+1)+1))))
            fallback.append(dict(y=y,w=w,k=k,pattern=pattern,h=1,q=[w*g],kv=[131072*y],seed=61031))
        if options.case_set == 'gbsa':
            cases = [c for c in cases if c['y'] == 8 and c['w'] == 8 and len(c['q']) == 1]
        elif options.case_set == 'priority-small':
            cases = cases[:8]
        elif options.case_set == 'guards':
            cases = guards
        elif options.case_set == 'heldout':
            cases = heldout
        elif options.case_set == 'complete':
            cases += guards + heldout
        elif options.case_set == 'fallback':
            cases = fallback
        elif options.case_set == 'final-candidates':
            cases += guards + heldout + fallback
        elif options.case_set == 'count-guards':
            cases=list(count_guard_cases())
        elif options.case_set == 'acceptance':
            cases += guards + heldout + fallback + list(count_guard_cases())
    if options.suite == 'precision':
        if options.kind == 'all': cases += list(strided_cases())
        elif options.kind == 'strided': cases=list(strided_cases())
        elif options.kind == 'main': cases=cases[:315]
        else: cases=cases[315:357]
    cases = [c for i,c in enumerate(cases) if i % options.shards == options.shard]
    if options.reverse: cases.reverse()
    data = dict(candidate=options.candidate,suite=options.suite,reverse=options.reverse,
        provenance=provenance(),
        harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        device=torch.npu.get_device_name(0),physical=os.getenv('ASCEND_RT_VISIBLE_DEVICES'),
        timing='formal launcher/allocation event; public wrapper wall separately', records=[])
    options.out.parent.mkdir(parents=True, exist_ok=True)
    for i, spec in enumerate(cases):
        public, formal, result = prepare(spec)
        if options.suite == 'perf':
            result['formal'] = measure(formal)
            result['public'] = measure(public)
        data['records'].append(result)
        options.out.write_text(json.dumps(data,indent=2))
        print(f"{i+1}/{len(cases)} {spec['y']}/{spec['w']}/{spec['k']} {spec['pattern']} OK", flush=True)
    print('PASS',len(cases),flush=True)

if __name__ == '__main__':
    main()
