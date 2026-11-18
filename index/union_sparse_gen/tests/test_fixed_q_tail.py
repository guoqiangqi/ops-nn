# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Partial fixed Q slots must match explicit Q prefixes, including causal positions."""
import argparse
import itertools
import json
import unittest

import torch
from golden import build_union_sparse_gen_fast, _reference_lengths


def cases(extended=True):
    geometries = ((10, 8), (17, 9))
    if extended:
        geometries += ((1, 8), (7, 8), (8, 8), (9, 8), (26, 9), (33, 17), (0, 8), (3, 2**63-1))
    for y, mask, residual, ordered, mode, (total, maximum) in itertools.product(
            (4, 8, 16, 128), (0, 1), (0, 1), (False, True), ('fixed', 'cu', 'used', 'both'), geometries):
        q = [min(maximum, total-start) for start in range(0, total, maximum)]
        b = len(q)
        yield dict(block_y=y, mask_type=mask, residual_block_mode=residual, is_input_idx_sorted=ordered,
                   heads=2, top_k=5, q_storage=q, q_used=q,
                   kv_storage=[2*y+3+i*y for i in range(b)], kv_used=[y+1+i*y for i in range(b)],
                   presence=(False, mode in ('cu', 'both'), False, mode in ('used', 'both')),
                   max_q_seqlen=maximum, max_kv_seqlen=2*y+3 if mode == 'fixed' else -2**63,
                   block_x=1, union_size=8, layout_sparse_pattern=4, seed=17)
    if extended:
        # Cover large sparse lists and many groups, exercising alternate kernel plans.
        for y, ordered, k in itertools.product((4, 8, 16, 128), (False, True), (513, 1025)):
            for residual in (0, 1):
                yield dict(block_y=y, mask_type=1, residual_block_mode=residual, is_input_idx_sorted=ordered,
                           heads=8, top_k=k, q_storage=[9, 9, 1], q_used=[9, 9, 1],
                           kv_storage=[4097*y+1]*3, kv_used=[4097*y+1]*3,
                           presence=(False, False, False, False), max_q_seqlen=9, max_kv_seqlen=4097*y+1,
                           block_x=1, union_size=8, layout_sparse_pattern=4, seed=17)


def inputs_and_expected(s):
    q, kv, used = s['q_storage'], s['kv_storage'], s['kv_used']
    total, k, h, y = sum(q), s['top_k'], s['heads'], s['block_y']
    offsets, kv_offsets = [0], [0]
    for n in q:
        offsets.append(offsets[-1]+n)
    for n in kv:
        kv_offsets.append(kv_offsets[-1]+n)
    idx = torch.full((h, total, k), -1, dtype=torch.int32)
    count = torch.zeros((h, total), dtype=torch.int32)
    for b, n in enumerate(q):
        length = used[b] if s['presence'][3] else kv[b] if s['presence'][1] else s['max_kv_seqlen']
        logical = (length+y-1)//y
        for r in range(n):
            size = min(k, (0, 1, 3, k)[(b+r)%4])
            count[:, offsets[b]+r] = size
            if size:
                values = (torch.arange(size, dtype=torch.int32)*(r+1) + b) % max(logical, 1)
                if s['is_input_idx_sorted']:
                    values = values.sort().values
                idx[:, offsets[b]+r, :size] = values
    cq = torch.tensor(offsets, dtype=torch.int64)
    ck = torch.tensor(kv_offsets, dtype=torch.int64) if s['presence'][1] else None
    uk = torch.tensor(used, dtype=torch.int32) if s['presence'][3] else None
    inputs = [idx, count, None, ck, None, uk]
    kwargs = dict(block_shape=(1,y), mask_type=s['mask_type'], max_q_seqlen=s['max_q_seqlen'],
                  max_kv_seqlen=s['max_kv_seqlen'], is_input_idx_sorted=s['is_input_idx_sorted'],
                  residual_block_mode=s['residual_block_mode'])
    expected = build_union_sparse_gen_fast(idx, count, cq, ck, None, uk, **kwargs)
    actual = build_union_sparse_gen_fast(*inputs, **kwargs)
    assert all(torch.equal(a,b) for a,b in zip(actual, expected)), ('CPU vs explicit prefix', s)
    return inputs, expected


class FixedQTailTest(unittest.TestCase):
    def test_lengths_and_slot_origins(self):
        for total, slot, offsets, lengths in ((10,8,[0,8,10],[8,2]), (17,9,[0,9,17],[9,8]),
                                             (3,2**63-1,[0,3],[3]), (0,8,[0],[])):
            self.assertEqual(_reference_lengths(total,None,None,None,None,slot,5),
                             (offsets,lengths,[5]*len(lengths)))
        with self.assertRaises(ValueError):
            _reference_lengths(10,None,torch.tensor([0,5]),None,None,8,-1)
        with self.assertRaises(ValueError):
            _reference_lengths(9,None,None,torch.tensor([4,4]),torch.tensor([5,5]),8,-1)

    def test_cpu_matches_explicit_prefix(self):
        for s in cases():
            with self.subTest(s=s):
                inputs_and_expected(s)


def run_npu(mode, start, limit):
    from test_graph_and_aclnn import Aclnn, Graph, direct, shapes
    torch.npu.set_device(0)
    graph = Graph() if mode == 'graph' else None
    acl = Aclnn() if graph is None else None
    passed = 0
    try:
        for number, s in enumerate(cases(extended=graph is None)):
            if number < start:
                continue
            if limit and passed >= limit:
                break
            b, t = len(s['q_storage']), sum(s['q_storage'])
            g, u = (t+7*b)//8, 8*(s['top_k']+s['residual_block_mode'])
            ga, ua = (0, -1) if number % 2 == 0 else (g+2, u+3)
            if ga > 0:
                g, u = ga, ua
            sh = shapes(s['heads'], g, u, s['block_y'])
            if graph:
                graph.compile(number, s, ga, ua, sh)
            inputs, exact = inputs_and_expected(s)
            expected = [torch.full(shape, -1 if i == 0 else 0, dtype=torch.int32) for i,shape in enumerate(sh)]
            eg, eu = exact[0].shape[1:]
            expected[0][:,:eg,:eu] = exact[0]
            expected[1][:,:eg] = exact[1]
            expected[2][:,:eg,:eu*s['block_y']] = exact[2]
            actual = graph.run(number, inputs, sh) if graph else direct(acl, s, inputs, g, u, 1, 1)
            for i,(a,e) in enumerate(zip(actual,expected)):
                assert torch.equal(a,e), (mode,number,i,s)
            if graph:
                assert graph.lib.UsgGraphRemove(number) == 0
            passed += 1
            if passed % 32 == 0:
                print(json.dumps(dict(mode=mode, passed=passed)), flush=True)
    finally:
        if graph:
            assert graph.lib.UsgGraphFinalize() == 0
    print(json.dumps(dict(mode=mode, fixed_q_tail_passed=passed, start=start,
                          comparison='three complete int32 outputs exactly equal explicit-Q-prefix CPU reference')), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('cpu','direct','graph'), default='cpu')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    if args.mode == 'cpu':
        unittest.main(argv=[__file__])
    else:
        run_npu(args.mode,args.start,args.limit)
