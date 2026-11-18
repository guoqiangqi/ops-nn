# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Real GE inference before input data, and output-authoritative ACLNN execution.

The shared golden owns all arithmetic. This test only pads its exact outputs to
the inferred/caller-provided shape. It refuses to discard any valid union block.
"""
import argparse
import ctypes as C
import itertools
import json
import os
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

sys.path.insert(0, str(Path(__file__).parent / 'atk'))
from generate_cases import BLOCK_Y, base_spec
from executor_union_sparse_gen import Aclnn, make_inputs, reference


def shapes(h, g, u, y):
    return [(h, g, u), (h, g), (h, g, u*y)]


def padded_reference(s, inputs, qo, eq, ek, g, u):
    exact = reference(s, inputs, qo, eq, ek)
    assert exact[0].shape[1] <= g
    assert not exact[1].numel() or int(exact[1].max()) <= u
    result = [torch.full(sh, -1 if i == 0 else 0, dtype=torch.int32)
              for i, sh in enumerate(shapes(s['heads'], g, u, s['block_y']))]
    n, take = exact[0].shape[1], min(u, exact[0].shape[2])
    result[0][:, :n, :take] = exact[0][:, :, :take]
    result[1][:, :n] = exact[1]
    result[2][:, :n, :take*s['block_y']] = exact[2][:, :, :take*s['block_y']]
    return result


def direct(acl, s, inputs, g, u, ga, ua, poison=-777):
    data = [None if t is None else t.npu() for t in inputs]
    out = [torch.full(sh, poison, dtype=torch.int32, device='npu')
           for sh in shapes(s['heads'], g, u, s['block_y'])]
    torch.npu.synchronize()  # Test producer synchronization, outside the operator.
    desc = [acl.descriptor(t) for t in data+out]
    block = (C.c_int64*2)(1, s['block_y'])
    array = acl.meta.aclCreateIntArray(block, 2)
    ws, executor = C.c_uint64(), C.c_void_p()
    try:
        args = desc[:6] + [array, 8, s['mask_type'], s['max_q_seqlen'], s['max_kv_seqlen'],
                           4, s['is_input_idx_sorted'], s['residual_block_mode'], ga, ua] + desc[6:]
        status = acl.lib.aclnnUnionSparseGenGetWorkspaceSize(*args, C.byref(ws), C.byref(executor))
        assert status == 0, ('GetWorkspaceSize', status, s, g, u, ga, ua)
        workspace = torch.empty((ws.value,), dtype=torch.uint8, device='npu')
        status = acl.lib.aclnnUnionSparseGen(workspace.data_ptr(), ws.value, executor,
                                           torch.npu.current_stream().npu_stream)
        assert status == 0, ('Execute', status)
        torch.npu.synchronize()
        return [t.cpu() for t in out]
    finally:
        acl.meta.aclDestroyIntArray(array)
        for d in desc:
            if d:
                acl.meta.aclDestroyTensor(d)


class Graph:
    def __init__(self):
        self.lib = C.CDLL(os.environ['USG_GRAPH_LIB'], mode=C.RTLD_GLOBAL)
        p, i, u = C.c_void_p, C.c_int64, C.c_uint64
        self.lib.UsgGraphCompile.argtypes = [C.c_uint32, C.POINTER(i)]
        self.lib.UsgGraphRun.argtypes = [C.c_uint32, C.POINTER(p), C.POINTER(p), C.POINTER(u), C.POINTER(i)]
        assert self.lib.UsgGraphInit() == 0

    def compile(self, case_id, s, ga, ua, expected):
        flags = sum(int(v) << n for n, v in enumerate(s['presence']))
        params = (C.c_int64*13)(s['heads'], sum(s['q_storage']), s['top_k'], len(s['q_storage']),
                               flags, s['block_y'], s['mask_type'], s['is_input_idx_sorted'],
                               s['residual_block_mode'], s['max_q_seqlen'], s['max_kv_seqlen'], ga, ua)
        # No input tensor or pointer exists at this point; only shape metadata.
        assert self.lib.UsgGraphCompile(case_id, params) == 0, ('GE compile', case_id, s)

    def run(self, case_id, inputs, output_shapes):
        data = [t.npu() for t in inputs if t is not None]
        out = [torch.empty(sh, dtype=torch.int32) for sh in output_shapes]
        torch.npu.synchronize()
        pointers = (C.c_void_p*len(data))(*(t.data_ptr() for t in data))
        result = (C.c_void_p*3)(*(t.data_ptr() for t in out))
        sizes = (C.c_uint64*3)(*(t.numel()*4 for t in out))
        inferred = (C.c_int64*8)()
        assert self.lib.UsgGraphRun(case_id, pointers, result, sizes, inferred) == 0, ('GE run', case_id)
        assert list(inferred) == [d for sh in output_shapes for d in sh], (list(inferred), output_shapes)
        return out


def matrix():
    for n, (y, mask, residual, ordered, flags, profile) in enumerate(itertools.product(
            BLOCK_Y, (0, 1), (0, 1), (False, True), range(16), ('aligned', 'unaligned', 'mixed_zero'))):
        presence = tuple(bool(flags & (1 << i)) for i in range(4))
        s = base_spec(y, presence, profile)
        s.update(mask_type=mask, residual_block_mode=residual, is_input_idx_sorted=ordered,
                 max_q_seqlen=-2**63 if presence[0] or presence[2] else max(s['q_storage']),
                 max_kv_seqlen=2**63-1 if presence[1] or presence[3] else max(s['kv_storage']))
        # Cycle automatic/explicit G and U independently, including large padding.
        automatic_g = (sum(s['q_storage']) + 7*len(s['q_storage']))//8
        ga = (0, -1, -2**63, automatic_g+2)[n%4]
        ua = (0, s['top_k']*8+17, -2**63, -1)[(n//4)%4]
        g, u = (automatic_g if ga <= 0 else ga), ((s['top_k']+residual)*8 if ua <= 0 else ua)
        yield s, ga, ua, g, u


def extra_cases():
    # Exercise inferred residual capacity with >8*K distinct IDs, and no explicit
    # input at all. Both cases must insert tails before union and mask writeback.
    for y, mask, ordered, flags, empty in itertools.product(
            BLOCK_Y, (0, 1), (False, True), (0, 3, 12, 15), (False, True)):
        presence = tuple(bool(flags & (1 << i)) for i in range(4))
        s = base_spec(y, presence)
        s.update(q_storage=[8], q_used=[8], kv_storage=[17*y+1], kv_used=[17*y+1],
                 max_q_seqlen=8, max_kv_seqlen=17*y+1, top_k=1, heads=1,
                 mask_type=mask, residual_block_mode=1, is_input_idx_sorted=ordered,
                 residual_fixture='empty' if empty else 'full')
        yield s, 0, 0, 1, 16
    # Candidate IDs well above output capacity must not be filtered by capacity.
    for y, ordered, residual, k in itertools.product(BLOCK_Y, (False, True), (0, 1), (1, 513, 1025)):
        s = base_spec(y, (True, True, True, True))
        s.update(q_storage=[8, 8], q_used=[8, 0], kv_storage=[4097*y+1]*2, kv_used=[4097*y+1]*2,
                 top_k=k, heads=1, mask_type=0, residual_block_mode=residual, is_input_idx_sorted=ordered)
        yield s, 0, 8*(k+residual)+19, 3, 8*(k+residual)+19
    for presence in ((False, False, False, False), (False, True, False, False), (True, True, True, True)):
        s = base_spec(4, presence)
        s.update(q_storage=[0, 0, 0] if any(presence) else [], q_used=[0, 0, 0],
                 kv_storage=[0, 0, 0] if any(presence) else [], kv_used=[0, 0, 0],
                 max_q_seqlen=0, max_kv_seqlen=0)
        yield s, 0, 0, (7*len(s['q_storage']))//8, s['top_k']*8


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('graph', 'direct'), required=True)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--start', type=int, default=0)
    args = parser.parse_args()
    torch.npu.set_device(0)
    graph = Graph() if args.mode == 'graph' else None
    acl = Aclnn() if args.mode == 'direct' else None
    passed = repeat = 0
    for case_id, (s, ga, ua, g, u) in enumerate(itertools.chain(matrix(), extra_cases())):
        if case_id < args.start:
            continue
        if args.limit and passed >= args.limit:
            break
        sh = shapes(s['heads'], g, u, s['block_y'])
        if graph:
            graph.compile(case_id, s, ga, ua, sh)
        inputs, qo, eq, ek = make_inputs(s)
        if 'residual_fixture' in s:
            inputs[0][0, :, 0] = torch.arange(8, dtype=torch.int32)
            inputs[1].fill_(0 if s['residual_fixture'] == 'empty' else 1)
        expected = padded_reference(s, inputs, qo, eq, ek, g, u)
        if graph:
            actual = graph.run(case_id, inputs, sh)
        else:
            # Both scalar hints deliberately disagree with caller output shapes.
            hint_g, hint_u = ((-2**63, 0), (0, 2**63-1), (1, 1), (g+97, u+97))[case_id%4]
            actual = direct(acl, s, inputs, g, u, hint_g, hint_u)
        for i, (a, b) in enumerate(zip(actual, expected)):
            assert torch.equal(a, b), ('accuracy', args.mode, case_id, i, s, a, b)
        passed += 1
        if graph and s['presence'][2] and case_id%8 == 4:
            # Reuse the compiled graph with entirely different effective lengths.
            changed = dict(s, q_used=[0]*len(s['q_used']))
            inputs, qo, eq, ek = make_inputs(changed)
            expected = padded_reference(changed, inputs, qo, eq, ek, g, u)
            actual = graph.run(case_id, inputs, sh)
            assert all(torch.equal(a, b) for a, b in zip(actual, expected)), ('reused', case_id)
            repeat += 1
        if graph:
            assert graph.lib.UsgGraphRemove(case_id) == 0
        print(json.dumps(dict(mode=args.mode, case=case_id, passed=passed, reused=repeat)), flush=True)
    if graph:
        assert graph.lib.UsgGraphFinalize() == 0
    print(json.dumps(dict(mode=args.mode, precision_passed=passed, reused_graph_passed=repeat,
                          comparison='all three int32 outputs exactly equal, including padding')), flush=True)


if __name__ == '__main__':
    main()
