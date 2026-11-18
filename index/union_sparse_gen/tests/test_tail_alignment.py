# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Hand-computed masks immediately before, at, and after complete-block boundaries."""
import itertools
import json
import sys
import unittest

import torch
from golden import build_union_sparse_gen_fast


def boundary_cases():
    # Q=11 also checks query-local positions in the second union group. Only
    # the first of the final three queries explicitly selects the last KV block.
    yield from itertools.product((4, 8, 16, 128), (0, 1), (1, 2), (-1, 0, 1), (3, 11))


def expected_outputs(y, mask, multiple, delta, q, residual, capacity):
    kv = multiple*y + delta
    groups = (q+7)//8
    idx = torch.full((1, groups, capacity), -1, dtype=torch.int32)
    count = torch.zeros((1, groups), dtype=torch.int32)
    exact = torch.zeros((1, groups, capacity*y), dtype=torch.int32)
    # This fixture has just one explicit choice, made by query q-3. Build
    # expected bits token by token so boundary checks do not reuse golden code.
    explicit = (kv-1)//y
    for g in range(groups):
        members = {}
        for slot, query in enumerate(range(g*8, min(q, (g+1)*8))):
            visible = kv-q+query+1 if mask else kv
            chosen = set()
            if query == q-3 and (not residual or (explicit+1)*y <= visible):
                chosen.add(explicit)
            if residual and visible > 0 and visible % y:
                chosen.add((visible-1)//y)
            for block in chosen:
                bits = members.setdefault(block, [0]*y)
                for token in range(y):
                    if block*y+token < visible:
                        bits[token] |= 1 << slot
        blocks = sorted(members)
        count[0,g] = len(blocks)
        for rank,block in enumerate(blocks):
            idx[0,g,rank] = block
            exact[0,g,rank*y:(rank+1)*y] = torch.tensor(members[block],dtype=torch.int32)
    return idx, count, exact


def check_outputs(actual, expected, context):
    for name, a, b in zip(('unionSparseIdx', 'unionSparseCount', 'exactMask'), actual, expected):
        if not torch.equal(a, b):
            raise AssertionError((context, name, a.tolist(), b.tolist()))


class TailAlignmentTest(unittest.TestCase):
    def test_hand_computed_boundaries(self):
        for case in boundary_cases():
            y, mask, multiple, delta, q = case
            kv = multiple*y + delta
            idx = torch.full((1, q, 1), -1, dtype=torch.int32)
            count = torch.zeros((1, q), dtype=torch.int32)
            idx[0, q-3, 0], count[0, q-3] = (kv-1)//y, 1
            for residual in (0, 1):
                with self.subTest(case=case, residual=residual):
                    actual = build_union_sparse_gen_fast(
                        idx, count, block_shape=(1, y), mask_type=mask,
                        max_q_seqlen=q, max_kv_seqlen=kv, residual_block_mode=residual)
                    capacity = min(8*(1+residual), (kv+y-1)//y)
                    check_outputs(actual, expected_outputs(*case, residual, capacity), (case, residual))


def run_npu():
    from test_graph_and_aclnn import Aclnn, base_spec, direct, make_inputs, padded_reference

    torch.npu.set_device(0)
    acl = Aclnn()
    passed = 0
    for case, ordered, flags in itertools.product(boundary_cases(), (False, True), range(16)):
        y, mask, multiple, delta, q = case
        kv = multiple*y + delta
        presence = tuple(bool(flags & (1 << i)) for i in range(4))
        s = base_spec(y, presence)
        s.update(heads=1, top_k=1, q_storage=[q], q_used=[q], kv_storage=[kv], kv_used=[kv],
                 max_q_seqlen=-2**63 if presence[0] or presence[2] else q,
                 max_kv_seqlen=2**63-1 if presence[1] or presence[3] else kv,
                 mask_type=mask, is_input_idx_sorted=ordered)
        inputs, qo, eq, ek = make_inputs(s)
        inputs[0].fill_(-1)
        inputs[1].zero_()
        inputs[0][0, q-3, 0], inputs[1][0, q-3] = (kv-1)//y, 1
        for residual in (0, 1):
            s['residual_block_mode'] = residual
            expected = expected_outputs(*case, residual, 8)
            context = (case, ordered, flags, residual)
            check_outputs(padded_reference(s, inputs, qo, eq, ek, (q+7)//8, 8),
                          expected, ('CPU', context))
            check_outputs(direct(acl, s, inputs, (q+7)//8, 8, -1, -1),
                          expected, ('NPU', context))
        passed += 1
    print(json.dumps(dict(tail_alignment_pairs_passed=passed, cpu_calls=2*passed, npu_calls=2*passed,
                          comparison='all three outputs exactly equal independent hand-computed fixtures')),
          flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['--npu']:
        run_npu()
    else:
        unittest.main()
