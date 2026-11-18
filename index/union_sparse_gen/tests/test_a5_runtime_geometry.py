# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Check runtime KV bounds, type boundaries and device algorithm fallbacks.

Graph mode reuses one compiled graph while changing length values. Expected
outputs come only from golden.py; poison verifies every unused output element.
The dispatch fixtures also support repeated execution and mssanitizer.
"""
import argparse
import itertools
import json
from pathlib import Path

import torch

from test_graph_and_aclnn import Aclnn, Graph, base_spec, direct, make_inputs, padded_reference, shapes
from test_legacy_equivalence import digest


def fixture(y, mask, family, length, k=9, batch=3):
    s = base_spec(y, (True, family in ('cu', 'both'), True, family in ('used', 'both')))
    q = [9, 7, 0] if batch == 3 else [9]*batch
    s.update(heads=2, top_k=k, mask_type=mask, residual_block_mode=0,
             is_input_idx_sorted=True, q_storage=q, q_used=q,
             kv_storage=[length]*batch, kv_used=[length]*batch,
             max_q_seqlen=-(2**63), max_kv_seqlen=length if family == 'fixed' else 2**63-1,
             seed=20261118, io='contiguous')
    return s


def matrix():
    for y, mask, family in itertools.product((4, 8, 16, 128), (0, 1), ('cu', 'used', 'both', 'fixed')):
        for length in (0, y-1, y, 4097*y-1, 2**31-y-9, 2**31-y-8, 2**31-1, 2**31+1):
            if family in ('used', 'both') and length >= 2**31:
                continue
            yield fixture(y, mask, family, length)
        if family == 'both':
            s = fixture(y, mask, family, 4097*y-1)
            s['kv_storage'] = [2**31+1]*3
            yield s  # seqUsedKV must override the much larger CU differences.


def dispatch_cases():
    for mask in (0, 1):
        for label, length, k, batch in (
                ('ordered_i32', 4097*128-1, 9, 3),
                ('ordered_i64', 2**31+1, 9, 3),
                ('packed', 4097*128-1, 513, 3),
                ('packed_fallback_i32', 1000000*128-1, 513, 3),
                ('packed_fallback_i64', 2**31+1, 513, 3),
                ('many_batches', 4097*128-1, 9, 129)):
            s = fixture(128, mask, 'cu', length, k, batch)
            s['dispatch_fixture'] = label
            yield s


def check(acl, s, repeat):
    inputs, qo, eq, ek = make_inputs(s)
    g = sum((v+7)//8 for v in eq)+1
    u = s['top_k']*8+11
    expected = padded_reference(s, inputs, qo, eq, ek, g, u)
    for i in range(repeat):
        actual = direct(acl, s, inputs, g, u, -(2**63), 1,
                        poison=(-777, -(2**31), 2**31-1)[i%3])
        assert all(torch.equal(a, b) for a, b in zip(actual, expected)), (s, i)
    return dict(spec=s, repeat=repeat, output_sha=digest(actual), cpu_equal=True)


def graph_checks():
    graph = Graph()
    rows = []
    for case_id, mask in enumerate((0, 1)):
        template = fixture(128, mask, 'cu', 4097*128-1, 513)
        g, u = 4, 8*513+11
        sh = shapes(template['heads'], g, u, 128)
        graph.compile(case_id, template, g, u, sh)
        for length in (4097*128-1, 2**31+1, 1000000*128-1, 4097*128-1):
            s = fixture(128, mask, 'cu', length, 513)
            inputs, qo, eq, ek = make_inputs(s)
            expected = padded_reference(s, inputs, qo, eq, ek, g, u)
            actual = graph.run(case_id, inputs, sh)
            assert all(torch.equal(a, b) for a, b in zip(actual, expected)), (mask, length)
            rows.append(dict(mask=mask, length=length, cpu_equal=True))
        assert graph.lib.UsgGraphRemove(case_id) == 0
    assert graph.lib.UsgGraphFinalize() == 0
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('direct', 'dispatch', 'graph'), default='direct')
    parser.add_argument('--repeat', type=int, default=1)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    assert args.repeat > 0
    torch.npu.set_device(0)
    if args.mode == 'graph':
        rows = graph_checks()
    else:
        acl = Aclnn()
        cases = dispatch_cases() if args.mode == 'dispatch' else itertools.chain(matrix(), dispatch_cases())
        rows = [check(acl, s, args.repeat) for s in cases]
    Path(args.output).write_text(json.dumps(rows, indent=2))
    print(json.dumps(dict(mode=args.mode, cases=len(rows), repeat=args.repeat, passed=True)))


if __name__ == '__main__':
    main()
