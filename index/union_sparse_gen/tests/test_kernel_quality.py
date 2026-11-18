# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Real-kernel determinism, sanitizer fixtures and old/new performance inputs.

Run each binary version in a separate process. Performance mode emits the exact
launch order for joining with msprof UnionSparseGen kernel durations; Python wall
time includes allocation/transfers and is deliberately not reported as latency.
Expected keys are assertions on collected host tiling logs, not proof of dispatch
by themselves. A5 keys 16/32 require unsupported unionSize values and are excluded.
"""
import argparse
import json
from pathlib import Path

import torch

from test_graph_and_aclnn import Aclnn, base_spec, make_inputs, padded_reference, direct
from test_legacy_equivalence import FAMILIES, present, digest, call
from executor_union_sparse_gen import geometry, reference


def key_cases(arch):
    keys = (0, 8, 108, 1, 2) if arch == 'a2' else (0, 1, 2)
    for key in keys:
        y = {8: 4, 108: 8, 1: 16}.get(key, 128)
        fixed_kv = key == 1
        s = base_spec(y, (True, not fixed_kv, True, not fixed_kv))
        s.update(heads=2, top_k=64 if key in (8, 108) else 9,
                 q_storage=[9, 7, 3], q_used=[7, 5, 1],
                 kv_storage=[257*y-1]*3, kv_used=[257*y-1]*3,
                 max_q_seqlen=-(2**63), max_kv_seqlen=65*y-1 if fixed_kv else 2**63-1,
                 mask_type=1, residual_block_mode=int(key in (1,2)),
                 is_input_idx_sorted=key not in (1,2), seed=20261118+key,
                 expected_key=key)
        yield s


def performance_cases(extended=False):
    # All cases obey the original public contract. Inputs and output descriptors
    # are identical for both versions, including original G/L scalar hints.
    for n, (h, q, k, blocks) in enumerate(((1,8,1,17), (2,33,9,257),
            (8,256,9,257), (2,33,64,4097), (8,256,64,4097),
            (2,33,129,4097), (2,33,513,4097), (2,33,1025,8193))):
        families = [(qf,kf) for qf in FAMILIES for kf in FAMILIES] if n == 1 else [('both','both')]
        for qf, kf in families:
            for mask in (0, 1):
                s = base_spec(128, present(qf,kf))
                s.update(id=f'{n}_{qf}_{kf}_{mask}', heads=h, top_k=k, q_storage=[q], q_used=[q],
                         kv_storage=[blocks*128-1], kv_used=[blocks*128-1], mask_type=mask,
                         max_q_seqlen=q if qf == 'used' else -1, max_kv_seqlen=-1,
                         seed=20261118+2*n+mask, io='contiguous')
                yield s
    if extended:
        # Device-side metadata inspection and table fallback must also scale
        # beyond the single-batch resident domains of the original fixtures.
        for batch in (8, 129, 1024):
            for mask in (0, 1):
                s = base_spec(128, present('both', 'both'))
                s.update(id=f'batch{batch}_{mask}', heads=1, top_k=9,
                         q_storage=[1]*batch, q_used=[1]*batch,
                         kv_storage=[257*128-1]*batch, kv_used=[257*128-1]*batch,
                         mask_type=mask, max_q_seqlen=-1, max_kv_seqlen=-1,
                         seed=20261118+mask, io='contiguous')
                yield s
        for blocks in (1000000, 2**24+3):
            for mask in (0, 1):
                s = base_spec(128, present('cu', 'cu'))
                s.update(id=f'domain{blocks}_{mask}', heads=2, top_k=513,
                         q_storage=[33], q_used=[33], kv_storage=[blocks*128-1],
                         kv_used=[blocks*128-1], mask_type=mask,
                         max_q_seqlen=-1, max_kv_seqlen=-1,
                         seed=20261118+mask, io='contiguous')
                yield s


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('determinism', 'sanitizer', 'performance'), required=True)
    parser.add_argument('--arch', choices=('a2', 'a5'), required=True)
    parser.add_argument('--key', type=int)
    parser.add_argument('--repeat', type=int, default=100)
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--output', required=True)
    parser.add_argument('--extended-performance', action='store_true')
    args = parser.parse_args()
    assert args.repeat > 0 and args.warmup >= 0
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.npu.set_device(0)
    acl = Aclnn()
    rows = []
    if args.mode == 'performance':
        for s in performance_cases(args.extended_performance):
            inputs, qo, eq, ek = make_inputs(s)
            expected = reference(s, inputs, qo, eq, ek)
            for iteration in range(args.warmup+args.repeat):
                actual = call(acl, s, inputs, eq, ek)
                assert all(torch.equal(a,b) for a,b in zip(actual,expected)), s
            row = dict(spec=s, input_sha=digest(inputs), output_sha=digest(actual),
                       warmup=args.warmup, samples=args.repeat)
            rows.append(row)
            print(json.dumps(row), flush=True)
    else:
        specs = [s for s in key_cases(args.arch) if args.key is None or s['expected_key'] == args.key]
        assert specs, 'No reachable key selected'
        for s in specs:
            inputs, qo, eq, ek = make_inputs(s)
            _, g, _ = geometry(s, eq, ek)
            g, u = g+1, 8*(s['top_k']+s['residual_block_mode'])+3
            expected = padded_reference(s, inputs, qo, eq, ek, g, u)
            first = None
            repeats = 1 if args.mode == 'sanitizer' else args.repeat
            print(json.dumps(dict(begin_key=s['expected_key'], mode=args.mode)), flush=True)
            for iteration in range(repeats):
                poison = (-777, -(2**31), 2**31-1)[iteration%3]
                actual = direct(acl, s, inputs, g, u, -1, 1, poison=poison)
                assert all(torch.equal(a,b) for a,b in zip(actual,expected)), (s, iteration)
                current = digest(actual)
                if first is None:
                    first = current
                assert current == first, ('nondeterministic', s, iteration)
            row = dict(spec=s, input_sha=digest(inputs), output_sha=first, repeats=repeats,
                       full_outputs_equal=True, output_poison_variants=min(repeats,3))
            rows.append(row)
            print(json.dumps(row), flush=True)
    output.write_text(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
