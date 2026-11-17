# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Deterministic attribute/optional-input matrix and algorithm boundary cases.

Accuracy and descriptor rejection are separate suites. A successful rejection
is never counted as an operator accuracy pass. Generated JSON stays out of Git.
"""
import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

BLOCK_Y = (4, 8, 16, 128)


def classify(s):
    cq, ck, uq, uk = s['presence']
    total, batch = sum(s['q_storage']), len(s['q_storage'])
    if not cq and not uq:
        mq = s['max_q_seqlen']
        # A present KV tensor fixes B; otherwise Q max determines B from T.
        if mq < 0 or (total != 0 if mq == 0 else
                      ((total // mq + int(total % mq != 0)) != batch if ck or uk else False)):
            return 161002, 'invalid_fixed_Q_max'
    elif not cq and ((batch == 0 and total != 0) or (batch and total % batch)):
        return 161002, 'invalid_Q_slots'
    if not ck and not uk:
        if not 0 <= s['max_kv_seqlen'] <= (2**31-1)*max(1, s['block_y']):
            return 161002, 'invalid_fixed_KV_max'
    if s['block_x'] != 1 or s['block_y'] not in BLOCK_Y:
        return 161002, 'unsupported_block_shape'
    if s['union_size'] != 8 or s['layout_sparse_pattern'] != 4:
        return 161002, 'unsupported_union_or_layout'
    if s['mask_type'] not in (0, 1) or s['residual_block_mode'] not in (0, 1):
        return 161002, 'unsupported_mask_or_residual'
    return 0, 'accuracy'


def case(s):
    return dict(id=s['id'], default_seed=s['seed'], name='union_sparse_gen', aclnn_name='',
                version='v1', api='pytorch', api_type='executor_union_sparse_gen',
                expected_error_msg=None, backward=False,
                standard={'acc': {'single_bm': {}}, 'perf': 'not_key'}, outputs=None,
                inputs=[dict(name='npu_marker', type='tensor', required=True, dtype='int32',
                             shape=[1], range_values=[0, 0], backward=False)])


def base_spec(y=128, presence=(True, True, True, True), profile='unaligned'):
    if profile == 'aligned':
        q, kv, uq, uk = [16, 24, 8], [16*y, 24*y, 8*y], [8, 16, 8], [8*y, 16*y, 4*y]
    elif profile == 'unaligned':
        q, kv, uq, uk = [9, 17, 7], [9*y+3, 17*y-1, 5*y+1], [7, 9, 3], [7*y-1, 13*y+1, 3*y-1]
    else:
        q, kv, uq, uk = [0, 1, 8, 9, 17], [0, y-1, y, y+1, 2*y+3], [0, 1, 7, 3, 9], [0, 0, y-1, y+1, y+3]
    if not presence[0]:
        q = [max(q)] * len(q)
    return dict(block_x=1, block_y=y, union_size=8, mask_type=1, residual_block_mode=0,
                is_input_idx_sorted=True, layout_sparse_pattern=4, presence=list(presence),
                profile=profile, q_storage=q, kv_storage=kv, q_used=uq, kv_used=uk,
                heads=2, top_k=9, seed=20261116+y, scope='matrix',
                max_q_seqlen=-1 if presence[0] else max(q), max_kv_seqlen=-1 if presence[1] or presence[3] else max(kv, default=0))


def generate():
    specs = []

    def add(s):
        status, reason = classify(s)
        s.update(id=len(specs), contract_status=status, current_contract=reason,
                 suite='accuracy' if status == 0 else 'interface')
        specs.append(s)

    # Full Cartesian matrix: both masks/residual modes/order promises, all
    # 16 optional-tensor presence patterns, -1/0/positive maxima independently.
    for y, mask, residual, ordered, presence, mq, mk, profile in itertools.product(
            BLOCK_Y, (0, 1), (0, 1), (False, True),
            itertools.product((False, True), repeat=4), (-1, 0, 1), (-1, 0, 1),
            ('aligned', 'unaligned', 'mixed_zero')):
        s = base_spec(y, presence, profile)
        eq = s['q_used'] if presence[2] else s['q_storage']
        ek = s['kv_used'] if presence[3] else s['kv_storage']
        s.update(mask_type=mask, residual_block_mode=residual, is_input_idx_sorted=ordered,
                 max_q_seqlen=(max(eq) if presence[0] else max(s['q_storage'])) if mq == 1 else mq,
                 max_kv_seqlen=max(ek) if mk == 1 else mk, maxima=[mq, mk])
        add(s)

    # Ignored maxima include negative values, too-small positives and int64 extremes.
    for y, mask, residual, ordered, presence, maximum in itertools.product(
            BLOCK_Y, (0, 1), (0, 1), (False, True),
            itertools.product((False, True), repeat=4), (-2**63, -2, 1, 2**63-1)):
        s = base_spec(y, presence)
        s.update(scope='ignored_max', mask_type=mask, residual_block_mode=residual,
                 is_input_idx_sorted=ordered,
                 max_q_seqlen=maximum if presence[0] or presence[2] else max(s['q_storage']),
                 max_kv_seqlen=maximum if presence[1] or presence[3] else max(s['kv_storage']))
        add(s)

    # Fixed-family fallback on every algorithm branch and nonaligned tails.
    for y, mask, residual, ordered, presence, k in itertools.product(
            BLOCK_Y, (0, 1), (0, 1), (False, True),
            ((False, False, False, False), (False, True, False, True), (True, False, True, False)),
            (9, 513, 1025)):
        s = base_spec(y, presence)
        s.update(scope='fixed_algorithm', mask_type=mask, residual_block_mode=residual,
                 is_input_idx_sorted=ordered, top_k=k, max_q_seqlen=max(s['q_storage']),
                 max_kv_seqlen=4097*y+1)
        add(s)

    for y, mask, residual, ordered, presence, zero_q, zero_kv in itertools.product(
            BLOCK_Y, (0, 1), (0, 1), (False, True),
            itertools.product((False, True), repeat=4), (False, True), (False, True)):
        s = base_spec(y, presence)
        s.update(scope='fixed_zero', mask_type=mask, residual_block_mode=residual,
                 is_input_idx_sorted=ordered, q_storage=[0 if zero_q else 9]*2,
                 q_used=[0 if zero_q else 7]*2, kv_storage=[0 if zero_kv else y+1]*2,
                 kv_used=[0 if zero_kv else y-1]*2,
                 max_q_seqlen=0 if zero_q else 9, max_kv_seqlen=0 if zero_kv else y+1)
        add(s)

    # Counts/slots at group boundaries and poisoned storage padding.
    for y, mask, residual, ordered, fixed, (n, k) in itertools.product(
            BLOCK_Y, (0, 1), (0, 1), (False, True), (False, True),
            ((1, 1), (7, 9), (8, 31), (9, 129), (17, 257), (33, 513))):
        s = base_spec(y, (not fixed, True, True, True))
        s.update(scope='group_boundary', mask_type=mask, residual_block_mode=residual,
                 is_input_idx_sorted=ordered, top_k=k,
                 q_storage=[n+2]*3 if fixed else [n, n+1, n+2], q_used=[max(0, n-1), n, n+1],
                 kv_storage=[y-1, y, y+1], kv_used=[y-1, y, y+1],
                 max_q_seqlen=n+2 if fixed else -1)
        add(s)

    # Membership-table, sort, packed/radix transitions; sparse huge KV domains
    # do not allocate dense attention matrices in the reference.
    for y, mask, residual, ordered, k in itertools.product(
            BLOCK_Y, (0, 1), (0, 1), (False, True), (511, 512, 513, 1024, 1025)):
        s = base_spec(y)
        lengths = [4095*y-1, 4096*y, 4097*y+1]
        s.update(scope='algorithm_capacity', mask_type=mask, residual_block_mode=residual,
                 is_input_idx_sorted=ordered, top_k=k, kv_storage=lengths, kv_used=lengths)
        add(s)
    for y, mask, (ordered, residual), domain, k in itertools.product(
            BLOCK_Y, (0, 1), ((False, 0), (False, 1), (True, 1)),
            (128, 4096, 262144, 2097152), (9, 129)):
        s = base_spec(y)
        lengths = [(v-1)*y+1 for v in (domain-1, domain, domain+1)]
        s.update(scope='algorithm_domain', mask_type=mask, residual_block_mode=residual,
                 is_input_idx_sorted=ordered, top_k=k, kv_storage=lengths, kv_used=lengths)
        add(s)

    # Directed regression: a noncausal incomplete tail belongs to every query;
    # aligned tails add nothing, and residual=0 never invents a tail.
    for y, mask, residual, ordered, empty, q, delta in itertools.product(
            BLOCK_Y, (0, 1), (0, 1), (False, True), (False, True), (3, 8, 9), (-1, 0, 1)):
        s = base_spec(y)
        s.update(scope='directed_tail', mask_type=mask, residual_block_mode=residual,
                 is_input_idx_sorted=ordered, dense_membership=True, force_empty=empty, top_k=5,
                 q_storage=[q], q_used=[q], kv_storage=[y+delta], kv_used=[y+delta])
        add(s)

    for y, mask, residual, ordered, fixed, label in itertools.product(
            BLOCK_Y, (0, 1), (0, 1), (False, True), (False, True),
            ('empty_batch', 'zero_queries', 'zero_kv', 'short_kv')):
        s = base_spec(y, (not fixed, True, True, True))
        s.update(scope=label, mask_type=mask, residual_block_mode=residual, is_input_idx_sorted=ordered)
        if label == 'empty_batch':
            s.update(q_storage=[], q_used=[], kv_storage=[], kv_used=[], max_q_seqlen=1 if fixed else -1)
        elif label == 'zero_queries':
            s.update(q_storage=[1]*3 if fixed else [0]*3, q_used=[0]*3, max_q_seqlen=1 if fixed else -1)
        elif label == 'zero_kv':
            s.update(kv_storage=[0]*3, kv_used=[0]*3)
        else:
            s.update(kv_storage=[1, 2, 3], kv_used=[1, 2, 3])
        add(s)
    for field, values in [('block_y', (0, 1, 2, 3, 5, 32, 64, 127, 256)), ('block_x', (0, 2)),
                          ('union_size', (0, 4, 16, 32)), ('mask_type', (-1, 2)),
                          ('residual_block_mode', (-1, 2)), ('layout_sparse_pattern', (0, 1, 2, 3)),
                          ('max_q_seqlen', (-2,)), ('max_kv_seqlen', (-2,))]:
        for value in values:
            s = base_spec()
            s.update(scope='unsupported_attribute', **{field: value})
            add(s)
    return specs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', required=True)
    out = Path(parser.parse_args().output_dir)
    out.mkdir(parents=True, exist_ok=True)
    specs = generate()
    for suite in ('accuracy', 'interface'):
        (out / f'{suite}.json').write_text(json.dumps([case(s) for s in specs if s['suite'] == suite]))
    smoke = [s for s in specs if s['scope'] == 'directed_tail' and s['q_used'] == [3] and s['kv_used'] == [s['block_y']+1]]
    (out / 'smoke.json').write_text(json.dumps([case(s) for s in smoke]))
    (out / 'specs.json').write_text(json.dumps({str(s['id']): s for s in specs}))
    print(json.dumps({'total': len(specs), 'suites': dict(Counter(s['suite'] for s in specs)),
                      'scope': dict(Counter(s['scope'] for s in specs)),
                      'reasons': dict(Counter(s['current_contract'] for s in specs))}, indent=2))


if __name__ == '__main__':
    main()
