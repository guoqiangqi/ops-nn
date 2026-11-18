# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compare unchanged public mainline cases, in separate old/new library processes."""
import argparse
import ctypes as C
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import traceback

TEST = Path(__file__).resolve().parent
sys.path[:0] = [str(TEST), str(TEST/'atk')]
import torch
import torch_npu
from generate_cases import base_spec, generate
from executor_union_sparse_gen import Aclnn, geometry, make_inputs, reference


FAMILIES = ('cu', 'used', 'both')


def present(q, kv):
    return (q != 'used', kv != 'used', q != 'cu', kv != 'cu')


def supported(s):
    cq, ck, uq, uk = s['presence']
    if (s['block_x'], s['block_y'], s['union_size'], s['layout_sparse_pattern']) != (1, 128, 8, 4):
        return False
    if s['mask_type'] not in (0, 1) or s['residual_block_mode'] != 0 or not s['is_input_idx_sorted']:
        return False
    if not (cq or uq) or not (ck or uk) or min(s['max_q_seqlen'], s['max_kv_seqlen']) < -1:
        return False
    eq = s['q_used'] if uq else s['q_storage']
    if cq:
        return s['max_q_seqlen'] <= 0 or max(eq, default=0) <= s['max_q_seqlen']
    return (0 < s['max_q_seqlen'] <= 2**31-1 and
            sum(s['q_storage']) == len(s['q_storage'])*s['max_q_seqlen'] and
            max(eq, default=0) <= s['max_q_seqlen'])


def cases():
    specs = [dict(s, origin_id=s['id'], io='contiguous') for s in generate() if supported(s)]
    for qf, kf, mask, profile, pattern in itertools.product(
            FAMILIES, FAMILIES, (0, 1), ('aligned', 'unaligned', 'mixed_zero'),
            ('random', 'empty', 'invalid_duplicates', 'clamped_counts')):
        s = base_spec(128, present(qf, kf), profile)
        s.update(scope='all_families_patterns', pattern=pattern, mask_type=mask, top_k=9, io='contiguous')
        specs.append(s)
    for qf, kf, mask, n, delta in itertools.product(FAMILIES, FAMILIES, (0, 1),
                                                   (1, 7, 8, 9, 17, 33), (-1, 0, 1)):
        s = base_spec(128, present(qf, kf))
        storage = [n+2, n+1, n+3] if s['presence'][0] else [n+3]*3
        kv = [128+delta, 256+delta, 384+delta]
        s.update(scope='all_families_boundaries', q_storage=storage, q_used=[n, n-1, n+1],
                 kv_storage=kv, kv_used=kv, max_q_seqlen=-1 if s['presence'][0] else n+3,
                 mask_type=mask, top_k=9, pattern='invalid_duplicates', io='contiguous')
        specs.append(s)
    for qf, kf, mask, k in itertools.product(FAMILIES, FAMILIES, (0, 1), (1, 31, 129, 511, 512, 513, 1024, 1025)):
        s = base_spec(128, present(qf, kf))
        kv = [4095*128-1, 4096*128, 4097*128+1]
        s.update(scope='all_families_large_k', mask_type=mask, top_k=k, kv_storage=kv, kv_used=kv, io='contiguous')
        specs.append(s)
    for qf, kf, mask, label in itertools.product(FAMILIES, FAMILIES, (0, 1),
                                                ('empty_batch', 'zero_q', 'zero_kv', 'q_gt_kv', 'large_id_i64')):
        s = base_spec(128, present(qf, kf))
        s.update(scope='all_families_empty_and_int64', edge=label, mask_type=mask, io='contiguous')
        if label == 'empty_batch':
            s.update(q_storage=[], q_used=[], kv_storage=[], kv_used=[], max_q_seqlen=-1 if s['presence'][0] else 1)
        elif label == 'zero_q':
            s.update(q_storage=[0]*3 if s['presence'][0] else [1]*3, q_used=[0]*3,
                     max_q_seqlen=-1 if s['presence'][0] else 1)
        elif label == 'zero_kv':
            s.update(kv_storage=[0]*3, kv_used=[0]*3)
        elif label == 'q_gt_kv':
            s.update(kv_storage=[1,2,3], kv_used=[1,2,3], pattern='invalid_duplicates')
        else:
            s.update(kv_storage=[(2**24+3)*128+1]*3, kv_used=[2**31-1]*3, top_k=3)
        specs.append(s)
    for qf, kf, mask, pattern in itertools.product(FAMILIES, FAMILIES, (0, 1), ('random', 'invalid_duplicates')):
        s = base_spec(128, present(qf, kf))
        s.update(scope='all_families_noncontiguous', mask_type=mask, pattern=pattern, io='strided')
        specs.append(s)
    for qf, kf, mask, mq, mk in itertools.product(FAMILIES, FAMILIES, (0, 1), (-1, 0, 1, 2), (-1, 0, 1, 2**63-1)):
        s = base_spec(128, present(qf, kf))
        eq = s['q_used'] if s['presence'][2] else s['q_storage']
        s.update(scope='all_families_maxima', mask_type=mask, io='contiguous',
                 max_q_seqlen=([-1, 0, max(eq), 2**63-1][mq+1] if s['presence'][0] else max(s['q_storage'])),
                 max_kv_seqlen=mk)
        if supported(s):
            specs.append(s)
    for n, s in enumerate(specs):
        assert supported(s), s
        s.update(id=n, seed=20261117+n, contract_status=0)
    return specs


def prepare(s):
    inputs, qo, eq, ek = make_inputs(s)
    if s.get('pattern') == 'empty':
        inputs[1].zero_()
    elif s.get('pattern') in ('invalid_duplicates', 'clamped_counts'):
        for b, n in enumerate(eq):
            logical = (ek[b]+127)//128
            for row in range(n):
                values = sorted([-3, -1, 0, 0, logical-1, logical-1, logical, logical+1, 2**31-1])
                inputs[0][:, qo[b]+row] = torch.tensor(values, dtype=torch.int32)
                inputs[1][:, qo[b]+row] = 9 if s['pattern'] != 'clamped_counts' else (-1 if row%2 else 12)
    elif s.get('edge') == 'large_id_i64':
        for b, n in enumerate(eq):
            last = (ek[b]+127)//128-1
            for row in range(n):
                inputs[0][:, qo[b]+row] = torch.tensor([0,last-1,last], dtype=torch.int32)
                inputs[1][:, qo[b]+row] = 3
    return inputs, qo, eq, ek


def digest(tensors):
    return [None if t is None else hashlib.sha256(t.cpu().contiguous().numpy().tobytes()).hexdigest() for t in tensors]


def call(acl, s, inputs, eq, ek):
    if s['io'] == 'contiguous':
        status, phase, out = acl.call(s, inputs, eq, ek)
        assert status == 0, (status, phase)
        return tuple(t.cpu() for t in out)
    shapes, groups, logical = geometry(s, eq, ek)
    data, storage, out = [], [], []
    for t in inputs:
        if t is None:
            data.append(None)
        else:
            backing = torch.full((*t.shape[:-1], t.shape[-1]*2+3), -777, dtype=t.dtype, device='npu')
            view = backing[..., 1:1+2*t.shape[-1]:2]
            view.copy_(t)
            data.append(view)
    for sh in shapes:
        backing = torch.full((*sh[:-1], sh[-1]*2+3), -777, dtype=torch.int32, device='npu')
        storage.append(backing)
        out.append(backing[..., 1:1+2*sh[-1]:2])
    torch.npu.synchronize()
    def strided_descriptor(t):
        if t is None:
            return None
        dims = (C.c_int64*t.ndim)(*t.shape)
        strides = (C.c_int64*t.ndim)(*t.stride())
        storage = t.untyped_storage()
        extent = (C.c_int64*1)(storage.nbytes()//t.element_size())
        return acl.meta.aclCreateTensor(dims, t.ndim, 9 if t.dtype == torch.int64 else 3,
                                       strides, t.storage_offset(), 2, extent, 1, storage.data_ptr())

    desc = [strided_descriptor(t) for t in data+out]
    block = (C.c_int64*2)(1, 128)
    array = acl.meta.aclCreateIntArray(block, 2)
    ws, executor = C.c_uint64(), C.c_void_p()
    try:
        args = desc[:6] + [array, 8, s['mask_type'], s['max_q_seqlen'], s['max_kv_seqlen'],
                           4, True, 0, groups, logical] + desc[6:]
        status = acl.lib.aclnnUnionSparseGenGetWorkspaceSize(*args, C.byref(ws), C.byref(executor))
        assert status == 0, ('GetWorkspaceSize', status)
        workspace = torch.empty(ws.value, dtype=torch.uint8, device='npu')
        status = acl.lib.aclnnUnionSparseGen(workspace.data_ptr(), ws.value, executor,
                                           torch.npu.current_stream().npu_stream)
        assert status == 0, ('Execute', status)
        torch.npu.synchronize()
        for sh, backing in zip(shapes, storage):
            b = backing.cpu()
            assert torch.all(b[..., ::2] == -777) and torch.all(b[..., 1+2*sh[-1]:] == -777), (
                'output guard changed', sh, int(torch.count_nonzero(b[...,::2] != -777)))
        return tuple(t.cpu() for t in out)
    finally:
        acl.meta.aclDestroyIntArray(array)
        for d in desc:
            if d:
                acl.meta.aclDestroyTensor(d)



def torch_call(s, inputs):
    import cann_ops_nn_custom as ops
    data = []
    for t in inputs[:2]:
        if s['io'] == 'strided':
            storage = torch.full((*t.shape[:-1], t.shape[-1]*2+3), -777,
                                 dtype=t.dtype, device='npu')
            view = storage[..., 1:1+2*t.shape[-1]:2]
            view.copy_(t)
            data.append(view)
        else:
            data.append(t.npu())
    actual = ops.union_sparse_gen(*data, *inputs[2:], block_shape=(1,128), union_size=8,
        mask_type=s['mask_type'], max_q_seqlen=s['max_q_seqlen'], max_kv_seqlen=s['max_kv_seqlen'],
        layout_sparse_pattern=4, is_input_idx_sorted=True, residual_block_mode=0)
    return tuple(t.cpu() for t in actual)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--version', choices=('baseline', 'latest'), required=True)
    p.add_argument('--mode', choices=('direct', 'torch'), default='direct')
    args = p.parse_args()
    root = Path(args.run)
    root.mkdir(parents=True, exist_ok=True)
    specs = cases()
    (root/'cases.json').write_text(json.dumps(specs))
    torch.npu.set_device(0)
    acl = Aclnn() if args.mode == 'direct' else None
    failed = rejected = 0
    with (root/(args.version+'.jsonl')).open('w') as stream:
        for s in specs:
            row = dict(id=s['id'], scope=s['scope'], presence=s['presence'], mask=s['mask_type'])
            try:
                inputs, qo, eq, ek = prepare(s)
                expected = reference(s, inputs, qo, eq, ek)
                actual = call(acl, s, inputs, eq, ek) if acl else torch_call(s, inputs)
                if args.mode == 'torch' and s['io'] == 'strided':
                    raise AssertionError('Torch unexpectedly accepted a strided input')
                equal = [torch.equal(a,b) for a,b in zip(actual,expected)]
                row.update(input_sha=digest(inputs), output_sha=digest(actual), golden_sha=digest(expected),
                           shape=[list(t.shape) for t in actual], exact=equal)
                if not all(equal):
                    failed += 1
                    torch.save(dict(spec=s, inputs=inputs, actual=actual, expected=expected),
                               root/(args.version+'_mismatch_'+str(s['id'])+'.pt'))
                    row['differences'] = [int(torch.count_nonzero(a != b)) for a,b in zip(actual,expected)]
            except Exception as e:
                row['error'] = str(e)
                # Both Torch bindings require contiguous tensors. ACLNN covers
                # the same 36 strided cases as valid accuracy inputs instead.
                if args.mode == 'torch' and s['io'] == 'strided' and 'must be contiguous' in str(e):
                    row.update(input_sha=digest(inputs), expected_rejection=True)
                    rejected += 1
                else:
                    row['traceback'] = traceback.format_exc()
                    failed += 1
            stream.write(json.dumps(row)+'\n')
            stream.flush()
            if (s['id']+1)%100 == 0:
                print(json.dumps(dict(version=args.version, completed=s['id']+1, failed=failed)), flush=True)
    result = dict(version=args.version, cases=len(specs), failed=failed,
                  passed=len(specs)-failed-rejected, expected_rejections=rejected)
    (root/(args.version+'_summary.json')).write_text(json.dumps(result,indent=2))
    print(json.dumps(result), flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
