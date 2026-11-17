# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Torch fixed Q tails must match the golden evaluated with explicit Q prefixes."""
import itertools
import json

import torch
import torch_npu  # noqa: F401
import cann_ops_nn_custom as ops

from test_fixed_q_tail import cases, inputs_and_expected


def binding_cases():
    yield from cases()
    for y, mask, residual, ordered, mode, (total, maximum) in itertools.product(
            (4, 8, 16, 128), (0, 1), (0, 1), (False, True),
            ('fixed', 'cu', 'used', 'both'), ((10, 6), (33, 16), (0, 0))):
        q = ([min(maximum, total-start) for start in range(0, total, maximum)] if maximum
             else [] if mode == 'fixed' else [0, 0])
        yield dict(block_y=y, mask_type=mask, residual_block_mode=residual,
                   is_input_idx_sorted=ordered, heads=2, top_k=5, q_storage=q, q_used=q,
                   kv_storage=[2*y+3+i*y for i in range(len(q))],
                   kv_used=[y+1+i*y for i in range(len(q))],
                   presence=(False, mode in ('cu', 'both'), False, mode in ('used', 'both')),
                   max_q_seqlen=maximum,
                   max_kv_seqlen=2*y+3 if mode == 'fixed' else -2**63,
                   block_x=1, union_size=8, layout_sparse_pattern=4, seed=17)


def main():
    torch.npu.set_device(0)
    public = low_level = meta = rejected = 0
    example = None
    for number, s in enumerate(binding_cases()):
        inputs, expected = inputs_and_expected(s)
        kwargs = dict(block_shape=(1, s['block_y']), mask_type=s['mask_type'],
                      max_q_seqlen=s['max_q_seqlen'], max_kv_seqlen=s['max_kv_seqlen'],
                      is_input_idx_sorted=s['is_input_idx_sorted'], residual_block_mode=s['residual_block_mode'])
        actual = ops.union_sparse_gen(inputs[0].npu(), inputs[1].npu(), *inputs[2:], **kwargs)
        for output, wanted in zip(actual, expected):
            assert torch.equal(output.cpu(), wanted), ('public', number, s)
        public += 1
        kv = (s['kv_used'] if s['presence'][3] else s['kv_storage'] if s['presence'][1]
              else [s['max_kv_seqlen']]*len(s['q_storage']))
        logical = max(1, max(((n+s['block_y']-1)//s['block_y'] for n in kv), default=0))
        kwargs.update(totalq_union_num=expected[0].shape[1], max_logical_blocks=logical)
        device_inputs = [None if t is None else t.npu() for t in inputs]
        actual = torch.ops.cann_ops_nn.union_sparse_gen_launch(*device_inputs, **kwargs)
        for output, wanted in zip(actual, expected):
            assert torch.equal(output.cpu(), wanted), ('low_level', number, s)
        low_level += 1
        meta_inputs = [None if t is None else torch.empty_like(t, device='meta') for t in inputs]
        actual = torch.ops.cann_ops_nn.union_sparse_gen_launch(*meta_inputs, **kwargs)
        assert [tuple(t.shape) for t in actual] == [tuple(t.shape) for t in expected], ('meta', number, s)
        meta += 1
        if s['q_storage'] == [6, 4] and s['max_q_seqlen'] == 6 and example is None:
            example = dict(total_q=10, max_q_seqlen=6, effective_q=[6, 4], batch=2,
                           output_shapes=[list(t.shape) for t in expected])
        if public % 128 == 0:
            print(json.dumps(dict(public_passed=public, low_level_passed=low_level, meta_passed=meta)), flush=True)

    def reject(fn):
        nonlocal rejected
        try:
            fn()
        except (ValueError, RuntimeError, TypeError):
            rejected += 1
        else:
            raise AssertionError('expected length geometry rejection')

    # Only the genuinely fixed Q mode permits a partial slot; used-only Q still needs T%B=0.
    for total, max_q, cu_kv, used_q, used_kv in (
            (10, 6, [0, 5], None, None), (10, 6, None, None, [5, 5, 5]),
            (10, 6, [0, 5, 10], None, [5]), (10, 6, None, [3, 3, 3], [5, 5, 5]),
            (1, 0, None, None, None), (0, -1, None, None, None),
            (10, 6, [], None, None)):
        cpu_inputs = [torch.zeros((1, total, 1), dtype=torch.int32),
                      torch.zeros((1, total), dtype=torch.int32), None,
                      None if cu_kv is None else torch.tensor(cu_kv, dtype=torch.int64),
                      None if used_q is None else torch.tensor(used_q, dtype=torch.int32),
                      None if used_kv is None else torch.tensor(used_kv, dtype=torch.int32)]
        kwargs = dict(block_shape=(1, 4), max_q_seqlen=max_q, max_kv_seqlen=5)
        reject(lambda: ops.union_sparse_gen(cpu_inputs[0].npu(), cpu_inputs[1].npu(), *cpu_inputs[2:], **kwargs))
        meta_inputs = [None if t is None else torch.empty_like(t, device='meta') for t in cpu_inputs]
        reject(lambda: torch.ops.cann_ops_nn.union_sparse_gen_launch(
            *meta_inputs, **kwargs, totalq_union_num=2, max_logical_blocks=2))
    print(json.dumps(dict(public_accuracy_passed=public, low_level_accuracy_passed=low_level,
                          meta_shapes_passed=meta, expected_rejections=rejected, example=example), indent=2))


if __name__ == '__main__':
    main()
