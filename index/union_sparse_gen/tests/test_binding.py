# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Public, low-level and Meta entry parity against the shared fast golden."""
import itertools
import json
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401
import cann_ops_nn_custom as ops

sys.path.insert(0, str(Path(__file__).parent / 'atk'))
from generate_cases import BLOCK_Y, base_spec
from executor_union_sparse_gen import make_inputs, geometry, reference


def main():
    precision = meta = rejected = 0
    for y, mask, residual, ordered, qmode, kvmode, profile in itertools.product(
            BLOCK_Y, (0, 1), (0, 1), (False, True), ('cu', 'used', 'both', 'fixed'), ('cu', 'used', 'both', 'fixed'),
            ('aligned', 'unaligned', 'mixed_zero')):
        presence = (qmode in ('cu','both'), kvmode in ('cu','both'), qmode in ('used','both'), kvmode in ('used','both'))
        s = base_spec(y, presence, profile)
        s.update(mask_type=mask, residual_block_mode=residual, is_input_idx_sorted=ordered,
                 max_q_seqlen=max(s['q_storage']) if qmode == 'fixed' else -2**63,
                 max_kv_seqlen=max(s['kv_storage']) if kvmode == 'fixed' else 2**63-1)
        if y == 128 and kvmode == 'fixed' and mask == 1 and residual == 0:
            # Exercise 64-bit KV lengths with sparse outputs, including both order modes.
            s['max_kv_seqlen'] = 2**31 + 1
        inputs, qo, eq, ek = make_inputs(s)
        expected = reference(s, inputs, qo, eq, ek)
        kwargs = dict(block_shape=(1, y), union_size=8, mask_type=mask, max_q_seqlen=s['max_q_seqlen'],
                      max_kv_seqlen=s['max_kv_seqlen'], layout_sparse_pattern=4,
                      is_input_idx_sorted=ordered, residual_block_mode=residual)
        # Public accepts CPU lengths, also checks metadata contents and computes G/L.
        actual = ops.union_sparse_gen(inputs[0].npu(), inputs[1].npu(), *inputs[2:], **kwargs)
        for a, b in zip(actual, expected):
            assert torch.equal(a.cpu(), b), ('public', s)
        precision += 1
        shapes, groups, logical = geometry(s, eq, ek)
        kwargs.update(totalq_union_num=groups, max_logical_blocks=logical)
        # All six tensor descriptors, including INT64 cu, are on Device here.
        device_inputs = [None if t is None else t.npu() for t in inputs]
        actual = torch.ops.cann_ops_nn.union_sparse_gen_launch(*device_inputs, **kwargs)
        for a, b in zip(actual, expected):
            assert torch.equal(a.cpu(), b), ('low_level', s)
        precision += 1
        meta_inputs = [None if t is None else torch.empty_like(t, device='meta') for t in inputs]
        actual = torch.ops.cann_ops_nn.union_sparse_gen_launch(*meta_inputs, **kwargs)
        assert [tuple(t.shape) for t in actual] == shapes, ('meta', s)
        meta += 1

    def reject(fn):
        nonlocal rejected
        try:
            fn()
        except (ValueError, RuntimeError, TypeError):
            rejected += 1
        else:
            raise AssertionError('expected rejection')

    s = base_spec(4)
    inputs, _, eq, ek = make_inputs(s)
    ni = inputs[0].npu(), inputs[1].npu()
    for extra in ({'block_shape': ()}, {'block_shape': (1,)}, {'block_shape': (1, 4, 8)},
                  {'block_shape': (1, 32)}, {'block_shape': (1, 64)}, {'block_shape': (2, 4)},
                  {'union_size': 16}, {'mask_type': 2}, {'residual_block_mode': 2},
                  {'layout_sparse_pattern': 3}):
        reject(lambda: ops.union_sparse_gen(*ni, *inputs[2:], **extra))
    for shape in ((), (1,), (1, 4, 8), (1, 32), (1, 64)):
        meta_inputs = [None if t is None else torch.empty_like(t, device='meta') for t in inputs]
        reject(lambda: torch.ops.cann_ops_nn.union_sparse_gen_launch(
            *meta_inputs, block_shape=shape, totalq_union_num=5, max_logical_blocks=18))
    for mq in (-2, -1, 0, 1, 8, 2**31):
        reject(lambda: ops.union_sparse_gen(*ni, None, inputs[3], None, inputs[5], max_q_seqlen=mq))
    reject(lambda: ops.union_sparse_gen(*ni, inputs[2], None, inputs[4], None))
    # Fixed Q must validate KV prefix capacity, not silently ignore cuKV.
    idx = torch.zeros((1, 10, 1), dtype=torch.int32, device='npu')
    cnt = torch.ones((1, 10), dtype=torch.int32, device='npu')
    reject(lambda: ops.union_sparse_gen(idx, cnt, None, torch.tensor([0, 1, 2]),
                                       torch.tensor([3, 4]), torch.tensor([6, 8]), max_q_seqlen=5))
    print(json.dumps(dict(output_accuracy_passed=precision, meta_shapes_passed=meta,
                          expected_rejections=rejected), indent=2))


if __name__ == '__main__':
    main()
