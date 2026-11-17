# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Cross-mode invariants plus hand-computed tails, using the shared CPU golden."""
import itertools
import json

import torch
from test_graph_and_aclnn import Aclnn, base_spec, direct, make_inputs, padded_reference


def main():
    torch.npu.set_device(0)
    acl = Aclnn()
    passed = 0
    for y, mask, ordered, flags, pattern in itertools.product(
            (4, 8, 16, 128), (0, 1), (False, True), range(16),
            ('empty', 'tail_present', 'tail_absent', 'aligned')):
        presence = tuple(bool(flags & (1 << i)) for i in range(4))
        kv = 2*y if pattern == 'aligned' else y+1
        s = base_spec(y, presence)
        s.update(heads=1, top_k=1, q_storage=[3], q_used=[3], kv_storage=[kv], kv_used=[kv],
                 max_q_seqlen=-2**63 if presence[0] or presence[2] else 3,
                 max_kv_seqlen=2**63-1 if presence[1] or presence[3] else kv,
                 mask_type=mask, is_input_idx_sorted=ordered)
        inputs, qo, eq, ek = make_inputs(s)
        inputs[0].fill_(-1)
        inputs[1].zero_()
        block = 0 if pattern == 'tail_absent' else 1
        if pattern != 'empty':
            inputs[0][0, 0, 0] = block
            inputs[1][0, 0] = 1
        results = []
        for residual in (0, 1):
            s['residual_block_mode'] = residual
            expected = padded_reference(s, inputs, qo, eq, ek, 1, 8)
            actual = direct(acl, s, inputs, 1, 8, -1, -1)
            assert all(torch.equal(a, b) for a, b in zip(actual, expected)), (y, mask, flags, pattern, residual)
            # Independent checks for empty input and the full-KV, noncausal tail.
            assert actual[1].item() == int(pattern != 'empty')
            if pattern == 'empty':
                assert torch.all(actual[0] == -1) and torch.count_nonzero(actual[2]) == 0
            if pattern == 'tail_present' and mask == 0:
                assert actual[0][0, 0, 0].item() == 1
                assert actual[2][0, 0, 0].item() == (7 if residual else 1)
                assert torch.count_nonzero(actual[2][0, 0, 1:]) == 0
            results.append(actual)
        assert torch.equal(results[0][0], results[1][0]), ('IDs changed', s, pattern)
        assert torch.equal(results[0][1], results[1][1]), ('count changed', s, pattern)
        passed += 1
    for y, mask, ordered, flags, include_tail in itertools.product(
            (4, 8, 16, 128), (0, 1), (False, True), range(16), (False, True)):
        presence = tuple(bool(flags & (1 << i)) for i in range(4))
        kv = 17*y+1
        s = base_spec(y, presence)
        s.update(heads=1, top_k=1, q_storage=[8], q_used=[8], kv_storage=[kv], kv_used=[kv],
                 max_q_seqlen=-1 if presence[0] or presence[2] else 8,
                 max_kv_seqlen=-1 if presence[1] or presence[3] else kv,
                 mask_type=mask, is_input_idx_sorted=ordered)
        inputs, qo, eq, ek = make_inputs(s)
        ids = [17 if include_tail else 0] + list(range(1, 8))
        inputs[0][0, :, 0] = torch.tensor(ids, dtype=torch.int32)
        inputs[1].fill_(1)
        results = []
        for residual in (0, 1):
            s['residual_block_mode'] = residual
            expected = padded_reference(s, inputs, qo, eq, ek, 1, 8)
            actual = direct(acl, s, inputs, 1, 8, 0, 0)
            assert all(torch.equal(a, b) for a, b in zip(actual, expected)), ('full capacity', s)
            assert actual[1].item() == 8
            assert actual[0][0, 0].tolist() == sorted(ids)
            if include_tail:
                expected_bit = (128 if residual else 0) if mask else (255 if residual else 1)
                assert actual[2][0, 0, 7*y].item() == expected_bit
                assert torch.count_nonzero(actual[2][0, 0, 7*y+1:]) == 0
            results.append(actual)
        assert torch.equal(results[0][0], results[1][0]) and torch.equal(results[0][1], results[1][1])
        passed += 1
    print(json.dumps(dict(residual_pairs_passed=passed, npu_calls=2*passed,
                          comparison='all outputs exact; residual 0/1 IDs and counts identical')), flush=True)


if __name__ == '__main__':
    main()
