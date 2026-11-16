# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Hand-computed semantics and current mainline length contract regressions."""
import itertools
import unittest

import torch
from golden import aclnn_union_sparse_gen, build_union_sparse_gen_fast, _reference_lengths


def tensor(values, prefix=False):
    return torch.tensor(values, dtype=torch.int64 if prefix else torch.int32)


class GoldenTest(unittest.TestCase):
    def test_hand_computed_masks(self):
        for mask, residual, empty in itertools.product((0, 1), (0, 1), (False, True)):
            with self.subTest(mask=mask, residual=residual, empty=empty):
                idx = tensor([[[0, 1, 1]] * 3])
                count = tensor([[0 if empty else 3] * 3])
                result = aclnn_union_sparse_gen(idx, count, tensor([0, 3], True), tensor([0, 5], True),
                                                None, None, (1, 4), 8, mask, -1, -1, 4, False, residual, 1, 2)
                if empty and residual == 0:
                    blocks, bits = [], [0]*8
                elif empty and mask == 0:
                    blocks, bits = [1], [7, 0, 0, 0, 0, 0, 0, 0]
                elif empty:
                    blocks, bits = [0, 1], [1, 1, 1, 0, 4, 0, 0, 0]
                else:
                    blocks = [0, 1]
                    bits = [7, 7, 7, 6, 4, 0, 0, 0] if mask else [7]*5 + [0]*3
                self.assertEqual(result.union_sparse_count.tolist(), [[len(blocks)]])
                self.assertEqual(result.union_sparse_idx.tolist(), [[blocks + [-1]*(2-len(blocks))]])
                self.assertEqual(result.exact_mask.tolist(), [[bits]])

    def test_all_length_presence_and_max_classes(self):
        for cq, ck, uq, uk, mq, mk in itertools.product((False, True), repeat=6):
            qprefix, kprefix = tensor([0, 5, 10], True), tensor([0, 7, 16], True)
            usedq, usedk = tensor([3, 4]), tensor([6, 8])
            args = [10, qprefix if cq else None, kprefix if ck else None,
                    usedq if uq else None, usedk if uk else None, 5 if mq else -1, 1 if mk else -1]
            valid = (cq or (uq and mq)) and (ck or uk)
            with self.subTest(presence=(cq, ck, uq, uk), maxima=(mq, mk)):
                if not valid:
                    with self.assertRaises(ValueError):
                        _reference_lengths(*args)
                else:
                    offsets, q, kv = _reference_lengths(*args)
                    self.assertEqual(offsets, [0, 5, 10])
                    self.assertEqual(q, [3, 4] if uq else [5, 5])
                    self.assertEqual(kv, [6, 8] if uk else [7, 9])

    def test_fixed_q_still_uses_kv_prefix(self):
        # The pre-merge golden ignored cuKV with fixed Q. Mainline must read it
        # and reject seqUsedKV beyond its capacity even if Q has no prefix.
        with self.assertRaises(ValueError):
            _reference_lengths(10, None, tensor([0, 1, 2], True), tensor([3, 4]), tensor([6, 8]), 5)

    def test_max_semantics(self):
        q, kv = tensor([0, 3], True), tensor([0, 5], True)
        for mq in (-1, 0, 3, 9):
            for mk in (-1, 0, 1, 5, 9):
                self.assertEqual(_reference_lengths(3, q, kv, None, None, mq, mk), ([0, 3], [3], [5]))
        for mq, mk in ((2, -1), (-2, -1), (-1, -2)):
            with self.assertRaises(ValueError):
                _reference_lengths(3, q, kv, None, None, mq, mk)
        for mq in (-1, 0, 2, 4, 2**31):
            with self.assertRaises(ValueError):
                _reference_lengths(3, None, kv, tensor([3]), None, mq)

    def test_padding_and_new_kv_only_prefix_combination(self):
        idx = tensor([[[0]] * 10])
        count = tensor([[1]*10])
        out = build_union_sparse_gen_fast(idx, count, None, tensor([0, 5, 14], True),
                                          tensor([1, 2]), None, (1, 4), max_q_seqlen=5)
        self.assertEqual(out.union_sparse_count.tolist(), [[1, 1]])
        self.assertEqual(out.exact_mask[0, 0, :4].tolist(), [1]*4)
        self.assertEqual(out.exact_mask[0, 1, :4].tolist(), [3]*4)

    def test_aclnn_prefix_dtype(self):
        with self.assertRaises(ValueError):
            aclnn_union_sparse_gen(tensor([[[0]]]), tensor([[1]]), tensor([0, 1]), tensor([0, 4], True),
                                   None, None, (1, 4), 8, 0, -1, -1, 4, True, 0, 1, 1)


if __name__ == '__main__':
    unittest.main()
