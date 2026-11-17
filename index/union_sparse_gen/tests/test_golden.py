# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Hand-computed semantics and length-source priority and fixed length regressions."""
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
                if empty:
                    blocks, bits = [], [0]*8
                else:
                    blocks = [0, 1]
                    bits = [7, 7, 7, 6, 4, 0, 0, 0] if mask else [7]*5 + [0]*3
                self.assertEqual(result.union_sparse_count.tolist(), [[len(blocks)]])
                self.assertEqual(result.union_sparse_idx.tolist(), [[blocks + [-1]*(2-len(blocks))]])
                self.assertEqual(result.exact_mask.tolist(), [[bits]])

    def test_residual_only_completes_existing_tail_mask(self):
        # Only q0 explicitly chooses block 1. q2 can acquire its causal tail
        # membership even though its own sparse list is empty. No IDs are added.
        for mask, residual in itertools.product((0, 1), repeat=2):
            result = build_union_sparse_gen_fast(
                tensor([[[1], [-1], [-1]]]), tensor([[1, 0, 0]]),
                block_shape=(1, 4), mask_type=mask, max_q_seqlen=3, max_kv_seqlen=5,
                residual_block_mode=residual)
            self.assertEqual(result.union_sparse_count.tolist(), [[1]])
            self.assertEqual(result.union_sparse_idx.tolist(), [[[1, -1]]])
            first = (4 if residual else 0) if mask else (7 if residual else 1)
            self.assertEqual(result.exact_mask.tolist(), [[[first] + [0]*7]])

    def test_residual_preserves_explicit_union(self):
        for y, mask, q, kv in itertools.product((4, 8, 16, 128), (0, 1), (3, 17), (1, 5, 35)):
            logical = (kv+y-1)//y
            idx = tensor([[[logical-1, 0, logical-1, logical, -1] for _ in range(q)]])
            count = tensor([[0 if i % 3 else 5 for i in range(q)]])
            results = [build_union_sparse_gen_fast(
                idx, count, block_shape=(1, y), mask_type=mask, max_q_seqlen=q,
                max_kv_seqlen=kv, residual_block_mode=r, is_input_idx_sorted=False) for r in (0, 1)]
            self.assertTrue(torch.equal(results[0].union_sparse_count, results[1].union_sparse_count))
            for g, n in enumerate(results[0].union_sparse_count[0]):
                self.assertEqual(results[0].union_sparse_idx[0, g, :n].tolist(),
                                 results[1].union_sparse_idx[0, g, :n].tolist())

    def test_residual_does_not_expand_cpu_capacity(self):
        idx = tensor([[[i] for i in range(8)]])
        count = tensor([[1]*8])
        out = [build_union_sparse_gen_fast(idx, count, block_shape=(1, 4), mask_type=0,
                                           max_q_seqlen=8, max_kv_seqlen=129,
                                           residual_block_mode=r) for r in (0, 1)]
        self.assertEqual(out[0].union_sparse_idx.shape, (1, 1, 8))
        self.assertTrue(torch.equal(out[0].union_sparse_idx, out[1].union_sparse_idx))
        self.assertTrue(torch.equal(out[0].union_sparse_count, out[1].union_sparse_count))

    def test_all_length_presence_and_max_classes(self):
        for cq, ck, uq, uk in itertools.product((False, True), repeat=4):
            for mq, mk in itertools.product((-2**63, -2, -1, 0, 1, 5, 2**63-1), repeat=2):
                args = [10, tensor([0, 5, 10], True) if cq else None,
                        tensor([0, 7, 16], True) if ck else None,
                        tensor([3, 4]) if uq else None, tensor([6, 8]) if uk else None,
                        mq if cq or uq else 5, mk if ck or uk else 9]
                offsets, q, kv = _reference_lengths(*args)
                self.assertEqual(offsets, [0, 5, 10])
                self.assertEqual(q, [3, 4] if uq else [5, 5])
                self.assertEqual(kv, [6, 8] if uk else [7, 9] if ck else [9, 9])

    def test_fixed_q_still_uses_kv_prefix(self):
        # The pre-merge golden ignored cuKV with fixed Q. Mainline must read it
        # and reject seqUsedKV beyond its capacity even if Q has no prefix.
        with self.assertRaises(ValueError):
            _reference_lengths(10, None, tensor([0, 1, 2], True), tensor([3, 4]), tensor([6, 8]), 5)

    def test_max_semantics(self):
        q, kv = tensor([0, 3], True), tensor([0, 5], True)
        for mq, mk in itertools.product((-2**63, -2, -1, 0, 1, 2**63-1), repeat=2):
            self.assertEqual(_reference_lengths(3, q, kv, None, None, mq, mk), ([0, 3], [3], [5]))
            self.assertEqual(_reference_lengths(3, None, kv, tensor([3]), None, mq, mk), ([0, 3], [3], [5]))
        for args in ((3, None, kv, None, None, -1, 0),
                     (3, q, None, None, None, 0, -1),
                     (3, None, kv, None, None, 2, 0),
                     (3, None, kv, None, None, 0, 0),
                     (3, None, None, tensor([2, 2]), tensor([5, 5]), -1, -1),
                     (4, None, None, tensor([3, 1]), tensor([5, 5]), -1, -1)):
            with self.assertRaises(ValueError):
                _reference_lengths(*args)

    def test_fixed_lengths_match_explicit_prefix(self):
        for y, mask, residual, ordered, q, kv in itertools.product(
                (4, 8, 16, 128), (0, 1), (0, 1), (False, True), (0, 3, 9), (0, 5, 129)):
            idx, count = tensor([[[0, 1]] * (2*q)]).reshape(1, 2*q, 2), tensor([[2] * (2*q)])
            kw = dict(block_shape=(1,y), mask_type=mask, residual_block_mode=residual,
                      is_input_idx_sorted=ordered)
            expected = build_union_sparse_gen_fast(idx, count, tensor([0,q,2*q], True),
                                                   tensor([0,kv,2*kv], True), **kw)
            for cq, ck in itertools.product((False, True), repeat=2):
                actual = build_union_sparse_gen_fast(idx, count, tensor([0,q,2*q], True) if cq else None,
                                                     tensor([0,kv,2*kv], True) if ck else None,
                                                     max_q_seqlen=q, max_kv_seqlen=kv, **kw)
                comparison = expected
                if q == 0 and not cq and not ck:
                    comparison = build_union_sparse_gen_fast(idx, count, tensor([0], True), tensor([0], True), **kw)
                for a,b in zip(actual, comparison):
                    self.assertTrue(torch.equal(a,b))

    def test_zero_q_batch_from_kv_and_fixed_kv_overflow(self):
        self.assertEqual(_reference_lengths(0, None, tensor([0,5,10], True), None, None, 0, -2),
                         ([0,0,0], [0,0], [5,5]))
        self.assertEqual(_reference_lengths(0, None, None, None, None, 0, 7), ([0], [], []))
        with self.assertRaises(ValueError):
            build_union_sparse_gen_fast(torch.empty((1,0,1), dtype=torch.int32), tensor([[]]),
                                        max_q_seqlen=0, max_kv_seqlen=2**63-1)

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
