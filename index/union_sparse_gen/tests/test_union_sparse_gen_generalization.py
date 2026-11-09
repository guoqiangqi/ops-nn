# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Seeded full-output generalization across packed/effective lengths and block units."""

import pytest
import torch
import torch_npu  # noqa: F401
import cann_ops_nn_custom as ops

from golden import build_union_sparse_gen, build_union_sparse_gen_fast


CONFIGS = [
    # B, H, K, optional effective-length inputs
    (1, 1, 1, "none"),
    (3, 2, 7, "q"),
    (17, 1, 31, "kv"),
    (64, 1, 2, "both"),
    (257, 1, 2, "both"),
    (3, 4, 65, "both"),
    (2, 1, 513, "none"),
    (2, 1, 1024, "kv"),
]


def make_random_case(batch, heads, top_k, optional, by, u, seed):
    rng = torch.Generator().manual_seed(seed)
    qcap = ([0, 1, u - 1, u, u + 1, 2 * u + 3] * ((batch + 5) // 6))[:batch]
    if batch == 1:
        qcap = [u + 1]
    # Bound the large-B case while retaining distinct packed request boundaries.
    if batch >= 64:
        qcap = [0 if b % 5 == 0 else 1 + b % 3 for b in range(batch)]
    kcap = ([0, by - 1, by, by + 1, 17 * by - 1, 65 * by + 3] * ((batch + 5) // 6))[
        :batch
    ]
    if batch == 1:
        kcap = [17 * by + 1]
    if top_k >= 513:
        # Exercise full K513/K1024 prefixes across many rows, not just a large
        # tensor shape whose counts happen to be tiny.
        qcap = [u + 3, 2 * u + 1]
        kcap = [65 * by + 3, 129 * by - 1]
    sq = [int(torch.randint(0, n + 1, (), generator=rng)) for n in qcap]
    sk = [int(torch.randint(0, n + 1, (), generator=rng)) for n in kcap]
    # Keep the long-query/slot31 request active in the no-optional case.
    qused = sq if optional in ("q", "both") else qcap
    kvused = sk if optional in ("kv", "both") else kcap
    idx = torch.full((heads, sum(qcap), top_k), -1, dtype=torch.int32)
    count = torch.zeros((heads, sum(qcap)), dtype=torch.int32)
    cq, ck = [0], [0]
    for b, (qc, kc, qn, kn) in enumerate(zip(qcap, kcap, qused, kvused)):
        blocks = (kn + by - 1) // by
        for h in range(heads):
            for row in range(qc):
                pos = cq[-1] + row
                n = (0, 1, min(top_k, 7), min(top_k, 64), top_k)[(h + row + b) % 5]
                count[h, pos] = n
                if n:
                    values = torch.randint(0, max(1, blocks + 3), (n,), generator=rng)
                    idx[h, pos, :n] = values.sort().values.to(torch.int32)
                # Hidden suffix must never influence the result.
                idx[h, pos, n:] = 123456
                # Query padding must not be read, even when counts are nonzero.
                if row >= qn:
                    count[h, pos] = top_k
                    idx[h, pos] = 123456
        cq.append(cq[-1] + qc)
        ck.append(ck[-1] + kc)
    options = dict(block_y=by, union_size=u)
    if optional in ("q", "both"):
        options["seq_used_q"] = torch.tensor(sq, dtype=torch.int32)
    if optional in ("kv", "both"):
        options["seq_used_kv"] = torch.tensor(sk, dtype=torch.int32)
    return (
        idx,
        count,
        torch.tensor(cq, dtype=torch.int32),
        torch.tensor(ck, dtype=torch.int32),
    ), options


@pytest.mark.parametrize("by", [4, 8, 16, 128])
@pytest.mark.parametrize("u", [8, 16, 32])
@pytest.mark.parametrize("seed", [20261029, 20261030])
@pytest.mark.parametrize("config", CONFIGS)
def test_seeded_packed_generalization(by, u, seed, config):
    args, options = make_random_case(*config, by, u, seed)
    expected = build_union_sparse_gen_fast(*args, **options)
    actual = ops.union_sparse_gen(args[0].npu(), args[1].npu(), *args[2:], **options)
    for got, want in zip(
        actual,
        (expected.union_sparse_idx, expected.union_sparse_count, expected.exact_mask),
    ):
        assert got.dtype == torch.int32
        assert got.shape == want.shape
        assert torch.equal(got.cpu(), want)


@pytest.mark.parametrize("by", [16, 128])
@pytest.mark.parametrize("u", [8, 16, 32])
@pytest.mark.parametrize("seed", [20261029, 20261030])
def test_new_width_scalar_and_vectorized_golden_agree(by, u, seed):
    args, options = make_random_case(1, 2, 7, "none", by, u, seed)
    scalar = build_union_sparse_gen(*args, **options)
    vector = build_union_sparse_gen_fast(*args, **options)
    for name in ("union_sparse_idx", "union_sparse_count", "exact_mask"):
        assert torch.equal(getattr(scalar, name), getattr(vector, name))
