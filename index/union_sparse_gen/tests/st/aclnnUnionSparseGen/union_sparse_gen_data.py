# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Seeded input construction, independent of ATK and device algorithms."""

import numpy as np
import torch


def build_inputs(s, device="cpu"):
    h, k, y, w = s["heads"], s["top_k"], s["block_shape"][1], s["union_size"]
    qs, ks = s["q_storage_lengths"], s["kv_storage_lengths"]
    eq, ek = s.get("seq_used_q", qs), s.get("seq_used_kv", ks)
    cq = np.cumsum([0] + qs).astype(np.int32)
    ck = np.cumsum([0] + ks).astype(np.int32)
    rng = np.random.default_rng(s["seed"])
    ix = np.full((h, int(cq[-1]), k), -1, np.int32)
    ct = np.zeros(ix.shape[:2], np.int32)
    bounds = [
        0,
        1,
        15,
        16,
        17,
        31,
        32,
        33,
        127,
        128,
        129,
        255,
        256,
        257,
        511,
        512,
        513,
        k,
    ]
    for b, (qn, kn) in enumerate(zip(qs, ek)):
        logical_blocks = (kn + y - 1) // y
        for head in range(h):
            for q in range(eq[b]):
                row = int(cq[b]) + q
                n = (
                    k
                    if s["pattern"] in ("random", "overlap", "duplicates")
                    else bounds[(head + q + b) % len(bounds)]
                )
                if s["pattern"] == "zero":
                    n = 0
                n = max(0, min(k, n)) if logical_blocks > 0 else 0
                ct[head, row] = n
                if n:
                    if s["pattern"] == "overlap":
                        v = (np.arange(n) + (q // w) * 17) % max(1, logical_blocks)
                    elif s["pattern"] == "duplicates":
                        v = rng.integers(0, max(1, min(logical_blocks, 4)), n)
                    else:
                        v = rng.integers(0, max(1, logical_blocks), n)
                    if s["is_input_idx_sorted"]:
                        v = np.sort(v)
                    ix[head, row, :n] = v
    cpu = dict(
        sparse_block_idx=torch.from_numpy(ix),
        sparse_block_count=torch.from_numpy(ct),
        cu_sqlen_q=None if s.get("omit_cu_q") else torch.from_numpy(cq),
        cu_sqlen_kv=None if s.get("omit_cu_kv") else torch.from_numpy(ck),
        seq_used_q=torch.tensor(eq, dtype=torch.int32) if "seq_used_q" in s else None,
        seq_used_kv=torch.tensor(ek, dtype=torch.int32) if "seq_used_kv" in s else None,
    )
    if s.get("omit_cu_q"):
        if len(set(qs)) > 1:
            raise ValueError("fixed request slots require equal storage capacities")
        cpu["seq_used_q"] = torch.tensor(eq, dtype=torch.int32)
        cpu["seq_used_kv"] = torch.tensor(ek, dtype=torch.int32)
    return {n: v.to(device) if v is not None else None for n, v in cpu.items()}


def geometry(s):
    qs = s.get("seq_used_q", s["q_storage_lengths"])
    ks = s.get("seq_used_kv", s["kv_storage_lengths"])
    w = s["union_size"]
    y = s["block_shape"][1]
    g = sum((q + w - 1) // w for q in qs)
    logical_blocks = max(1, max(((k + y - 1) // y for k in ks), default=0))
    return (
        g,
        logical_blocks,
        min(w * (s["top_k"] + s["residual_block_mode"]), logical_blocks),
    )
