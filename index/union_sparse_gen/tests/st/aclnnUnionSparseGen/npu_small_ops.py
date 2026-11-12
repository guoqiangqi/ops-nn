# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Pure NPU composition: no Union calls, CPU data reads, or device synchronization.

Two implementations share only geometry/mask algebra. Sorted records scale with
W*(K+tail); a dense occupancy alternative is limited by an explicit byte budget.
All shape-independent aranges/constants are cached outside timing, like input GM.
"""

import torch
from union_sparse_gen_data import geometry


class SmallOps:
    def __init__(self, s, inputs, arch, algorithm="sort"):
        self.s, self.x, self.arch, self.algorithm = s, inputs, arch, algorithm
        self.g, self.logical_blocks, self.u = geometry(s)
        self.h = s["heads"]
        self.w = s["union_size"]
        self.y = s["block_shape"][1]
        self.k = s["top_k"]
        d = inputs["sparse_block_idx"].device
        # Lengths fit int32, but ceil(KV/Y) and causal token coordinates can
        # cross its bound. Keep the usual cases on their existing int32 path.
        self.wide_coordinates = max(
            max(s.get("seq_used_q", s["q_storage_lengths"]), default=0),
            max(s.get("seq_used_kv", s["kv_storage_lengths"]), default=0),
        ) > 2**31 - 1 - max(self.w, self.y)
        coordinate_dtype = torch.int64 if self.wide_coordinates else torch.int32
        self.gr = torch.arange(self.g, device=d, dtype=coordinate_dtype)
        self.rows = torch.arange(self.w, device=d, dtype=torch.int32)
        self.cols = torch.arange(self.k, device=d, dtype=torch.int32)
        self.tokens = torch.arange(self.y, device=d, dtype=coordinate_dtype)
        self.full = (1 << self.w) - 1

        def signed(v):
            return v if v < 2**31 else v - 2**32

        self.weights = torch.tensor(
            [signed(1 << r) for r in range(self.w)], dtype=torch.int32, device=d
        )
        self.causal_masks = torch.tensor(
            [signed((self.full << r) & self.full) for r in range(self.w + 1)],
            dtype=torch.int32,
            device=d,
        )
        if arch == "a2" and self.logical_blocks * self.w + self.w > 2**24:
            raise ValueError("FP32 encoded keys exceed exact integer range")
        if (
            algorithm == "dense"
            and self.h * self.g * self.logical_blocks * self.w * 4 > 16 * 1024**2
        ):
            raise ValueError("dense occupancy exceeds 16 MiB budget")
        self.single_request = len(s["q_storage_lengths"]) == 1
        self.qslots = self.gr[:, None] * self.w + self.rows[None, :]
        self.qindices = self.qslots.clamp(
            0, max(0, inputs["sparse_block_idx"].shape[1] - 1)
        ).long()
        self.block_ids = (
            torch.arange(self.logical_blocks, device=d, dtype=torch.int32)
            if algorithm == "dense"
            else None
        )

    def __call__(self):
        s, x = self.s, self.x
        w, y, k = self.w, self.y, self.k
        g, logical_blocks, u, h = self.g, self.logical_blocks, self.u, self.h
        if g == 0:
            d = x["sparse_block_idx"].device
            return (
                torch.empty((h, 0, u), dtype=torch.int32, device=d),
                torch.empty((h, 0), dtype=torch.int32, device=d),
                torch.empty((h, 0, u * y), dtype=torch.int32, device=d),
            )
        cq = x["cu_sqlen_q"]
        if cq is None:
            batch = x["seq_used_q"].numel()
            cq = torch.arange(
                batch + 1, dtype=torch.int32, device=x["sparse_block_idx"].device
            ) * (x["sparse_block_idx"].shape[1] // batch if batch else 0)
        ck = x["cu_sqlen_kv"]
        eq = x["seq_used_q"] if x["seq_used_q"] is not None else cq[1:] - cq[:-1]
        ek = x["seq_used_kv"] if x["seq_used_kv"] is not None else ck[1:] - ck[:-1]
        if self.wide_coordinates:
            eq, ek = eq.long(), ek.long()
        if self.single_request:
            # Packed B=1 query positions are shape-derived constants; no metadata readback.
            first = self.gr * w
            qlocal = self.qslots
            qglobal = self.qindices
            qlength = eq.expand(g)
            klength = ek.expand(g)
        else:
            ng = (eq + w - 1) // w
            gp = torch.cumsum(ng, 0, dtype=torch.int32)
            req = torch.searchsorted(gp, self.gr, right=True).long()
            starts = torch.cat((torch.zeros_like(gp[:1]), gp[:-1]))
            first = (self.gr - starts[req]) * w
            qlocal = first[:, None] + self.rows[None, :]
            qglobal = (
                (cq[req, None] + qlocal)
                .clamp(0, max(0, x["sparse_block_idx"].shape[1] - 1))
                .long()
            )
            qlength = eq[req]
            klength = ek[req]
        active = qlocal < qlength[:, None]
        ids = (
            x["sparse_block_idx"]
            .index_select(1, qglobal.reshape(-1))
            .reshape(h, g, w, k)
        )
        count = (
            x["sparse_block_count"]
            .index_select(1, qglobal.reshape(-1))
            .reshape(h, g, w)
            .clamp(0, k)
        )
        visible = klength[:, None] - qlength[:, None] + qlocal + 1
        logical = (klength + y - 1) // y
        valid = (
            active[None, :, :, None]
            & (self.cols < count[:, :, :, None])
            & (ids >= 0)
            & (ids < logical[None, :, None, None])
        )
        if s["residual_block_mode"]:
            valid = valid & (
                ids < torch.div(visible, y, rounding_mode="floor")[None, :, :, None]
            )
        values = torch.where(valid, ids, logical_blocks)
        if s["residual_block_mode"]:
            tail_ok = active & (visible > 0) & (visible % y != 0)
            tail = torch.where(
                tail_ok, torch.div(visible, y, rounding_mode="floor"), logical_blocks
            )
            if self.wide_coordinates:
                tail = tail.int()
            values = torch.cat(
                (values, tail[None, :, :, None].expand(h, -1, -1, -1)), dim=-1
            )
        encoded = (values * w + self.rows[None, None, :, None]).reshape(h, g, -1)
        if self.algorithm == "sort":
            order = (
                encoded.float().sort(dim=-1).values.int()
                if self.arch == "a2"
                else encoded.sort(dim=-1).values
            )
            block = torch.div(order, w, rounding_mode="floor")
            row = order % w
            prev = torch.cat(
                (torch.full_like(order[:, :, :1], -1), order[:, :, :-1]), -1
            )
            distinct = (order != prev) & (block < logical_blocks)
            prevblock = torch.cat(
                (torch.full_like(block[:, :, :1], -1), block[:, :, :-1]), -1
            )
            newblock = (block != prevblock) & (block < logical_blocks)
            rank = torch.cumsum(newblock.int(), -1, dtype=torch.int32) - 1
            dest = torch.where(block < logical_blocks, rank, u).long()
            idx = torch.zeros((h, g, u + 1), dtype=torch.int32, device=order.device)
            idx.scatter_add_(-1, dest, torch.where(newblock, block + 1, 0))
            weight = self.weights.index_select(0, row.reshape(-1)).reshape(row.shape)
            membership = torch.zeros_like(idx)
            membership.scatter_add_(-1, dest, torch.where(distinct, weight, 0))
        else:
            # Duplicate records saturate to occupancy before weighted summation.
            occ = torch.zeros(
                (h, g, (logical_blocks + 1) * w),
                dtype=torch.int32,
                device=encoded.device,
            )
            occ.scatter_add_(-1, encoded.long(), torch.ones_like(encoded))
            occ = occ[:, :, : logical_blocks * w].reshape(h, g, logical_blocks, w) > 0
            weight = self.weights
            members = (occ.int() * weight).sum(-1, dtype=torch.int32)
            newblock = occ.any(-1)
            rank = torch.cumsum(newblock.int(), -1, dtype=torch.int32) - 1
            dest = torch.where(newblock, rank, u).long()
            idx = torch.zeros((h, g, u + 1), dtype=torch.int32, device=encoded.device)
            idx.scatter_add_(-1, dest, torch.where(newblock, self.block_ids + 1, 0))
            membership = torch.zeros_like(idx)
            membership.scatter_add_(-1, dest, torch.where(newblock, members, 0))
        counts = newblock.sum(-1, dtype=torch.int32)
        idx = idx[:, :, :u] - 1
        membership = membership[:, :, :u]
        coordinate_idx = idx.long() if self.wide_coordinates else idx
        token = coordinate_idx[:, :, :, None] * y + self.tokens
        if self.s.get("mask_type", 0) == 1:
            offset = klength - qlength + first
            cut = (token - offset[None, :, None, None]).clamp(0, w)
            causal = self.causal_masks.index_select(0, cut.reshape(-1)).reshape(
                cut.shape
            )
            mask = torch.bitwise_and(membership[:, :, :, None], causal)
        else:
            mask = membership[:, :, :, None].expand(h, g, u, y)
        mask = torch.where(
            (idx[:, :, :, None] >= 0) & (token < klength[None, :, None, None]), mask, 0
        )
        return idx, counts, mask.reshape(h, g, u * y)
