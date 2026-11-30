# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import torch


__spec__ = {"torch.ops.cann_ops_nn.sorted_segment_sum_": "SortedSegmentSumSpec"}


class SortedSegmentSumSpec:
    @staticmethod
    def customize_inputs(
        self, source, segment_ids, dim=None, *, testcase_name, **kwargs
    ):
        axis = max(source.ndim - 2, 0) if dim is None else dim % source.ndim
        num_segments = self.shape[axis]
        rows = segment_ids.numel()
        if rows == 0:
            return
        if "boundary_extension" in testcase_name:
            group_rows = rows // num_segments
            ids = torch.arange(rows) // group_rows
            center = (
                num_segments // 3 if "packed" in testcase_name else num_segments // 2
            )
            # Extend the center segment past both endpoints of its guessed uniform range.
            ids[center * group_rows - 1] = center
            ids[(center + 1) * group_rows] = center
        elif "middle_long" in testcase_name:
            edge = rows // 8
            center = num_segments // 2
            ids = torch.empty(rows, dtype=torch.long)
            ids[:edge] = torch.arange(edge) * center // edge
            ids[edge:-edge] = center
            ids[-edge:] = (
                center + 1 + torch.arange(edge) * (num_segments - center - 1) // edge
            )
        elif "uniform" in testcase_name:
            ids = torch.arange(rows) // (rows // num_segments)
        elif "balanced" in testcase_name:
            ids = torch.arange(rows) * num_segments // rows
        elif "single_group" in testcase_name:
            ids = torch.full((rows,), num_segments // 2)
        elif "unique" in testcase_name:
            ids = torch.arange(rows)
        else:
            # Uneven group sizes with missing segment IDs and empty edge segments.
            positions = torch.arange(rows)
            ids = 1 + 2 * (positions.square() * (num_segments // 2) // (rows * rows))
        segment_ids.copy_(ids)

    @staticmethod
    def golden(self, source, segment_ids, dim=None, *, golden_mode="Enable"):
        axis = max(source.ndim - 2, 0) if dim is None else dim % source.ndim
        ids = segment_ids.long()
        if golden_mode == "Promote":
            # TTK promotes FP16/BF16 inputs to FP32. Form the reference in FP64
            # and keep it wide for the precision 2.0 comparison.
            expected = self.double().index_add(axis, ids, source.double())
        elif self.dtype in (torch.float16, torch.bfloat16):
            expected = self.float().index_add(axis, ids, source.float()).to(self.dtype)
        else:
            expected = self.index_add(axis, ids, source)
        # Compare both the return value and the mutated destination.
        return [expected, expected]
