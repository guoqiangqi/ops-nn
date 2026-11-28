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
    def customize_inputs(self, source, segment_ids, dim=None, *, testcase_name, **kwargs):
        axis = max(source.ndim - 2, 0) if dim is None else dim % source.ndim
        num_segments = self.shape[axis]
        rows = segment_ids.numel()
        if rows == 0:
            return
        if "uniform" in testcase_name:
            ids = torch.arange(rows) // (rows // num_segments)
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
    def golden(self, source, segment_ids, dim=None, **kwargs):
        axis = max(source.ndim - 2, 0) if dim is None else dim % source.ndim
        expected = self.index_add(axis, segment_ids.long(), source)
        # Compare both the return value and the mutated destination.
        return [expected, expected]
