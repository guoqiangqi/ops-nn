#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# TTK E2E Graph-mode (torch.compile) spec for avg_pool3_d_grad.
#
# Usage:
#   cd ops-test-kit
#   python3 -m ttk e2e -i <op>/tests/st/arch35/ttk_e2e_avg_pool3_d_grad_st.csv \
#       --plugin <op>/tests --fullgraph 1

import torch
import torch.nn as nn

__spec__ = {"torch.ops.aten.avg_pool3d_backward": "AvgPool3DGradGraphTestSpec"}


class AvgPool3DGradGraph(nn.Module):
    def forward(self, grad_output, self_tensor, kernel_size, stride, padding,
                ceil_mode, count_include_pad, divisor_override):
        return torch.ops.aten.avg_pool3d_backward(
            grad_output,
            self_tensor,
            list(kernel_size),
            list(stride),
            list(padding),
            ceil_mode,
            count_include_pad,
            divisor_override,
        )


class AvgPool3DGradGraphTestSpec:
    torch_graph = AvgPool3DGradGraph