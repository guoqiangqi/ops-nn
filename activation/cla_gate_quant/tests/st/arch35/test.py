# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import torch
import torch_npu
import cann_ops_nn

device = "npu:0"
dtype = torch.bfloat16

t, n, d = 64, 96, 256
global_out = torch.randn(t, n, d, dtype=dtype, device=device)
local_out = torch.randn(t, n, d, dtype=dtype, device=device)
global_gate_logits = torch.randn(t, n, dtype=dtype, device=device)
local_gate_logits = torch.randn(t, n, dtype=dtype, device=device)

row_data, row_scale, col_data, col_scale = (
    cann_ops_nn.cla_gate_quant(
        global_out,
        local_out,
        global_gate_logits,
        local_gate_logits,
        round_mode="rint",
        scale_alg=1,
        dst_type=24,
        input_attn_layout="TND",
        dual_axis_flag=True,
    )
)

print(row_data.shape)
print(row_scale.shape)
print(col_data.shape)
print(col_scale.shape)
