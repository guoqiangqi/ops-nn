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


def run_fp8_e4m3():
    x = torch.randn(4, 128, dtype=torch.bfloat16).npu()
    x_q, mxscale = torch_npu.npu_dynamic_mx_quant(
        x,
        axis=-1,
        dst_type=292,
        block_size=32,
    )
    y = cann_ops_nn.anti_mx_quant(
        x_q,
        mxscale,
        axis=-1,
        dst_type=15,
        src_type=292,
        block_size=32,
    )
    print(f"FP8 E4M3: y.shape={tuple(y.shape)}, y.dtype={y.dtype}")


def run_nvfp4():
    x = torch.randn(4, 128, dtype=torch.bfloat16).npu()
    x_q, mxscale = torch_npu.npu_dynamic_mx_quant(
        x,
        axis=-1,
        dst_type=296,
        block_size=16,
        scale_alg=3,
    )
    y = cann_ops_nn.anti_mx_quant(
        x_q,
        mxscale,
        axis=-1,
        dst_type=15,
        src_type=296,
        block_size=16,
    )
    print(f"NVFP4: y.shape={tuple(y.shape)}, y.dtype={y.dtype}")


if __name__ == "__main__":
    run_fp8_e4m3()
    run_nvfp4()
