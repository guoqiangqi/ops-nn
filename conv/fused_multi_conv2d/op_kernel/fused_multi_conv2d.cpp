/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#define K_MAX_SHAPE_DIM 0

#include "arch35/fused_multi_conv2d_impl.h"

using namespace AscendC;

KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);

// 读取 TensorList 中第 i 个张量的 GM 地址，表头偏移单位为字节。
__aicore__ inline GM_ADDR TensorListAt(GM_ADDR list, uint32_t i)
{
    if (list == nullptr) {
        return nullptr;
    }
    __gm__ uint64_t* desc = reinterpret_cast<__gm__ uint64_t*>(list);
    __gm__ uint64_t* ptrs = desc + (*desc >> 3);
    return reinterpret_cast<GM_ADDR>(ptrs[i]);
}

// 解析两层输入列表和 tiling 参数，执行融合卷积；relu_weight 当前不参与计算。
extern "C" __global__ __aicore__ void fused_multi_conv2d(GM_ADDR x, GM_ADDR filters, GM_ADDR bias, GM_ADDR scale,
                                                         GM_ADDR relu_weight, GM_ADDR y, GM_ADDR workspace,
                                                         GM_ADDR tiling)
{
    (void)relu_weight;
    if (workspace == nullptr) {
        return;
    }
    SetSysWorkspace(workspace);

    GM_ADDR filter1 = TensorListAt(filters, 0);
    GM_ADDR filter2 = TensorListAt(filters, 1);

    GET_TILING_DATA(tilingData, tiling);

    GM_ADDR bias1 = (tilingData.hasBias1 != 0) ? TensorListAt(bias, 0) : nullptr;
    GM_ADDR bias2 = (tilingData.hasBias2 != 0) ? TensorListAt(bias, 1) : nullptr;

    GM_ADDR dequant_scale2 = nullptr;
    GM_ADDR quant_scale1 = nullptr;
    GM_ADDR quant_scale2 = nullptr;
    if constexpr (FusedMultiConv2d::DefaultCfg::NEEDS_Q1_TABLE) {
        quant_scale1 = TensorListAt(scale, 0);
        if constexpr (FusedMultiConv2d::DefaultCfg::NEEDS_DEQ_TABLE) {
            dequant_scale2 = TensorListAt(scale, 1);
        } else {
            quant_scale2 = TensorListAt(scale, 1);
        }
    }

    FusedMultiConv2d::KernelArgs a;

#define FC2D_GET_FIELD(member, name) a.g.member = (int)tilingData.name;
    FC2D_FLAT_FIELDS(FC2D_GET_FIELD)
#undef FC2D_GET_FIELD

    a.fixedShift1 = (uint8_t)tilingData.fixedShift1;
    a.fixedShift2 = (uint8_t)tilingData.fixedShift2;
    a.hasBias1 = tilingData.hasBias1 != 0;
    a.hasBias2 = tilingData.hasBias2 != 0;
    a.relu1 = tilingData.relu1 != 0;
    a.relu2 = tilingData.relu2 != 0;

    FusedMultiConv2d::FusedMultiConv2dKernel<FusedMultiConv2d::DefaultCfg>(
        x, filter1, bias1, filter2, bias2, dequant_scale2, quant_scale1, quant_scale2, y, a);
}
