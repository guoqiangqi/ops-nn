/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file glu_arch35.cpp
 * \brief GLU算子Kernel入口（arch35）
 */
#include "arch35/glu.h"
#include "arch35/glu_tiling_key.h"

using namespace Glu;

// 迭代二：模板函数（支持FP16 + FP32 + BF16）
template<typename D_T>
__global__ __aicore__ void glu_template(
    GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    // 获取TilingData
    GluTilingData tilingData;
    auto rawTilingData = reinterpret_cast<const uint8_t*>(tiling);
    memcpy(&tilingData, rawTilingData, sizeof(GluTilingData));

    // 初始化Kernel
    KernelGlu<D_T> op;
    op.Init(x, y, tilingData);

    // 执行计算
    op.Process();
}

// Kernel入口函数
extern "C" __global__ void glu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    // 迭代二：支持多TilingKey（FP16 + FP32 + BF16）
    // 使用模板编程方式，避免废弃的TILING_KEY_IS宏
    ASCENDC_TPL_ARGS_DECL(glu,
        ASCENDC_TPL_DATATYPE_DECL(D_T, C_DT_FLOAT, C_DT_FLOAT16, ASCENDC_TPL_INPUT(0)),
    );

    // 根据模板参数选择对应的计算路径
    if constexpr (std::is_same_v<D_T, half>) {
        glu_template<half>(x, y, workspace, tiling);
    } else if constexpr (std::is_same_v<D_T, float>) {
        glu_template<float>(x, y, workspace, tiling);
    } else if constexpr (std::is_same_v<D_T, bfloat16_t>) {
        glu_template<bfloat16_t>(x, y, workspace, tiling);
    }
}
