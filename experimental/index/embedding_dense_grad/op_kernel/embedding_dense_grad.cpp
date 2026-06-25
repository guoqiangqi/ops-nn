/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file embedding_dense_grad.cpp
 * \brief EmbeddingDenseGrad kernel 入口，tiling key 0=默认路径 1=scale_grad_by_freq 2=近唯一索引路径
 */

#include "embedding_dense_grad_kernel.h"

// 模板化在 tiling key(schMode) 上：host SetTilingKey(GET_TPL_TILING_KEY(EDG_SCH_MODE_X)) 选哪条，
// kernel 编译期 if constexpr 实例化对应路径（0=默认 1=scale 2=近唯一），SCALE/UNIQUE 两个 bool 模板参数据此固定。
template <uint32_t schMode>
__global__ __aicore__ void embedding_dense_grad(
    GM_ADDR grad, GM_ADDR sort_indices, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
{
#ifndef __CCE_UT_TEST__
    REGISTER_TILING_DEFAULT(EmbeddingDenseGradTilingData);
#endif
    GET_TILING_DATA_WITH_STRUCT(EmbeddingDenseGradTilingData, tilingData, tiling);
    GM_ADDR usrWs = AscendC::GetUserWorkspace(workspace);

    if constexpr (schMode == EDG_SCH_MODE_DEFAULT) {
        NsEmbeddingDenseGrad::EmbeddingDenseGradKernel<false, false> op;
        op.Init(grad, sort_indices, out, usrWs, &tilingData);
        op.Process();
    }
    if constexpr (schMode == EDG_SCH_MODE_SCALE) {
        NsEmbeddingDenseGrad::EmbeddingDenseGradKernel<true, false> op;
        op.Init(grad, sort_indices, out, usrWs, &tilingData);
        op.Process();
    }
    if constexpr (schMode == EDG_SCH_MODE_UNIQUE) {
        NsEmbeddingDenseGrad::EmbeddingDenseGradKernel<false, true> op;
        op.Init(grad, sort_indices, out, usrWs, &tilingData);
        op.Process();
    }
}
