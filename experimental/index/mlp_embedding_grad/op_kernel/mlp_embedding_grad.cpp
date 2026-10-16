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
 * \file mlp_embedding_grad.cpp
 * \brief MlpEmbeddingGrad kernel 入口：tilingKey 0/1 分发 bf16/fp16 模板分支
 */
#include "kernel_operator.h"
#include "mlp_embedding_grad.h"

extern "C" __global__ __aicore__ void mlp_embedding_grad(GM_ADDR sortedIndex, GM_ADDR indice, GM_ADDR gradIn,
                                                         GM_ADDR gradOut, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);
    using namespace EmbeddingGrad;

    SetSysWorkspace(workspace);
    __gm__ uint8_t* user = GetUserWorkspace(workspace);

    if (TILING_KEY_IS(0)) {
        using inType = bfloat16_t;
        MlpEmbeddingGrad<inType, int32_t> mlpEmbeddingGrad(tiling_data);
        mlpEmbeddingGrad.DoEmbeddingGrad(sortedIndex, indice, gradIn, gradOut, user);
    } else if (TILING_KEY_IS(1)) {
        using inType = half;
        MlpEmbeddingGrad<inType, int32_t> mlpEmbeddingGrad(tiling_data);
        mlpEmbeddingGrad.DoEmbeddingGrad(sortedIndex, indice, gradIn, gradOut, user);
    }
}
