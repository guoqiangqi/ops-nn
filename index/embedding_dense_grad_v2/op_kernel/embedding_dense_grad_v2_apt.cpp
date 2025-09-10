/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file embedding_dense_grad_v2_apt.cpp
 * \brief embedding_dense_grad_v2 kernel
 */

#include "arch35/embedding_dense_grad_v2_struct.h"
#include "arch35/embedding_dense_grad_v2_regbase.h"
using namespace AscendC;
using namespace EmbeddingDenseGradV2;

constexpr uint64_t EMBEDDING_NO_SCALE_NO_SPLIT = 1000000;
constexpr uint64_t EMBEDDING_NO_SCALE_SPLIT = 1000001;
constexpr uint64_t EMBEDDING_SCALE_NO_SPLIT = 1000010;
constexpr uint64_t EMBEDDING_SCALE_SPLIT = 1000011;

extern "C" __global__ __aicore__ void embedding_dense_grad_v2(
    GM_ADDR grad, GM_ADDR sortIndices, GM_ADDR posIdx, GM_ADDR gradWeight, GM_ADDR workSpace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(EmbeddingDenseGradV2TilingData4RegBase);
    GM_ADDR userWS = GetUserWorkspace(workSpace);
    if (userWS == nullptr) {
        return;
    }

    AscendC::TPipe tpipe;
    GET_TILING_DATA(tilingData, tiling);
    if (TILING_KEY_IS(EMBEDDING_NO_SCALE_NO_SPLIT)) {
        EmbeddingDenseGradV2::EmbeddingDenseGradV2Kernel<DTYPE_GRAD, float, DTYPE_SORT_INDICES, false, false, 1> obj(
            tpipe, tilingData);
        obj.Init(grad, sortIndices, posIdx, gradWeight, userWS);
        obj.Process();
    } else if (TILING_KEY_IS(EMBEDDING_NO_SCALE_SPLIT)) {
        EmbeddingDenseGradV2::EmbeddingDenseGradV2Kernel<DTYPE_GRAD, float, DTYPE_SORT_INDICES, false, true, 1> obj(
            tpipe, tilingData);
        obj.Init(grad, sortIndices, posIdx, gradWeight, userWS);
        obj.Process();
    } else if (TILING_KEY_IS(EMBEDDING_SCALE_NO_SPLIT)) {
        EmbeddingDenseGradV2::EmbeddingDenseGradV2Kernel<DTYPE_GRAD, float, DTYPE_SORT_INDICES, true, false, 1> obj(
            tpipe, tilingData);
        obj.Init(grad, sortIndices, posIdx, gradWeight, userWS);
        obj.Process();
    } else if (TILING_KEY_IS(EMBEDDING_SCALE_SPLIT)) {
        EmbeddingDenseGradV2::EmbeddingDenseGradV2Kernel<DTYPE_GRAD, float, DTYPE_SORT_INDICES, true, true, 1> obj(
            tpipe, tilingData);
        obj.Init(grad, sortIndices, posIdx, gradWeight, userWS);
        obj.Process();
    }
}