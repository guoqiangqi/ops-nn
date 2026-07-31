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
 * \file cosine_embedding_loss.cpp
 * \brief CosineEmbeddingLoss arch35 (ascend950) kernel entry.
 *
 * First input is named "x1" (not "x"), so the framework does NOT auto-define DTYPE_X.
 * Dispatch uses the packed x1/x2/target dtypeKey carried in the tiling struct.
 */
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "cosine_embedding_loss.h"

using namespace AscendC;

namespace {
template <typename X1T, typename X2T, typename TargetT>
__aicore__ inline void RunCosineEmbeddingLoss(GM_ADDR x1, GM_ADDR x2, GM_ADDR target, GM_ADDR y, GM_ADDR workspace,
                                              const CosineEmbeddingLossTilingData* tilingData, TPipe* pipe)
{
    NsCosineEmbeddingLoss::CosineEmbeddingLossKernel<X1T, X2T, TargetT> op;
    op.Init(x1, x2, target, y, workspace, tilingData, pipe);
    op.Process();
}

template <typename X1T, typename X2T>
__aicore__ inline void DispatchTarget(uint32_t targetKey, GM_ADDR x1, GM_ADDR x2, GM_ADDR target, GM_ADDR y,
                                      GM_ADDR workspace, const CosineEmbeddingLossTilingData* tilingData, TPipe* pipe)
{
    if (targetKey == 0) {
        RunCosineEmbeddingLoss<X1T, X2T, float>(x1, x2, target, y, workspace, tilingData, pipe);
    } else if (targetKey == 1) {
        RunCosineEmbeddingLoss<X1T, X2T, half>(x1, x2, target, y, workspace, tilingData, pipe);
    } else {
        RunCosineEmbeddingLoss<X1T, X2T, int32_t>(x1, x2, target, y, workspace, tilingData, pipe);
    }
}

template <typename X1T>
__aicore__ inline void DispatchX2(uint32_t x2Key, uint32_t targetKey, GM_ADDR x1, GM_ADDR x2, GM_ADDR target, GM_ADDR y,
                                  GM_ADDR workspace, const CosineEmbeddingLossTilingData* tilingData, TPipe* pipe)
{
    if (x2Key == 0) {
        DispatchTarget<X1T, float>(targetKey, x1, x2, target, y, workspace, tilingData, pipe);
    } else if (x2Key == 1) {
        DispatchTarget<X1T, half>(targetKey, x1, x2, target, y, workspace, tilingData, pipe);
    } else {
        DispatchTarget<X1T, int32_t>(targetKey, x1, x2, target, y, workspace, tilingData, pipe);
    }
}

__aicore__ inline void DispatchCosineEmbeddingLoss(uint32_t dtypeKey, GM_ADDR x1, GM_ADDR x2, GM_ADDR target, GM_ADDR y,
                                                   GM_ADDR workspace, const CosineEmbeddingLossTilingData* tilingData,
                                                   TPipe* pipe)
{
    const uint32_t x1Key = dtypeKey / 9;
    const uint32_t x2Key = (dtypeKey / 3) % 3;
    const uint32_t targetKey = dtypeKey % 3;
    if (x1Key == 0) {
        DispatchX2<float>(x2Key, targetKey, x1, x2, target, y, workspace, tilingData, pipe);
    } else if (x1Key == 1) {
        DispatchX2<half>(x2Key, targetKey, x1, x2, target, y, workspace, tilingData, pipe);
    } else {
        DispatchX2<int32_t>(x2Key, targetKey, x1, x2, target, y, workspace, tilingData, pipe);
    }
}
} // namespace

extern "C" __global__ __aicore__ void cosine_embedding_loss(GM_ADDR x1, GM_ADDR x2, GM_ADDR target, GM_ADDR y,
                                                            GM_ADDR workspace, GM_ADDR tiling)
{
    if (g_coreType == AIC) {
        return;
    }
    if (workspace == nullptr) {
        return;
    }
    SetSysWorkspace(workspace);                   // sys area (used by SyncAll)
    GM_ADDR userWS = GetUserWorkspace(workspace); // per-core partial area
    if (userWS == nullptr) {
        return;
    }
    REGISTER_TILING_DEFAULT(CosineEmbeddingLossTilingData);
    GET_TILING_DATA_WITH_STRUCT(CosineEmbeddingLossTilingData, tilingData, tiling);
    TPipe pipe;

    DispatchCosineEmbeddingLoss(tilingData.dtypeKey, x1, x2, target, y, userWS, &tilingData, &pipe);
}
