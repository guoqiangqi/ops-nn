/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file adaptive_max_pool3d_grad_simt_tiling.cpp
 * \brief
 */
#include <iostream>
#include "adaptive_max_pool3d_grad_tiling_arch35.h"

using namespace AdaptiveMaxPool3dGradOp;
namespace optiling {

static constexpr uint64_t DCACHE_SIZE = 128 * 1024UL;
static constexpr int64_t MAX_THREAD_NUM = 1024;
const int64_t MAX_INT32 = 2147483647;

bool AdaptiveMaxPool3dGradTilingSimt::IsCapable()
{
    return true;
}

ge::graphStatus AdaptiveMaxPool3dGradTilingSimt::DoOpTiling()
{
    OP_LOGD(context_->GetNodeName(), "Enter AdaptiveMaxPool3dGradTilingSimt DoOpTiling.");
    tilingData_->nDim = inputData.nX;
    tilingData_->cDim = inputData.cX;
    tilingData_->dInDim = inputData.dGrad;
    tilingData_->hInDim = inputData.hGrad;
    tilingData_->wInDim = inputData.wGrad;
    tilingData_->dOutDim = inputData.dX;
    tilingData_->hOutDim = inputData.hX;
    tilingData_->wOutDim = inputData.wX;
    tilingData_->isOverLap = (inputData.dGrad % inputData.dX != 0 || inputData.hGrad % inputData.hX != 0 || inputData.wGrad % inputData.wX != 0) ? 1 : 0;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveMaxPool3dGradTilingSimt::PostTiling()
{
    int64_t outDataCount = inputData.nX * inputData.cX * inputData.dX * inputData.hX * inputData.wX;
    int64_t threads = std::min(outDataCount, MAX_THREAD_NUM);
    int64_t blockNum = Ops::Base::CeilDiv(outDataCount, threads);
    blockNum = std::min(blockNum, static_cast<int64_t>(coreNum_));
    context_->SetBlockDim(blockNum);
    context_->SetLocalMemorySize(ubSize_ - DCACHE_SIZE);
    return ge::GRAPH_SUCCESS;
}

uint64_t AdaptiveMaxPool3dGradTilingSimt::GetTilingKey() const
{
    int64_t outDataCount = inputData.nX * inputData.cX * inputData.dX * inputData.hX * inputData.wX;
    int64_t inputPlaneSize = inputData.dGrad * inputData.hGrad * inputData.wGrad;
    bool needInt64 = (outDataCount > static_cast<int64_t>(MAX_INT32) ||
                      inputPlaneSize > static_cast<int64_t>(MAX_INT32));
    uint32_t idxDtype = needInt64 ? TPL_INT64 : TPL_INT32;
    uint32_t isCheckRange = 0;
    return GET_TPL_TILING_KEY(TPL_SIMT_KERNEL, idxDtype, isCheckRange);
}

REGISTER_OPS_TILING_TEMPLATE(AdaptiveMaxPool3DGrad, AdaptiveMaxPool3dGradTilingSimt, 50);
}  // namespace optiling
