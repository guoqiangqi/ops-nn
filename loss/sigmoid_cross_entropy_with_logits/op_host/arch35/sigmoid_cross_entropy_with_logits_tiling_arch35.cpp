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
 * \file sigmoid_cross_entropy_with_logits_tiling_arch35.cpp
 * \brief Host-side tiling implementation for SigmoidCrossEntropyWithLogits (Ascend950)
 */

#include "sigmoid_cross_entropy_with_logits_tiling_arch35.h"
#include "op_common/op_host/util/platform_util.h"
#include "error_util.h"
#include "util/math_util.h"
#include "loss/sigmoid_cross_entropy_with_logits/op_kernel/arch35/sigmoid_cross_entropy_with_logits_tiling_key.h"
namespace optiling {
constexpr int64_t UB_BLOCK = 32;       // UB 对齐（256 元素）
constexpr int64_t UB_BUFFER_NUM = 3;    // 3 个 UB Buffer
constexpr int64_t DOUBLE_BUFFER = 2;    // Double Buffer

ge::graphStatus TilingForSigmoidCrossEntropyWithLogits(gert::TilingContext* context) {
    SigmoidCrossEntropyWithLogitsTiling tiling(context);
    return tiling.DoTiling();
}

ge::graphStatus TilingPrepareForSigmoidCrossEntropyWithLogits(gert::TilingParseContext* context) {
    auto compileInfo = context->GetParsedCompileInfo<SigmoidCrossEntropyWithLogitsCompileInfo>();
    if (compileInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }
    
    // Get platform info
    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }
    
    compileInfo->coreNum = platformInfo->GetCoreNum();
    compileInfo->ubSize = platformInfo->GetUnifiedBufferSize();
    
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SigmoidCrossEntropyWithLogitsTiling::DoTiling() {
    // Step 1: Get shape information
    auto ret = GetShape();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    
    // Step 2: Get platform information
    ret = GetPlatformInfo();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    
    // Step 3: Compute tiling parameters
    ret = ComputeTilingParams();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    
    // Step 4: Set tiling data
    ret = SetTilingData();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    
    // Debug print
    PrintTilingData();
    
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SigmoidCrossEntropyWithLogitsTiling::GetShape() {
    auto predictShape = context_->GetInputShape(0);
    auto targetShape = context_->GetInputShape(1);
    
    if (predictShape == nullptr || targetShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    
    // Calculate total elements (reshape to 1D)
    const auto& predictStorageShape = predictShape->GetStorageShape();
    tilingParams_.totalElements = predictStorageShape.GetStorageShape().GetShapeSize();
    
    // Check input dtype
    auto predict_dtype = context_->GetInputDesc(0)->GetDataType();
    if (predict_dtype == ge::DT_FLOAT) {
        tilingParams_.dtypeSize = sizeof(float);
    } else if (predict_dtype == ge::DT_FLOAT16 || predict_dtype == ge::DT_BF16) {
        tilingParams_.dtypeSize = sizeof(uint16_t);
    } else {
        return ge::GRAPH_FAILED;
    }
    
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SigmoidCrossEntropyWithLogitsTiling::GetPlatformInfo() {
    auto platformInfo = context_->GetPlatformInfo();
    if (platformInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    tilingParams_.totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    tilingParams_.ubSize = ubSize;
    tilingParams_.workspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SigmoidCrossEntropyWithLogitsTiling::ComputeTilingParams() {
    // Multi-core splitting (aligned to 512 elements)
    int64_t maxCoreNum = tilingParams_.totalCoreNum;
    int64_t onceFactor = (tilingParams_.totalElements + maxCoreNum - 1) / maxCoreNum;
    int64_t realCore = (tilingParams_.totalElements + onceFactor - 1) / onceFactor;
    
    // Determine used core number
    tilingParams_.usedCoreNum =realCore;
    
    // Block splitting (elements per core)
    tilingParams_.blockFormer = onceFactor;
    
    // Tail block for last core
    int64_t totalProcessed = tilingParams_.blockFormer * (tilingParams_.usedCoreNum - 1);
    tilingParams_.blockTailCore = tilingParams_.totalElements - (realCore - 1) * onceFactor;
    
    // UB splitting (3 buffers with double buffering)
    // Available UB per iteration: ubSize / (UB_BUFFER_NUM * DOUBLE_BUFFER)
    int64_t availableUbPerBuffer = tilingParams_.ubSize / (UB_BUFFER_NUM * DOUBLE_BUFFER);
    
    // Max elements per UB buffer iteration
    int64_t maxUbElements = availableUbPerBuffer / tilingParams_.dtypeSize;
    int64_t oneblock = UB_BLOCK / tilingParams_.dtypeSize;
    maxUbElements =(maxUbElements / oneblock) * oneblock;
    
    // Align to UB_ALIGN (256 elements)
    tilingParams_.ubFormer = maxUbElements;
    
    // UB loop count per core
    tilingParams_.ubLoopNum = (onceFactor + maxUbElements - 1) / maxUbElements;
    
    // UB tail elements
    tilingParams_.ubTail = onceFactor - (tilingParams_.ubLoopNum - 1)* maxUbElements;

    tilingParams_.ubLoopNumT = (tilingParams_.blockTailCore + maxUbElements - 1) / maxUbElements;
    
    // UB tail elements
    tilingParams_.ubTailT = tilingParams_.blockTailCore - (tilingParams_.ubLoopNumT - 1)* maxUbElements;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SigmoidCrossEntropyWithLogitsTiling::SetTilingData() {
    tilingData_ = context_->GetTilingData<SigmoidCrossEntropyWithLogitsTilingData>();
    if (tilingData_ == nullptr) {
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF((memset_s(tilingData_, sizeof(SigmoidCrossEntropyWithLogitsTilingData), 0,
        sizeof(SigmoidCrossEntropyWithLogitsTilingData)) != EOK),
        OP_LOGE(context_->GetNodeName(), "memset tilingData failed"), return ge::GRAPH_FAILED);
    
    tilingData_->totalElements = tilingParams_.totalElements;
    tilingData_->usedCoreNum = tilingParams_.usedCoreNum;
    tilingData_->blockFormer = tilingParams_.blockFormer;
    tilingData_->ubFormer = tilingParams_.ubFormer;
    tilingData_->ubLoopNum = tilingParams_.ubLoopNum;
    tilingData_->ubTail = tilingParams_.ubTail;
    tilingData_->ubLoopNumT = tilingParams_.ubLoopNumT;
    tilingData_->ubTailT = tilingParams_.ubTailT;
    
    // Set tiling key and workspace size
    int64_t tilingKey = GET_TPL_TILING_KEY(0);
    context_->SetTilingKey(tilingKey);
    context_->SetBlockDim(tilingParams_.usedCoreNum);
  //  size_t workspaceSize = 0;
  //  context_->SetWorkspaceSize(workspaceSize);
    size_t *workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = tilingParams_.workspaceSize;
    
    return ge::GRAPH_SUCCESS;
}

void SigmoidCrossEntropyWithLogitsTiling::PrintTilingData() {
    OP_LOGI(context_->GetNodeName(),
        "TilingData usedCoreNum: %ld, totalElements: %ld, "
        "blockFormer: %ld, ubFormer: %ld, ubLoopNum: %ld, "
        "ubTail: %ld, ubLoopNumT: %ld, ubTailT: %ld ",
        tilingData_->usedCoreNum, tilingData_->totalElements, tilingData_->blockFormer, tilingData_->ubFormer,
        tilingData_->ubLoopNum, tilingData_->ubTail, tilingData_->ubLoopNumT, tilingData_->ubTailT);
}

IMPL_OP_OPTILING(SigmoidCrossEntropyWithLogits)
    .Tiling(TilingForSigmoidCrossEntropyWithLogits)
    .TilingParse<SigmoidCrossEntropyWithLogitsCompileInfo>(TilingPrepareForSigmoidCrossEntropyWithLogits);

} // namespace optiling
