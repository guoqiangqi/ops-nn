/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY kind, either express or implied,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file rms_norm_dynamic_mx_quant_tiling_arch35.cpp
 * \brief RmsNormDynamicMxQuant tiling implementation (arch35)
 */

#include "rms_norm_dynamic_mx_quant_tiling_arch35.h"
#include <iostream>
#include <cmath>
#include "platform/platform_info.h"

using namespace std;
using namespace ge;
using namespace AscendC;
using namespace platform_ascendc;

namespace optiling {

constexpr int64_t BLOCK_SIZE = 32;
constexpr int64_t ALIGN_FACTOR = 32;
constexpr int64_t DOUBLE_BUFFER = 2;
constexpr int64_t MAX_UB_SIZE = 253856;
constexpr int64_t RESERVED_UB = 2048;
constexpr int64_t FULL_LOAD_THRESHOLD = 4096;

ge::graphStatus TilingForRmsNormDynamicMxQuant(gert::TilingContext* context)
{
    auto xShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShapePtr);
    auto xShape = xShapePtr->GetStorageShape();
    
    int64_t numM = xShape.GetDim(0);
    int64_t numN = xShape.GetDim(xShape.GetDimNum() - 1);
    
    float epsilon = 1e-6f;
    auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const float* epsilonPtr = attrs->GetAttrPointer<float>(0);
    epsilon = (epsilonPtr != nullptr) ? *epsilonPtr : epsilon;
    
    int32_t dstType = 41;
    const int64_t* dstTypePtr = attrs->GetAttrPointer<int64_t>(1);
    dstType = (dstTypePtr != nullptr) ? static_cast<int32_t>(*dstTypePtr) : dstType;
    
    int32_t scaleAlg = 0;
    const int64_t* scaleAlgPtr = attrs->GetAttrPointer<int64_t>(2);
    scaleAlg = (scaleAlgPtr != nullptr) ? static_cast<int32_t>(*scaleAlgPtr) : scaleAlg;
    
    int32_t roundMode = 4;
    const char* roundModePtr = attrs->GetAttrPointer<char>(3);
    if (roundModePtr != nullptr) {
        std::string roundModeStr(roundModePtr);
        if (roundModeStr == "rint") {
            roundMode = 4;
        } else if (roundModeStr == "floor") {
            roundMode = 1;
        } else if (roundModeStr == "ceil") {
            roundMode = 2;
        } else if (roundModeStr == "trunc") {
            roundMode = 3;
        }
    }
    
    auto rstdShapePtr = context->GetOutputShape(2);
    bool isOutputRstd = (rstdShapePtr != nullptr);
    
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    int64_t blockDim = ascendcPlatform.GetCoreNumAiv();
    
    int64_t numBlocks = (numN + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int64_t mPerCore = (numM + blockDim - 1) / blockDim;
    int64_t mLastCore = numM - (blockDim - 1) * mPerCore;
    
    int64_t ubFactor = 0;
    int64_t ubLoop = 1;
    int64_t ubFactorTail = 0;
    int32_t isPad = 0;
    
    int32_t tilingKey = 1;
    if (numN <= FULL_LOAD_THRESHOLD) {
        tilingKey = 1;
        ubFactor = numN;
        ubLoop = 1;
        ubFactorTail = 0;
    } else {
        tilingKey = 3;
        ubFactor = 128;
        ubLoop = (numN + ubFactor - 1) / ubFactor;
        ubFactorTail = numN % ubFactor;
        if (ubFactorTail == 0) {
            ubFactorTail = ubFactor;
        }
    }
    
    isPad = (numN % BLOCK_SIZE != 0) ? 1 : 0;
    
    RmsNormDynamicMxQuantTilingData tilingData;
    tilingData.set_numM(numM);
    tilingData.set_numN(numN);
    tilingData.set_numBlocks(numBlocks);
    tilingData.set_blockDim(blockDim);
    tilingData.set_mPerCore(mPerCore);
    tilingData.set_mLastCore(mLastCore);
    tilingData.set_ubFactor(ubFactor);
    tilingData.set_ubLoop(ubLoop);
    tilingData.set_ubFactorTail(ubFactorTail);
    tilingData.set_epsilon(epsilon);
    tilingData.set_dstType(dstType);
    tilingData.set_scaleAlg(scaleAlg);
    tilingData.set_roundMode(roundMode);
    tilingData.set_isOutputRstd(isOutputRstd ? 1 : 0);
    tilingData.set_isPad(isPad);
    tilingData.set_tilingKey(tilingKey);
    
    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
    context->SetBlockDim(blockDim);
    context->SetTilingKey(tilingKey);
    
    OP_LOGD(context->GetNodeName(),
        "TilingKey[%d], numM: %ld, numN: %ld, numBlocks: %ld, "
        "blockDim: %ld, mPerCore: %ld, mLastCore: %ld, ubFactor: %ld, ubLoop: %ld, ubFactorTail: %ld, "
        "epsilon: %f, dstType: %d, scaleAlg: %d, roundMode: %d, isOutputRstd: %d, isPad: %d",
        tilingKey, numM, numN, numBlocks, blockDim, mPerCore, mLastCore, ubFactor, ubLoop, ubFactorTail, 
        epsilon, dstType, scaleAlg, roundMode, isOutputRstd ? 1 : 0, isPad);
    
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling
