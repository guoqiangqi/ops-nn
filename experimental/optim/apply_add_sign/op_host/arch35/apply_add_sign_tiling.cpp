/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/*!
 * \file apply_add_sign_tiling.cpp
 * \brief ApplyAddSign tiling implementation (arch35)
 *
 * Inputs: var(0), m(1), lr(2), sign_decay(3), alpha(4), beta(5), grad(6)
 *
 * Tiling strategy:
 *   - Multi-core: totalNum / coreNum, aligned to DMA block (32B)
 *   - UB split: available UB / (bufferNum * typeSize), aligned to UB block
 *   - Double buffer when totalLength > 1024
 *
 * Buffer count:
 *   Single buffer (BUFFER_MODE=0): 5 queue + 3 tmp + signTmpBuf = 8 + signTmpBuf
 *   Double buffer (BUFFER_MODE=1): 10 queue + 3 tmp + signTmpBuf = 13 + signTmpBuf
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "adv_api/math/sign_tiling.h"
#include "../../op_kernel/arch35/apply_add_sign_tiling_data.h"
#include "../../op_kernel/arch35/apply_add_sign_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
// Double buffer threshold: enable double buffer when data length > this value
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;

static const gert::Shape g_vec_1_shape = {1};

static inline const gert::Shape EnsureNotScalar(const gert::Shape& in_shape) {
    if (in_shape.GetDimNum() == 0) {
        return g_vec_1_shape;
    }
    return in_shape;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetShapeInfo(gert::TilingContext* context, int64_t& totalNum, ge::DataType& dataType)
{
    // Input 0: var
    auto inputVar = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputVar);
    auto varShape = EnsureNotScalar(inputVar->GetStorageShape());
    totalNum = varShape.GetShapeSize();

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();

    // Validate dtype
    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16};
    if (supportedDtype.count(dataType) == 0) {
        OP_LOGE(context, "ApplyAddSign: unsupported dtype %d", static_cast<int>(dataType));
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ApplyAddSignTilingFunc(gert::TilingContext* context)
{
    // 1. Get platform info
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    // 2. Get shape info
    int64_t totalNum;
    ge::DataType dataType;
    OP_CHECK_IF(
        GetShapeInfo(context, totalNum, dataType) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetShapeInfo error"),
        return ge::GRAPH_FAILED);

    // 3. Get workspace size
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    // 4. Calculate tiling parameters
    int64_t typeSize = (dataType == ge::DT_FLOAT) ? 4 : 2;
    int64_t ubBlockSize = GetUbBlockSize(context);

    ApplyAddSignTilingData* tiling = context->GetTilingData<ApplyAddSignTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(ApplyAddSignTilingData), 0, sizeof(ApplyAddSignTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    tiling->totalNum = totalNum;

    // Multi-core split: blockFactor aligned to DMA block
    tiling->blockFactor = CeilAlign(CeilDiv(totalNum, coreNum), ubBlockSize);
    int64_t usedCoreNum = CeilDiv(totalNum, tiling->blockFactor);

    // Calculate Sign tmpBuffer size
    uint32_t signMaxTmp = 0, signMinTmp = 0;
    // Use blockFactor as shape for Sign tmpBuffer calculation
    int64_t signShapeSize = tiling->blockFactor;
    if (signShapeSize > tiling->ubFactor || signShapeSize <= 0) {
        // Will be recalculated after ubFactor is known; use a reasonable initial estimate
        signShapeSize = 4096;
    }
    std::vector<int64_t> shapeVec = {signShapeSize};
    ge::Shape tmpShape(shapeVec);
    AscendC::GetSignMaxMinTmpSize(tmpShape, static_cast<uint32_t>(typeSize), false, signMaxTmp, signMinTmp);
    tiling->signTmpBufSize = signMinTmp;

    // UB split calculation
    // Double buffer: 5 queue buffers * 2 + 3 tmp buffers = 13
    // Single buffer: 5 queue buffers * 1 + 3 tmp buffers = 8
    uint64_t useDoubleBuffer = (totalNum > MIN_SPLIT_THRESHOLD) ? 1 : 0;
    int64_t bufferNum = useDoubleBuffer ? 13 : 8;

    // Subtract signTmpBufSize from available UB, then divide by bufferNum
    int64_t availableUB = static_cast<int64_t>(ubSize) - static_cast<int64_t>(tiling->signTmpBufSize);
    if (availableUB <= 0) {
        OP_LOGE(context, "ApplyAddSign: UB too small for signTmpBuf");
        return ge::GRAPH_FAILED;
    }
    tiling->ubFactor = FloorAlign(FloorDiv(availableUB / typeSize, bufferNum), ubBlockSize);

    if (tiling->ubFactor <= 0) {
        OP_LOGE(context, "ApplyAddSign: ubFactor is 0, UB too small");
        return ge::GRAPH_FAILED;
    }

    // Recalculate signTmpBufSize with actual ubFactor for more accurate value
    shapeVec[0] = tiling->ubFactor;
    ge::Shape actualShape(shapeVec);
    AscendC::GetSignMaxMinTmpSize(actualShape, static_cast<uint32_t>(typeSize), false, signMaxTmp, signMinTmp);
    tiling->signTmpBufSize = signMinTmp;

    // Re-verify UB does not overflow
    int64_t totalUBUsed = bufferNum * tiling->ubFactor * typeSize + static_cast<int64_t>(tiling->signTmpBufSize);
    if (totalUBUsed > static_cast<int64_t>(ubSize)) {
        // Reduce ubFactor
        availableUB = static_cast<int64_t>(ubSize) - static_cast<int64_t>(tiling->signTmpBufSize);
        tiling->ubFactor = FloorAlign(FloorDiv(availableUB / typeSize, bufferNum), ubBlockSize);
        if (tiling->ubFactor <= 0) {
            OP_LOGE(context, "ApplyAddSign: ubFactor is 0 after re-calculation");
            return ge::GRAPH_FAILED;
        }
    }

    // Read scalar values from input tensors (1-element float32 tensors)
    // Inputs: var(0), m(1), lr(2), sign_decay(3), alpha(4), beta(5), grad(6)
    // These are available at tiling time via TilingInputsDataDependency + InputsDataDependency.
    // InputsDataDependency ensures the L2 cache key includes scalar values,
    // so the tiling function is re-called when scalar parameters change.
    auto lrTensor = context->GetInputTensor(2);
    auto signDecayTensor = context->GetInputTensor(3);
    auto alphaTensor = context->GetInputTensor(4);
    auto betaTensor = context->GetInputTensor(5);

    if (lrTensor != nullptr && lrTensor->GetData<float>() != nullptr &&
        signDecayTensor != nullptr && signDecayTensor->GetData<float>() != nullptr &&
        alphaTensor != nullptr && alphaTensor->GetData<float>() != nullptr &&
        betaTensor != nullptr && betaTensor->GetData<float>() != nullptr) {
        tiling->lrValue = lrTensor->GetData<float>()[0];
        tiling->signDecayValue = signDecayTensor->GetData<float>()[0];
        tiling->alphaValue = alphaTensor->GetData<float>()[0];
        tiling->betaValue = betaTensor->GetData<float>()[0];
    } else {
        OP_LOGE(context, "ApplyAddSign: scalar tensor data not available at tiling time, "
                "setting defaults (lr=0, signDecay=0, alpha=0, beta=0). "
                "This will produce incorrect results.");
        tiling->lrValue = 0.0f;
        tiling->signDecayValue = 0.0f;
        tiling->alphaValue = 0.0f;
        tiling->betaValue = 0.0f;
    }

    // 5. Set block dim
    context->SetBlockDim(usedCoreNum);

    // 6. Set TilingKey
    uint32_t dType = static_cast<uint32_t>(dataType);
    ASCENDC_TPL_SEL_PARAM(context, dType, useDoubleBuffer);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForApplyAddSign([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ApplyAddSignCompileInfo {};

IMPL_OP_OPTILING(ApplyAddSign)
    .Tiling(ApplyAddSignTilingFunc)
    .TilingParse<ApplyAddSignCompileInfo>(TilingParseForApplyAddSign)
    .InputsDataDependency({2, 3, 4, 5})
    .TilingInputsDataDependency({2, 3, 4, 5}, {gert::TILING_ON_HOST, gert::TILING_ON_HOST,
                                                gert::TILING_ON_HOST, gert::TILING_ON_HOST});

} // namespace optiling
