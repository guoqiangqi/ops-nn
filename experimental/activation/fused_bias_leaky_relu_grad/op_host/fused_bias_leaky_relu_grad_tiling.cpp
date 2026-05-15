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
 * \file fused_bias_leaky_relu_grad_tiling.cpp
 * \brief FusedBiasLeakyReluGrad Tiling implementation
 *
 * Tiling flow:
 *   1. Get platform info (coreNum, ubSize)
 *   2. Get input shape info (totalNum, dataType)
 *   3. Get attributes (negativeSlope, scale)
 *   4. Compute split parameters (blockFactor, ubFactor)
 *   5. Set BlockDim, TilingKey
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/fused_bias_leaky_relu_grad_tiling_data.h"
#include "../op_kernel/fused_bias_leaky_relu_grad_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
// Double buffer threshold: enable double buffer when totalNum > this value.
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;

static const gert::Shape g_vec_1_shape = {1};

static inline const gert::Shape EnsureNotScalar(const gert::Shape& inShape)
{
    if (inShape.GetDimNum() == 0) {
        return g_vec_1_shape;
    }
    return inShape;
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

static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, int64_t& totalNum,
                                          ge::DataType& dataType,
                                          float& negativeSlope, float& scale)
{
    auto inputYGrad = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputYGrad);
    auto shapeYGrad = EnsureNotScalar(inputYGrad->GetStorageShape());

    auto inputFeatures = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputFeatures);
    auto shapeFeatures = EnsureNotScalar(inputFeatures->GetStorageShape());

    OP_CHECK_IF(
        shapeYGrad.GetShapeSize() != shapeFeatures.GetShapeSize(),
        OP_LOGE(context, "FusedBiasLeakyReluGrad: y_grad and features shape size mismatch: y_grad=%ld, features=%ld",
                shapeYGrad.GetShapeSize(), shapeFeatures.GetShapeSize()),
        return ge::GRAPH_FAILED);

    totalNum = shapeYGrad.GetShapeSize();

    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT16, ge::DT_FLOAT};
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();
    if (supportedDtype.count(dataType) == 0) {
        OP_LOGE(context, "FusedBiasLeakyReluGrad: unsupported dtype %d", static_cast<int>(dataType));
        return ge::GRAPH_FAILED;
    }

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const float* pNegativeSlope = attrs->GetAttrPointer<float>(0);
    negativeSlope = (pNegativeSlope != nullptr) ? *pNegativeSlope : 0.2f;
    const float* pScale = attrs->GetAttrPointer<float>(1);
    scale = (pScale != nullptr) ? *pScale : 1.414213562373f;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus FusedBiasLeakyReluGradTilingFunc(gert::TilingContext* context)
{
    // 1. Get platform info
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    // 2. Get shape and attribute info
    int64_t totalNum;
    ge::DataType dataType;
    float negativeSlope;
    float scale;
    OP_CHECK_IF(
        GetShapeAttrsInfo(context, totalNum, dataType, negativeSlope, scale) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetShapeAttrsInfo error"),
        return ge::GRAPH_FAILED);

    // 3. Get workspace size
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    // 4. Allocate tiling data
    FusedBiasLeakyReluGradTilingData* tiling =
        context->GetTilingData<FusedBiasLeakyReluGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(FusedBiasLeakyReluGradTilingData), 0,
                 sizeof(FusedBiasLeakyReluGradTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"),
        return ge::GRAPH_FAILED);

    // Empty tensor short-circuit: still need valid tiling key.
    if (totalNum == 0) {
        tiling->negativeSlope = negativeSlope;
        tiling->scale = scale;
        context->SetBlockDim(1);
        uint32_t dTypeVal = static_cast<uint32_t>(dataType);
        uint64_t useDoubleBuffer = 0;
        ASCENDC_TPL_SEL_PARAM(context, dTypeVal, useDoubleBuffer);
        return ge::GRAPH_SUCCESS;
    }

    // Multi-core split: distribute elements evenly across cores.
    int64_t typeSize = (dataType == ge::DT_FLOAT16) ? 2 : 4;
    int64_t ubBlockSize = static_cast<int64_t>(GetUbBlockSize(context)) / typeSize;  // elements per 32B block

    int64_t blockFactor = CeilAlign(CeilDiv(totalNum, coreNum), ubBlockSize);
    int64_t usedCoreNum = CeilDiv(totalNum, blockFactor);

    // Determine buffer mode (double buffer when there's enough work to amortise it).
    uint64_t useDoubleBuffer = (totalNum > MIN_SPLIT_THRESHOLD) ? 1 : 0;
    int64_t bufNum = useDoubleBuffer ? 2 : 1;

    // UB usage per element:
    //   fp32 (Direct path): 3 queued (in0, in1, out, T_IN=4B) * bufNum + 1 mult buffer (fp32) = (3*bufNum + 1) * 4 bytes
    //   fp16 (CastFp32 path): 3 queued (T_IN=2B) * bufNum + 3 fp32 work bufs (yFp32, mult, fFp32) = 3*bufNum*2 + 3*4 bytes
    int64_t bytesPerElement;
    if (dataType == ge::DT_FLOAT) {
        bytesPerElement = (3 * bufNum + 1) * 4;
    } else {
        bytesPerElement = 3 * bufNum * 2 + 3 * 4;
    }

    // Reserve a small slice for cmp mask (kernel uses it on fp16 path; harmless on fp32 path).
    constexpr int64_t CMP_MASK_RESERVE = 256;
    int64_t availableUbSize = static_cast<int64_t>(ubSize) - CMP_MASK_RESERVE;

    int64_t ubFactorRaw = availableUbSize / bytesPerElement;
    int64_t ubFactor = FloorAlign(ubFactorRaw, ubBlockSize);
    // Compare on fp32 needs 256B alignment => 64 elements; align ubFactor up to that.
    constexpr int64_t CMP_ALIGN_ELEMENTS = 64;
    ubFactor = FloorAlign(ubFactor, CMP_ALIGN_ELEMENTS);
    if (ubFactor <= 0) {
        OP_LOGE(context, "FusedBiasLeakyReluGrad: ubFactor computed as %ld (ubSize=%lu)", ubFactor, ubSize);
        return ge::GRAPH_FAILED;
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    tiling->negativeSlope = negativeSlope;
    tiling->scale = scale;

    context->SetBlockDim(usedCoreNum);

    // 5. Set TilingKey (order matches ASCENDC_TPL_ARGS_DECL)
    uint32_t dTypeVal = static_cast<uint32_t>(dataType);
    ASCENDC_TPL_SEL_PARAM(context, dTypeVal, useDoubleBuffer);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForFusedBiasLeakyReluGrad(
    [[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct FusedBiasLeakyReluGradCompileInfo {};

IMPL_OP_OPTILING(FusedBiasLeakyReluGrad)
    .Tiling(FusedBiasLeakyReluGradTilingFunc)
    .TilingParse<FusedBiasLeakyReluGradCompileInfo>(TilingParseForFusedBiasLeakyReluGrad);

} // namespace optiling
