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
 * \file apply_adam_with_amsgrad_v2_tiling.cpp
 * \brief ApplyAdamWithAmsgradV2 tiling implementation (arch35 / Ascend950)
 *
 * TilingKey selection (D_T x K_ALIGN):
 *   TilingKey_0: D_T=C_DT_FLOAT, K_ALIGN=0  (FP32, unaligned)
 *   TilingKey_1: D_T=C_DT_FLOAT, K_ALIGN=1  (FP32, aligned)
 *
 * The 6 scalar parameters (beta1Power, beta2Power, lr, beta1, beta2, epsilon)
 * are passed via TilingData (read from Attr).  The ACLNN layer reads aclScalar
 * values and passes them as Attrs in registration order:
 *   beta1Power=0, beta2Power=1, lr=2, beta1=3, beta2=4, epsilon=5
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/apply_adam_with_amsgrad_v2_tiling_data.h"
#include "../op_kernel/apply_adam_with_amsgrad_v2_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;

// Input index (consistent with op_def)
static constexpr size_t IDX_VAR = 0;

// Attr indices (matching op_def Attr registration order)
static constexpr size_t ATTR_BETA1_POWER = 0;
static constexpr size_t ATTR_BETA2_POWER = 1;
static constexpr size_t ATTR_LR = 2;
static constexpr size_t ATTR_BETA1 = 3;
static constexpr size_t ATTR_BETA2 = 4;
static constexpr size_t ATTR_EPSILON = 5;

static const gert::Shape K_VEC_1_SHAPE = {1};

static inline const gert::Shape EnsureNotScalar(const gert::Shape& in_shape)
{
    if (in_shape.GetDimNum() == 0) {
        return K_VEC_1_SHAPE;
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

static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, int64_t& totalIdx, ge::DataType& dataType)
{
    auto varDesc = context->GetInputDesc(IDX_VAR);
    OP_CHECK_NULL_WITH_CONTEXT(context, varDesc);
    dataType = varDesc->GetDataType();

    OP_CHECK_IF(
        dataType != ge::DT_FLOAT,
        OP_LOGE(context, "ApplyAdamWithAmsgradV2: unsupported dtype %d (only DT_FLOAT)", static_cast<int>(dataType)),
        return ge::GRAPH_FAILED);

    auto varShapePtr = context->GetInputShape(IDX_VAR);
    OP_CHECK_NULL_WITH_CONTEXT(context, varShapePtr);
    auto varShape = EnsureNotScalar(varShapePtr->GetStorageShape());
    totalIdx = varShape.GetShapeSize();
    return ge::GRAPH_SUCCESS;
}

// Read 6 scalar Attrs into TilingData; pre-compute (1 - beta1) and (1 - beta2).
static ge::graphStatus ParseScalarAttrs(gert::TilingContext* context, ApplyAdamWithAmsgradV2TilingData* tiling)
{
    auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    const float* beta1PowerPtr = attrs->GetAttrPointer<float>(ATTR_BETA1_POWER);
    OP_CHECK_NULL_WITH_CONTEXT(context, beta1PowerPtr);
    const float* beta2PowerPtr = attrs->GetAttrPointer<float>(ATTR_BETA2_POWER);
    OP_CHECK_NULL_WITH_CONTEXT(context, beta2PowerPtr);
    const float* lrPtr = attrs->GetAttrPointer<float>(ATTR_LR);
    OP_CHECK_NULL_WITH_CONTEXT(context, lrPtr);
    const float* beta1Ptr = attrs->GetAttrPointer<float>(ATTR_BETA1);
    OP_CHECK_NULL_WITH_CONTEXT(context, beta1Ptr);
    const float* beta2Ptr = attrs->GetAttrPointer<float>(ATTR_BETA2);
    OP_CHECK_NULL_WITH_CONTEXT(context, beta2Ptr);
    const float* epsPtr = attrs->GetAttrPointer<float>(ATTR_EPSILON);
    OP_CHECK_NULL_WITH_CONTEXT(context, epsPtr);

    tiling->beta1Power = *beta1PowerPtr;
    tiling->beta2Power = *beta2PowerPtr;
    tiling->lr = *lrPtr;
    tiling->beta1 = *beta1Ptr;
    tiling->beta2 = *beta2Ptr;
    tiling->epsilon = *epsPtr;
    tiling->oneMinusBeta1 = 1.0f - tiling->beta1;
    tiling->oneMinusBeta2 = 1.0f - tiling->beta2;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InitTilingData(gert::TilingContext* context, ApplyAdamWithAmsgradV2TilingData*& tiling)
{
    tiling = context->GetTilingData<ApplyAdamWithAmsgradV2TilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(ApplyAdamWithAmsgradV2TilingData), 0,
                 sizeof(ApplyAdamWithAmsgradV2TilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ComputeMultiCoreSplit(gert::TilingContext* context, ge::DataType dataType,
    int64_t totalIdx, int64_t coreNum, ApplyAdamWithAmsgradV2TilingData* tiling,
    int64_t& alignElem, int64_t& usedCoreNum)
{
    constexpr int64_t TYPE_SIZE_FP32 = 4;
    int64_t ubBlockSize = Ops::Base::GetUbBlockSize(context);  // 32B
    int64_t typeSize = TYPE_SIZE_FP32;  // schema is fp32 only
    (void)dataType;
    tiling->totalNum = totalIdx;
    if (totalIdx <= 0) {
        OP_LOGE(context, "ApplyAdamWithAmsgradV2: totalIdx must > 0, got %ld", totalIdx);
        return ge::GRAPH_FAILED;
    }
    alignElem = ubBlockSize / typeSize;          // fp32: 8
    if (totalIdx < alignElem) {
        tiling->blockFactor = totalIdx;
        usedCoreNum = 1;
    } else {
        int64_t perCoreRaw = Ops::Base::CeilDiv(totalIdx, coreNum);
        tiling->blockFactor = Ops::Base::CeilAlign(perCoreRaw, alignElem);
        usedCoreNum = Ops::Base::CeilDiv(totalIdx, tiling->blockFactor);
    }
    OP_CHECK_IF(usedCoreNum == 0, OP_LOGE(context, "usedCoreNum is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ComputeUbSplit(gert::TilingContext* context, ge::DataType dataType,
    uint64_t ubSize, int64_t alignElem, ApplyAdamWithAmsgradV2TilingData* tiling)
{
    constexpr int64_t RESERVED_UB = 48 * 1024;  // 48 KB reserved for stack/registers
    // UB budget per element (fp32 path):
    //   5 input queues  x 2 (depth) x 4 (sizeof T) = 40
    //   4 output queues x 2 (depth) x 4 (sizeof T) = 32
    //   2 fp32 scratch                            = 8
    // Total ~ 80 byte/elem.  Use a slightly looser budget to leave headroom.
    constexpr int64_t BYTE_PER_ELEM = 96;
    (void)dataType;
    int64_t availableUb = static_cast<int64_t>(ubSize) - RESERVED_UB;
    OP_CHECK_IF(availableUb <= 0, OP_LOGE(context, "availableUb<=0"), return ge::GRAPH_FAILED);
    int64_t tileElem = availableUb / BYTE_PER_ELEM;
    tileElem = Ops::Base::FloorAlign(tileElem, static_cast<int64_t>(256));
    if (tileElem < alignElem) {
        tileElem = alignElem;
    }
    tiling->ubFactor = tileElem;
    return ge::GRAPH_SUCCESS;
}

static void SelectTilingKey(gert::TilingContext* context, ge::DataType dataType, int64_t totalIdx, int64_t alignElem)
{
    (void)dataType;  // schema is fp32 only
    uint32_t dtypeKey = static_cast<uint32_t>(C_DT_FLOAT);
    uint32_t isAlign = (alignElem != 0 && totalIdx % alignElem == 0) ? 1U : 0U;
    ASCENDC_TPL_SEL_PARAM(context, dtypeKey, isAlign);
}

static ge::graphStatus ApplyAdamWithAmsgradV2TilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    int64_t totalIdx = 0;
    ge::DataType dataType;
    OP_CHECK_IF(GetShapeAttrsInfo(context, totalIdx, dataType) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetShapeAttrsInfo error"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    ApplyAdamWithAmsgradV2TilingData* tiling = nullptr;
    OP_CHECK_IF(InitTilingData(context, tiling) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "InitTilingData error"), return ge::GRAPH_FAILED);

    int64_t alignElem = 0;
    int64_t usedCoreNum = 0;
    OP_CHECK_IF(ComputeMultiCoreSplit(context, dataType, totalIdx, coreNum, tiling, alignElem, usedCoreNum)
        != ge::GRAPH_SUCCESS, OP_LOGE(context, "ComputeMultiCoreSplit error"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(ComputeUbSplit(context, dataType, ubSize, alignElem, tiling) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "ComputeUbSplit error"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(ParseScalarAttrs(context, tiling) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "ParseScalarAttrs error"), return ge::GRAPH_FAILED);

    context->SetBlockDim(usedCoreNum);
    SelectTilingKey(context, dataType, totalIdx, alignElem);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForApplyAdamWithAmsgradV2([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ApplyAdamWithAmsgradV2CompileInfo {};

IMPL_OP_OPTILING(ApplyAdamWithAmsgradV2)
    .Tiling(ApplyAdamWithAmsgradV2TilingFunc)
    .TilingParse<ApplyAdamWithAmsgradV2CompileInfo>(TilingParseForApplyAdamWithAmsgradV2);

} // namespace optiling
