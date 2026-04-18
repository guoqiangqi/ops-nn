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
 * \file apply_adadelta_tiling.cpp
 * \brief ApplyAdadelta tiling implementation (arch35)
 *
 * TilingKey selection:
 *   TilingKey_0: D_T_X=C_DT_FLOAT,   BUFFER_MODE=0  (FP32, single buffer)
 *   TilingKey_1: D_T_X=C_DT_FLOAT,   BUFFER_MODE=1  (FP32, double buffer)
 *   TilingKey_2: D_T_X=C_DT_FLOAT16, BUFFER_MODE=0  (FP16, single buffer)
 *   TilingKey_3: D_T_X=C_DT_FLOAT16, BUFFER_MODE=1  (FP16, double buffer)
 *
 * Scalar parameters (lr, rho, epsilon) are passed via TilingData.
 * The ACLNN layer reads aclScalar values and writes them into attrs
 * named "lr", "rho", "epsilon" for the Tiling function to extract.
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/apply_adadelta_tiling_data.h"
#include "../op_kernel/apply_adadelta_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;

// UB tensor slot count per TilingKey (see DESIGN.md 3.4.7/3.5.6/3.6.6/3.7.6)
// FP32 single buffer: 7 Que x 1 + 2 TBuf = 9 float slots
// FP32 double buffer: 7 Que x 2 + 2 TBuf = 16 float slots
// FP16 single buffer: 7 Que x 1 (half) + 6 fp32 TBuf
//   = 7 * ubFactor * 2 + 6 * ubFactor * 4 = 38 bytes/elem
//   Equivalent float slots = 38 / 4 = 9.5, round up to 10
// FP16 double buffer: 7 Que x 2 (half) + 6 fp32 TBuf
//   = 14 * ubFactor * 2 + 6 * ubFactor * 4 = 52 bytes/elem
//   Equivalent float slots = 52 / 4 = 13
//
// Note: BUFFER_MODE only affects TQue (which may be double-buffered via
// BUFFER_NUM=2); TBuf is NEVER double-buffered regardless of BUFFER_MODE.
// The "+2 TBuf" / "+6 fp32 TBuf" terms above stay constant across both
// single-buffer and double-buffer paths.
static int64_t GetTensorSlots(ge::DataType dataType, uint64_t bufferMode)
{
    if (dataType == ge::DT_FLOAT) {
        return bufferMode ? 16 : 9;
    } else {
        // FP16: queues are half-sized (2B), fp32 TBuf are float-sized (4B)
        // Single: 7 * 2B + 6 * 4B = 38B per elem / 4B = 9.5 => round up to 10
        // Double: 14 * 2B + 6 * 4B = 52B per elem / 4B = 13
        return bufferMode ? 13 : 10;
    }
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

static ge::graphStatus ApplyAdadeltaTilingFunc(gert::TilingContext* context)
{
    // 1. Platform info
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    // 2. Shape / dtype info
    auto varShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, varShape);
    int64_t totalNum = varShape->GetStorageShape().GetShapeSize();

    auto varDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, varDesc);
    ge::DataType dataType = varDesc->GetDataType();

    // 3. Workspace (this operator needs no workspace)
    size_t* ws = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, ws);
    ws[0] = WS_SYS_SIZE;

    // 4. Empty tensor fast path
    if (totalNum == 0) {
        context->SetBlockDim(1);
        uint32_t dTypeX = static_cast<uint32_t>(dataType);
        uint32_t bufMode = 0;
        ASCENDC_TPL_SEL_PARAM(context, dTypeX, bufMode);
        return ge::GRAPH_SUCCESS;
    }

    // 5. Set up TilingData
    int64_t ubBlockSize = GetUbBlockSize(context);
    ApplyAdadeltaTilingData* tiling = context->GetTilingData<ApplyAdadeltaTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(*tiling), 0, sizeof(*tiling)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    tiling->totalNum = totalNum;

    // 6. Multi-core split
    tiling->blockFactor = CeilAlign(CeilDiv(totalNum, coreNum), ubBlockSize);
    int64_t usedCoreNum = CeilDiv(totalNum, tiling->blockFactor);

    // 7. UB split
    uint64_t bufferMode = (totalNum > MIN_SPLIT_THRESHOLD) ? 1 : 0;
    int64_t slots = GetTensorSlots(dataType, bufferMode);
    int64_t elemBytes = 4;  // Internal computation in fp32 (4 bytes per element unit)
    tiling->ubFactor = FloorAlign(
        FloorDiv(static_cast<int64_t>(ubSize) / elemBytes, slots), ubBlockSize);

    // 8. Read scalar parameters from attrs (set by ACLNN L0 API)
    // Attr order matches op_def: lr(0), rho(1), epsilon(2)
    // Defensive: attrs / each GetFloat must be non-null; epsilon must be > 0
    // (epsilon == 0 would trigger Div-by-zero in the denominator sqrt(accum+eps)).
    auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    const float* lrPtr = attrs->GetFloat(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, lrPtr);
    const float* rhoPtr = attrs->GetFloat(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, rhoPtr);
    const float* epsPtr = attrs->GetFloat(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, epsPtr);

    OP_CHECK_IF(
        *epsPtr <= 0.0f,
        OP_LOGE(context, "epsilon must be > 0, got %f", *epsPtr),
        return ge::GRAPH_FAILED);

    tiling->lr = *lrPtr;
    tiling->rho = *rhoPtr;
    tiling->oneMinusRho = 1.0f - *rhoPtr;
    tiling->epsilon = *epsPtr;

    context->SetBlockDim(usedCoreNum);

    // 9. Select TilingKey
    uint32_t dTypeX = static_cast<uint32_t>(dataType);
    ASCENDC_TPL_SEL_PARAM(context, dTypeX, static_cast<uint32_t>(bufferMode));

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForApplyAdadelta([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ApplyAdadeltaCompileInfo {};

IMPL_OP_OPTILING(ApplyAdadelta)
    .Tiling(ApplyAdadeltaTilingFunc)
    .TilingParse<ApplyAdadeltaCompileInfo>(TilingParseForApplyAdadelta);

} // namespace optiling
