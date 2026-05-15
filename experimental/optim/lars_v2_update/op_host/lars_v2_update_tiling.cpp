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
 * \file lars_v2_update_tiling.cpp
 * \brief LarsV2Update tiling (arch35).
 *
 * Tiling strategy:
 *   1. totalElements = numel(g) (input index 1).
 *   2. Multi-core split: even share with ceil-aligned blockFactor so each core
 *      owns a contiguous, 32B-aligned slice; the last core handles the (possibly
 *      shorter) tail.
 *   3. UB split: ubFactor sized for a 5-buffer fp32 layout (w/g IN, y OUT, plus
 *      one tmp scratch and a scalar staging slot), capped at 4096 elements
 *      (16 KB per buffer) which leaves comfortable headroom under the 192 KB
 *      Ascend950 UB budget.
 *   4. Attrs (hyperpara, epsilon, use_clip) are flattened into TilingData; the
 *      kernel reads coef-prologue scalars (w_square_sum, g_square_sum,
 *      weight_decay, learning_rate) directly from GM at Init time.
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/lars_v2_update_tiling_data.h"
#include "../op_kernel/lars_v2_update_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorAlign;
using Ops::Base::FloorDiv;
using Ops::Base::GetUbBlockSize;

constexpr size_t INPUT_IDX_W = 0;
constexpr size_t INPUT_IDX_G = 1;

constexpr size_t ATTR_IDX_HYPERPARA = 0;
constexpr size_t ATTR_IDX_EPSILON   = 1;
constexpr size_t ATTR_IDX_USE_CLIP  = 2;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TYPE_SIZE = 4;            // sizeof(float)
constexpr int64_t TILE_ELEM_NUM_TARGET = 4096;

// Co-resident fp32 UB tensors per tile:
//   - 2 IN queues  (w / g) x BUFFER_NUM=1                             = 2
//   - 1 OUT queue  (y)     x BUFFER_NUM=1                             = 1
//   - 1 tmp scratch buffer (g + wd*w intermediate)                    = 1
// Total                                                                = 4
// One extra slot keeps the budget conservative for future double-buffer.
constexpr int64_t UB_BUFFER_COUNT = 5;

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context,
                                       uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0,
                OP_LOGE(context, "LarsV2Update: coreNum is 0"),
                return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0,
                OP_LOGE(context, "LarsV2Update: ubSize is 0"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetShapeInfo(gert::TilingContext* context,
                                    int64_t& totalElements,
                                    ge::DataType& dataType)
{
    auto inputG = context->GetInputShape(INPUT_IDX_G);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputG);
    totalElements = inputG->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(totalElements < 0,
                OP_LOGE(context, "LarsV2Update: invalid totalElements=%ld",
                        static_cast<long>(totalElements)),
                return ge::GRAPH_FAILED);

    auto inputDesc = context->GetInputDesc(INPUT_IDX_G);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();
    OP_CHECK_IF(dataType != ge::DT_FLOAT,
                OP_LOGE(context,
                        "LarsV2Update: only float32 is supported, got %d",
                        static_cast<int>(dataType)),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus FetchAttrs(gert::TilingContext* context, LarsV2UpdateTilingData* td)
{
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const float* hyperpara = attrs->GetAttrPointer<float>(ATTR_IDX_HYPERPARA);
    const float* epsilon   = attrs->GetAttrPointer<float>(ATTR_IDX_EPSILON);
    const bool*  useClip   = attrs->GetAttrPointer<bool>(ATTR_IDX_USE_CLIP);

    td->hyperpara = (hyperpara != nullptr) ? *hyperpara : 0.001f;
    td->epsilon   = (epsilon   != nullptr) ? *epsilon   : 1e-5f;
    td->useClip   = (useClip != nullptr && *useClip) ? 1U : 0U;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus LarsV2UpdateTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"),
                return ge::GRAPH_FAILED);

    int64_t totalElements = 0;
    ge::DataType dataType = ge::DT_FLOAT;
    OP_CHECK_IF(GetShapeInfo(context, totalElements, dataType) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetShapeInfo error"),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetWorkspaceSize error"),
                return ge::GRAPH_FAILED);

    LarsV2UpdateTilingData* tiling =
        context->GetTilingData<LarsV2UpdateTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(LarsV2UpdateTilingData), 0,
                         sizeof(LarsV2UpdateTilingData)) != EOK,
                OP_LOGE(context, "set tiling data error"),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(FetchAttrs(context, tiling) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "FetchAttrs error"),
                return ge::GRAPH_FAILED);

    tiling->totalElements = totalElements;

    // Empty tensor: launcher still needs one core to satisfy the dispatch
    // contract, but the kernel will short-circuit before any compute.
    if (totalElements == 0) {
        tiling->blockFactor = 0;
        tiling->ubFactor = 0;
        context->SetBlockDim(1U);
        uint32_t dTypeVar = static_cast<uint32_t>(dataType);
        ASCENDC_TPL_SEL_PARAM(context, dTypeVar);
        return ge::GRAPH_SUCCESS;
    }

    int64_t ubBlockSize = GetUbBlockSize(context);
    OP_CHECK_IF(ubBlockSize <= 0,
                OP_LOGE(context, "LarsV2Update: invalid ubBlockSize=%ld",
                        static_cast<long>(ubBlockSize)),
                return ge::GRAPH_FAILED);

    int64_t blockFactor = CeilAlign(CeilDiv(totalElements, coreNum), ubBlockSize);
    int64_t usedCoreNum = CeilDiv(totalElements, blockFactor);

    int64_t ubCapacityElem =
        FloorAlign(FloorDiv(static_cast<int64_t>(ubSize) / TYPE_SIZE,
                            UB_BUFFER_COUNT),
                   ubBlockSize);
    OP_CHECK_IF(ubCapacityElem <= 0,
                OP_LOGE(context, "LarsV2Update: UB too small ubCapacityElem=%ld",
                        static_cast<long>(ubCapacityElem)),
                return ge::GRAPH_FAILED);

    int64_t ubFactor = (TILE_ELEM_NUM_TARGET < ubCapacityElem)
                           ? TILE_ELEM_NUM_TARGET
                           : ubCapacityElem;
    if (ubFactor > blockFactor) {
        ubFactor = FloorAlign(blockFactor, ubBlockSize);
        if (ubFactor <= 0) {
            ubFactor = ubBlockSize;
        }
    }

    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));

    OP_LOGI(context,
        "LarsV2Update Tiling: total=%ld block=%ld ub=%ld cores=%ld eta=%f eps=%f clip=%u",
        static_cast<long>(tiling->totalElements),
        static_cast<long>(tiling->blockFactor),
        static_cast<long>(tiling->ubFactor),
        static_cast<long>(usedCoreNum),
        tiling->hyperpara, tiling->epsilon, tiling->useClip);

    uint32_t dTypeVar = static_cast<uint32_t>(dataType);
    ASCENDC_TPL_SEL_PARAM(context, dTypeVar);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLarsV2Update(
    [[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LarsV2UpdateCompileInfo {};

IMPL_OP_OPTILING(LarsV2Update)
    .Tiling(LarsV2UpdateTilingFunc)
    .TilingParse<LarsV2UpdateCompileInfo>(TilingParseForLarsV2Update);

}  // namespace optiling
