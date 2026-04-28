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
 * \file threshold_tiling.cpp
 * \brief Threshold operator host-side tiling
 */
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "op_host/tiling_templates_registry.h"
#include "../op_kernel/threshold_tiling_data.h"
#include "../op_kernel/threshold_tiling_key.h"

namespace optiling {

using namespace Ops::NN::Optiling;

constexpr uint64_t TILE_ELEMS = 8192ULL;       // elements per UB tile (~32KB at fp32)
constexpr uint64_t MIN_ELEMS_PER_CORE = 4096ULL; // dispatch overhead floor
constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t ATTR_IDX_THRESHOLD = 0;
constexpr int64_t ATTR_IDX_VALUE = 1;

struct ThresholdCompileInfo {};

static ge::graphStatus TilingParseForThreshold([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE + sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ThresholdTilingFunc(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);

    ThresholdTilingData* tiling = context->GetTilingData<ThresholdTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(ThresholdTilingData), 0, sizeof(ThresholdTilingData)) != EOK,
                OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    const gert::StorageShape* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);

    uint64_t totalElems = 1;
    auto storageShape = xShape->GetStorageShape();
    size_t dimNum = storageShape.GetDimNum();
    if (dimNum == 0) {
        totalElems = 1; // scalar
    } else {
        for (size_t i = 0; i < dimNum; i++) {
            int64_t dim = storageShape.GetDim(i);
            if (dim < 0) {
                OP_LOGE(context, "negative dim");
                return ge::GRAPH_FAILED;
            }
            totalElems *= static_cast<uint64_t>(dim);
        }
    }
    if (totalElems > UINT32_MAX) {
        OP_LOGE(context, "[Threshold] totalElems exceeds UINT32_MAX");
        return ge::GRAPH_FAILED;
    }

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const float* thresholdAttr = attrs->GetAttrPointer<float>(ATTR_IDX_THRESHOLD);
    const float* valueAttr = attrs->GetAttrPointer<float>(ATTR_IDX_VALUE);
    OP_CHECK_NULL_WITH_CONTEXT(context, thresholdAttr);
    OP_CHECK_NULL_WITH_CONTEXT(context, valueAttr);

    uint64_t tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0);
    context->SetTilingKey(tilingKey);
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    if (totalElems == 0) {
        context->SetBlockDim(1);
        tiling->totalElems = 0;
        tiling->baseElems = 0;
        tiling->pivot = 0;
        tiling->tileSize = TILE_ELEMS;
        tiling->threshold = *thresholdAttr;
        tiling->value = *valueAttr;
        return ge::GRAPH_SUCCESS;
    }

    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    // Cap usedCoreNum so each core has at least MIN_ELEMS_PER_CORE work.
    // Dispatch + sync overhead dominates a small element-wise op below this floor.
    uint64_t maxCoresByWork = (totalElems + MIN_ELEMS_PER_CORE - 1) / MIN_ELEMS_PER_CORE;
    if (maxCoresByWork == 0) {
        maxCoresByWork = 1;
    }
    uint64_t usedCoreNum = static_cast<uint64_t>(coreNum);
    if (usedCoreNum > totalElems) {
        usedCoreNum = totalElems;
    }
    if (usedCoreNum > maxCoresByWork) {
        usedCoreNum = maxCoresByWork;
    }
    if (usedCoreNum == 0) {
        usedCoreNum = 1;
    }

    uint64_t baseElems = totalElems / usedCoreNum;
    uint64_t pivot = totalElems % usedCoreNum;

    tiling->totalElems = totalElems;
    tiling->baseElems = baseElems;
    tiling->pivot = pivot;
    tiling->tileSize = TILE_ELEMS;
    tiling->threshold = *thresholdAttr;
    tiling->value = *valueAttr;

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Threshold).Tiling(ThresholdTilingFunc).TilingParse<ThresholdCompileInfo>(TilingParseForThreshold);
} // namespace optiling
