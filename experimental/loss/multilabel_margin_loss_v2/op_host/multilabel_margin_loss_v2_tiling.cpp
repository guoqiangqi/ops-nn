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

/**
 * \file multilabel_margin_loss_tiling.cpp
 * \brief MultilabelMarginLoss tiling.
 *
 * Strategy: pivot row distribution across AIV cores.
 *   usedCoreNum = min(N, AIV_count)
 *   basePerCore = N / usedCoreNum
 *   pivot       = N % usedCoreNum   (first 'pivot' cores get one extra row)
 *
 * Workspace layout (used by reduce path):
 *   [0 .. usedCoreNum * sizeof(float)) - per-core partial sums (32B aligned per slot
 *                                          via stride; see kernel for the actual layout)
 */

#include <cstring>
#include <algorithm>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/multilabel_margin_loss_v2_tiling_data.h"
#include "../op_kernel/multilabel_margin_loss_v2_tiling_key.h"

namespace optiling {

constexpr int64_t REDUCTION_NONE = 0;
constexpr int64_t REDUCTION_MEAN = 1;
constexpr int64_t REDUCTION_SUM = 2;

constexpr int64_t WORKSPACE_PER_CORE_BYTES = 32;  // one 32B-aligned slot per core for partial sum

static int64_t ParseReduction(const gert::RuntimeAttrs* attrs)
{
    if (attrs == nullptr) {
        return REDUCTION_MEAN;
    }
    const char* reductionStr = attrs->GetStr(0);
    if (reductionStr != nullptr) {
        if (strcmp(reductionStr, "none") == 0) {
            return REDUCTION_NONE;
        }
        if (strcmp(reductionStr, "sum") == 0) {
            return REDUCTION_SUM;
        }
        return REDUCTION_MEAN;
    }
    const int64_t* reductionInt = attrs->GetAttrPointer<int64_t>(0);
    if (reductionInt != nullptr && *reductionInt >= REDUCTION_NONE && *reductionInt <= REDUCTION_SUM) {
        return *reductionInt;
    }
    return REDUCTION_MEAN;
}

static ge::graphStatus MultilabelMarginLossTilingFunc(gert::TilingContext* context)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    int64_t coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "[MultilabelMarginLoss] coreNum is 0"), return ge::GRAPH_FAILED);

    const gert::StorageShape* selfShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, selfShape);

    auto storageShape = selfShape->GetStorageShape();
    int64_t dimNum = storageShape.GetDimNum();
    int64_t N = 1;
    int64_t C = 1;
    if (dimNum >= 2) {
        N = storageShape.GetDim(0);
        C = storageShape.GetDim(1);
    } else if (dimNum == 1) {
        N = 1;
        C = storageShape.GetDim(0);
    }
    OP_CHECK_IF(N <= 0 || C <= 0,
        OP_LOGE(context, "[MultilabelMarginLoss] invalid shape N=%ld C=%ld", N, C),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(N > UINT32_MAX || C > UINT32_MAX,
        OP_LOGE(context, "[MultilabelMarginLoss] N or C exceeds UINT32_MAX"),
        return ge::GRAPH_FAILED);

    const auto* attrs = context->GetAttrs();
    int64_t reduction = ParseReduction(attrs);

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dtype = inputDesc->GetDataType();

    int64_t usedCoreNum = std::min<int64_t>(coreNum, N);
    if (usedCoreNum <= 0) {
        usedCoreNum = 1;
    }
    int64_t basePerCore = N / usedCoreNum;
    int64_t pivot = N % usedCoreNum;

    MultilabelMarginLossTilingData* tiling = context->GetTilingData<MultilabelMarginLossTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(MultilabelMarginLossTilingData), 0, sizeof(MultilabelMarginLossTilingData)) != EOK,
        OP_LOGE(context, "[MultilabelMarginLoss] set tiling data error"),
        return ge::GRAPH_FAILED);

    tiling->N = static_cast<uint32_t>(N);
    tiling->C = static_cast<uint32_t>(C);
    tiling->basePerCore = static_cast<uint32_t>(basePerCore);
    tiling->pivot = static_cast<uint32_t>(pivot);
    tiling->usedCoreNum = static_cast<uint32_t>(usedCoreNum);
    tiling->reductionMode = static_cast<int32_t>(reduction);
    tiling->invN = (reduction == REDUCTION_MEAN) ? (1.0f / static_cast<float>(N)) : 0.0f;

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));

    uint64_t schMode = MML_TPL_SCH_MODE_FP32;
    if (dtype == ge::DT_FLOAT) {
        schMode = MML_TPL_SCH_MODE_FP32;
    } else if (dtype == ge::DT_FLOAT16) {
        schMode = MML_TPL_SCH_MODE_FP16;
    } else if (dtype == ge::DT_BF16) {
        schMode = MML_TPL_SCH_MODE_BF16;
    } else {
        OP_LOGE(context, "[MultilabelMarginLoss] unsupported self dtype %d", dtype);
        return ge::GRAPH_FAILED;
    }
    context->SetTilingKey(GET_TPL_TILING_KEY(schMode));

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    size_t usrWorkspace = static_cast<size_t>(usedCoreNum) * WORKSPACE_PER_CORE_BYTES;
    uint64_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    currentWorkspace[0] = usrWorkspace + sysWorkspaceSize;

    OP_LOGI(context, "[MultilabelMarginLoss] N=%ld C=%ld usedCoreNum=%ld basePerCore=%ld pivot=%ld reduction=%ld dtype=%d schMode=%lu",
            N, C, usedCoreNum, basePerCore, pivot, reduction, dtype, schMode);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForMultilabelMarginLoss([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct MultilabelMarginLossCompileInfo {};

IMPL_OP_OPTILING(MultilabelMarginLossV2)
    .Tiling(MultilabelMarginLossTilingFunc)
    .TilingParse<MultilabelMarginLossCompileInfo>(TilingParseForMultilabelMarginLoss);

} // namespace optiling
