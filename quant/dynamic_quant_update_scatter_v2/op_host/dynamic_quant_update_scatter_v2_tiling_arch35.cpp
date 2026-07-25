/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file dynamic_quant_update_scatter_v2_tiling_arch35.cpp
 * \brief DynamicQuantUpdateScatterV2 RegBase tiling for Ascend 950.
 */

#include "dynamic_quant_update_scatter_v2_tiling_arch35.h"

#include <algorithm>
#include <securec.h>
#include <string>
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include "util/math_util.h"

namespace optiling {
namespace {
constexpr size_t X_INDEX = 0;
constexpr size_t VAR_OUT_INDEX = 0;
constexpr int64_t VECTOR_LEN = 64;
constexpr int64_t WORKSPACE_BYTES = 16 * 1024 * 1024;
constexpr uint64_t TILING_KEY_REGBASE = 0;
constexpr size_t DIM_TWO = 2;
} // namespace

ge::graphStatus Tiling4DynamicQuantUpdateScatterV2Regbase(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_IF(
        platformInfo == nullptr,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "parameter", "invalid", "platformInfo is null"),
        return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    int64_t vectorCoreNum = static_cast<int64_t>(ascendcPlatform.GetCoreNumAiv());
    OP_CHECK_IF(
        vectorCoreNum <= 0,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "parameter", "invalid", "vectorCoreNum <= 0"),
        return ge::GRAPH_FAILED);

    // x shape: (..., H) ; rowLen = H ; rowNum = product of leading dims
    auto xShape = context->GetInputShape(X_INDEX);
    OP_CHECK_IF(
        xShape == nullptr,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "parameter", "invalid", "x shape is null"),
        return ge::GRAPH_FAILED);
    const auto& xStorage = xShape->GetStorageShape();
    size_t xDimNum = xStorage.GetDimNum();
    OP_CHECK_IF(
        xDimNum < DIM_TWO,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "parameter", "invalid", "x rank must be >= 2"),
        return ge::GRAPH_FAILED);
    int64_t rowLen = xStorage.GetDim(xDimNum - 1);
    OP_CHECK_IF(rowLen <= 0 || (rowLen % DIM_TWO != 0),
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "x", std::to_string(rowLen).c_str(),
                                                         "last dim must be positive and even for int4"),
                return ge::GRAPH_FAILED);
    int64_t rowNum = 1;
    for (size_t i = 0; i + 1 < xDimNum; ++i) {
        rowNum *= xStorage.GetDim(i);
    }
    OP_CHECK_IF(rowNum <= 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "parameter", "invalid",
                                                      "x row num must be positive"),
                return ge::GRAPH_FAILED);

    // var out shape: (B, S, H)
    auto varShape = context->GetOutputShape(VAR_OUT_INDEX);
    OP_CHECK_IF(
        varShape == nullptr,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "parameter", "invalid", "var out shape is null"),
        return ge::GRAPH_FAILED);
    const auto& varStorage = varShape->GetStorageShape();
    OP_CHECK_IF(
        varStorage.GetDimNum() < DIM_TWO,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "parameter", "invalid", "var rank must be >= 2"),
        return ge::GRAPH_FAILED);
    int64_t batchSize = varStorage.GetDim(0);
    int64_t dstSeqLen = varStorage.GetDim(1);

    // block-balanced core split (head cores full, one tail core)
    int64_t rowPerHeadCore = Ops::Base::CeilDiv(rowNum, vectorCoreNum);
    OP_CHECK_IF(
        rowPerHeadCore <= 0,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "parameter", "invalid", "rowPerHeadCore <= 0"),
        return ge::GRAPH_FAILED);
    int64_t coreNum = Ops::Base::CeilDiv(rowNum, rowPerHeadCore);
    int64_t rowPerTailCore = rowNum - (coreNum - 1) * rowPerHeadCore;
    int64_t alignRowLen = Ops::Base::CeilAlign(rowLen, VECTOR_LEN);

    auto rawTiling = context->GetTilingData<DynamicQuantUpdateScatterV2RegbaseTilingData>();
    OP_CHECK_IF(
        rawTiling == nullptr,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "parameter", "invalid", "GetTilingData null"),
        return ge::GRAPH_FAILED);
    (void)memset_s(rawTiling, sizeof(DynamicQuantUpdateScatterV2RegbaseTilingData), 0,
                   sizeof(DynamicQuantUpdateScatterV2RegbaseTilingData));
    rawTiling->coreNum = coreNum;
    rawTiling->rowLen = rowLen;
    rawTiling->rowPerHeadCore = rowPerHeadCore;
    rawTiling->rowPerTailCore = rowPerTailCore;
    rawTiling->batchSize = batchSize;
    rawTiling->dstSeqLen = dstSeqLen;
    rawTiling->alignRowLen = alignRowLen;
    rawTiling->outAlignLen = alignRowLen;

    auto workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_IF(
        workspaces == nullptr,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "parameter", "invalid", "workspaces null"),
        return ge::GRAPH_FAILED);
    workspaces[0] = WORKSPACE_BYTES;
    context->SetBlockDim(coreNum);
    context->SetTilingKey(TILING_KEY_REGBASE);
    OP_LOGD(context->GetNodeName(),
            "V2 RegBase tiling: cores=%ld rowLen=%ld rowPerHeadCore=%ld rowPerTailCore=%ld B=%ld S=%ld", coreNum,
            rowLen, rowPerHeadCore, rowPerTailCore, batchSize, dstSeqLen);
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling
