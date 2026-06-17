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
 * \file fast_hadamard_dynamic_quant_tiling.cpp
 * \brief
 */
#include <cmath>
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "../op_kernel/fast_hadamard_dynamic_quant_tiling_data.h"

namespace optiling {

constexpr uint32_t MAX_HADAMARD_N = 16384;
constexpr size_t X_IDX = 0;
constexpr size_t ATTR_HADAMARD_N = 0;

struct FastHadamardDynamicQuantCompileInfo {};

static ge::graphStatus TilingParseForFastHadamardDynamicQuant(
    [[maybe_unused]] gert::TilingParseContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus FastHadamardDynamicQuantTilingFunc(gert::TilingContext* context)
{
    FastHadamardDynamicQuantTilingData* tiling = context->GetTilingData<FastHadamardDynamicQuantTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(FastHadamardDynamicQuantTilingData), 0, sizeof(FastHadamardDynamicQuantTilingData))
            != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(aivNum == 0, OP_LOGE(context, "aivNum is 0"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(context->GetInputShape(X_IDX) == nullptr, OP_LOGE(context, "x shape is nullptr"),
        return ge::GRAPH_FAILED);
    const gert::Shape& xShape = context->GetInputShape(X_IDX)->GetStorageShape();
    size_t dimNum = xShape.GetDimNum();
    OP_CHECK_IF(dimNum == 0, OP_LOGE(context, "x rank is 0"), return ge::GRAPH_FAILED);

    int64_t totalElems = xShape.GetShapeSize();
    int64_t fullN = xShape.GetDim(dimNum - 1);
    // Row width must be a power of two in [64, 16384]: the kernel dispatches the
    // reduce/expand path on kFullN over exactly these cases.
    OP_CHECK_IF(fullN < 64 || fullN > static_cast<int64_t>(MAX_HADAMARD_N) || (fullN & (fullN - 1)) != 0,
        OP_LOGE(context, "last dim fullN=%ld must be a power of two in [64, %u]", fullN, MAX_HADAMARD_N),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(totalElems % fullN != 0, OP_LOGE(context, "total elements not divisible by fullN"),
        return ge::GRAPH_FAILED);

    // Hadamard sub-block length: attr if > 0, otherwise the whole row.
    auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* hadamardNPtr = attrs->GetAttrPointer<int64_t>(ATTR_HADAMARD_N);
    int64_t hadamardN = (hadamardNPtr != nullptr && *hadamardNPtr > 0) ? *hadamardNPtr : fullN;
    OP_CHECK_IF(hadamardN <= 1 || hadamardN > static_cast<int64_t>(MAX_HADAMARD_N) ||
            (hadamardN & (hadamardN - 1)) != 0,
        OP_LOGE(context, "hadamard_n=%ld must be a power of two in (2, %u]", hadamardN, MAX_HADAMARD_N),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(fullN % hadamardN != 0, OP_LOGE(context, "fullN must be a multiple of hadamard_n"),
        return ge::GRAPH_FAILED);

    uint32_t logHadamardN = 0;
    for (int64_t v = hadamardN; v > 1; v >>= 1) {
        ++logHadamardN;
    }

    tiling->batch = static_cast<uint32_t>(totalElems / fullN);
    tiling->fullN = static_cast<uint32_t>(fullN);
    tiling->hadamardN = static_cast<uint32_t>(hadamardN);
    tiling->logHadamardN = logHadamardN;
    tiling->invSqrtHadamardN = 1.0f / std::sqrt(static_cast<float>(hadamardN));

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = ascendcPlatform.GetLibApiWorkSpaceSize();

    uint32_t blockDim = (tiling->batch < aivNum) ? tiling->batch : aivNum;
    if (blockDim == 0) {
        blockDim = 1;
    }
    context->SetBlockDim(blockDim);
    context->SetTilingKey(0);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FastHadamardDynamicQuant)
    .Tiling(FastHadamardDynamicQuantTilingFunc)
    .TilingParse<FastHadamardDynamicQuantCompileInfo>(TilingParseForFastHadamardDynamicQuant);
} // namespace optiling
