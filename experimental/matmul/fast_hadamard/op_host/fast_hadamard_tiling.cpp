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
 * \file fast_hadamard_tiling.cpp
 * \brief
 */
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "../op_kernel/fast_hadamard_tiling_data.h"

namespace optiling {

// Largest n the kernel dispatches (matches FAST_HADAMARD_BATCHED_CASES in the kernel).
constexpr uint32_t MAX_HADAMARD_N = 16384;

struct FastHadamardCompileInfo {};

static ge::graphStatus TilingParseForFastHadamard([[maybe_unused]] gert::TilingParseContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus FastHadamardTilingFunc(gert::TilingContext* context)
{
    FastHadamardTilingData* tiling = context->GetTilingData<FastHadamardTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(FastHadamardTilingData), 0, sizeof(FastHadamardTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    // Platform: vector core count + system workspace.
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(aivNum == 0, OP_LOGE(context, "aivNum is 0"), return ge::GRAPH_FAILED);

    // Shape: last dim is the transform length n; the remaining dims fold into batch.
    OP_CHECK_IF(context->GetInputShape(0) == nullptr, OP_LOGE(context, "InputShape is nullptr"),
        return ge::GRAPH_FAILED);
    const gert::Shape& xShape = context->GetInputShape(0)->GetStorageShape();
    size_t dimNum = xShape.GetDimNum();
    OP_CHECK_IF(dimNum == 0, OP_LOGE(context, "input rank is 0"), return ge::GRAPH_FAILED);

    int64_t totalElems = xShape.GetShapeSize();
    int64_t n = xShape.GetDim(dimNum - 1);
    OP_CHECK_IF(n <= 1 || n > static_cast<int64_t>(MAX_HADAMARD_N),
        OP_LOGE(context, "last dim n=%ld out of supported range (2, %u]", n, MAX_HADAMARD_N),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF((n & (n - 1)) != 0, OP_LOGE(context, "last dim n=%ld is not a power of two", n),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(totalElems % n != 0, OP_LOGE(context, "total elements not divisible by n"),
        return ge::GRAPH_FAILED);

    uint32_t logN = 0;
    for (int64_t v = n; v > 1; v >>= 1) {
        ++logN;
    }

    tiling->batch = static_cast<uint32_t>(totalElems / n);
    tiling->n = static_cast<uint32_t>(n);
    tiling->logN = logN;

    // No user workspace; reserve only the framework system workspace.
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = ascendcPlatform.GetLibApiWorkSpaceSize();

    // One block per vector core; the kernel splits batch internally across cores.
    uint32_t blockDim = (tiling->batch < aivNum) ? tiling->batch : aivNum;
    if (blockDim == 0) {
        blockDim = 1;
    }
    context->SetBlockDim(blockDim);
    context->SetTilingKey(0);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FastHadamard).Tiling(FastHadamardTilingFunc).TilingParse<FastHadamardCompileInfo>(
    TilingParseForFastHadamard);
} // namespace optiling
