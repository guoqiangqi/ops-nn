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
 * \file general_cumsum_tiling.cpp
 * \brief tiling implementation for general_cumsum
 */
#include "log/log.h"
#include "util/math_util.h"
#include "util/platform_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../../op_kernel/arch35/general_cumsum_tiling_data.h"
#include "../../op_kernel/arch35/general_cumsum_tiling_key.h"

namespace optiling {

using namespace Ops::Math::OpTiling;

constexpr uint32_t DCACHE_SIZE = 128 * 1024;
constexpr int32_t MAX_DIM = 8;

struct GeneralCumsumCompileInfo {};

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context,
    uint64_t& ubSize, int64_t& coreNum)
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

static void ComputeStrides(const int64_t* shape, int32_t dimNum, int64_t* strides)
{
    strides[dimNum - 1] = 1;
    for (int32_t i = dimNum - 2; i >= 0; i--) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
}

static ge::graphStatus GeneralCumsumTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    auto storageShape = inputShape->GetStorageShape();
    int32_t ndim = static_cast<int32_t>(storageShape.GetDimNum());
    OP_CHECK_IF(ndim > MAX_DIM,
        OP_LOGE(context, "input dims %d exceeds max %d", ndim, MAX_DIM),
        return ge::GRAPH_FAILED);

    int64_t totalElements = 1;
    int64_t shape[MAX_DIM] = {0};
    for (int32_t i = 0; i < ndim; i++) {
        shape[i] = static_cast<int64_t>(storageShape.GetDim(i));
        totalElements *= shape[i];
    }
    if (ndim == 0) {
        ndim = 1;
        shape[0] = 1;
        totalElements = 1;
    }
    int64_t stride[MAX_DIM] = {0};
    ComputeStrides(shape, ndim, stride);

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* dimPtr = attrs->GetInt(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, dimPtr);
    int32_t dim = static_cast<int32_t>(*dimPtr);
    if (dim < 0) dim += ndim;
    OP_CHECK_IF(dim < 0 || dim >= ndim,
        OP_LOGE(context, "dim %d out of range [%d, %d)", dim, -ndim, ndim),
        return ge::GRAPH_FAILED);

    int64_t scanDimSize = shape[dim];
    int64_t outerElements = (scanDimSize > 0) ? (totalElements / scanDimSize) : 0;
    int64_t scanStride = stride[dim];
    bool isInnermostDim = (dim == ndim - 1);

    int64_t needCoreNum = (outerElements < coreNum) ? outerElements : coreNum;
    if (needCoreNum < 1) needCoreNum = 1;
    int64_t perCoreScanLines = (outerElements + needCoreNum - 1) / needCoreNum;
    int64_t lastCoreScanLines = outerElements - perCoreScanLines * (needCoreNum - 1);

    GeneralCumsumTilingData* tiling = context->GetTilingData<GeneralCumsumTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(GeneralCumsumTilingData), 0,
        sizeof(GeneralCumsumTilingData)) != EOK,
        OP_LOGE(context, "memset tiling data error"), return ge::GRAPH_FAILED);

    tiling->needCoreNum = static_cast<int32_t>(needCoreNum);
    tiling->totalElements = totalElements;
    tiling->perCoreScanLines = perCoreScanLines;
    tiling->lastCoreScanLines = lastCoreScanLines;
    tiling->dim = dim;
    tiling->ndim = ndim;
    tiling->scanDimSize = scanDimSize;
    tiling->outerElements = outerElements;
    tiling->scanStride = scanStride;
    tiling->isInnermostDim = isInnermostDim ? 1 : 0;
    for (int32_t i = 0; i < ndim; i++) {
        tiling->shape[i] = shape[i];
        tiling->stride[i] = stride[i];
    }

    context->SetBlockDim(static_cast<uint32_t>(needCoreNum));
    context->SetLocalMemorySize(static_cast<uint32_t>(ubSize - DCACHE_SIZE));

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = 0;

    /* R007: encode scene mode into tiling key (dtype auto-handled by DTYPE_X, R004) */
    uint64_t tilingKey = isInnermostDim ? GET_TPL_TILING_KEY(SCH_MODE_INNERMOST)
                                        : GET_TPL_TILING_KEY(SCH_MODE_OUTER);
    context->SetTilingKey(tilingKey);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForGeneralCumsum(
    [[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(GeneralCumsum)
    .Tiling(GeneralCumsumTilingFunc)
    .TilingParse<GeneralCumsumCompileInfo>(TilingParseForGeneralCumsum);

} // namespace optiling
