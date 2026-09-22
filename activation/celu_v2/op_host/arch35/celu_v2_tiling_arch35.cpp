/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <cstdint>
#include <limits>
#include <set>
#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../../op_kernel/arch35/celu_v2_tiling_data.h"
#include "../../op_kernel/arch35/celu_v2_tiling_key.h"

namespace optiling {

using namespace Ops::NN::OpTiling;
constexpr int64_t BLOCK_SIZE = 32;
constexpr int64_t BUFFER_NUM = 4;
constexpr int64_t MIN_CORE_BYTES = 16 * 1024;
constexpr int64_t UB_RESERVED_BYTES = 16 * 1024;
constexpr uint32_t WS_SYS_SIZE = 512U;
constexpr size_t MAX_RANK = 8;

struct CeluV2CompileInfo {};

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    auto* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    coreNum = platform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "CeluV2 requires at least one AIV core."), return ge::GRAPH_FAILED);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0 || ubSize > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                OP_LOGE(context, "CeluV2 has an invalid UB size."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ValidateShape(gert::TilingContext* context, const gert::Shape& shape, int64_t& totalNum)
{
    const size_t rank = shape.GetDimNum();
    OP_CHECK_IF(rank > MAX_RANK, OP_LOGE(context, "CeluV2 input rank exceeds 8."), return ge::GRAPH_FAILED);
    totalNum = 1;
    for (size_t i = 0; i < rank; ++i) {
        const int64_t dim = shape.GetDim(i);
        OP_CHECK_IF(dim < 0, OP_LOGE(context, "CeluV2 input dimension %zu is negative.", i), return ge::GRAPH_FAILED);
        if (dim == 0) {
            totalNum = 0;
            continue;
        }
        OP_CHECK_IF(totalNum > 0 && totalNum > std::numeric_limits<int64_t>::max() / dim,
                    OP_LOGE(context, "CeluV2 input element count overflows int64."), return ge::GRAPH_FAILED);
        totalNum *= dim;
    }
    OP_CHECK_IF(shape.GetShapeSize() < 0 || shape.GetShapeSize() != totalNum,
                OP_LOGE(context, "CeluV2 input shape has an invalid element count."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetShapeAndDtype(gert::TilingContext* context, int64_t& totalNum, ge::DataType& dtype)
{
    auto* input = context->GetInputShape(0);
    auto* output = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, input);
    OP_CHECK_NULL_WITH_CONTEXT(context, output);
    const auto& inputShape = input->GetStorageShape();
    OP_CHECK_IF(inputShape != output->GetStorageShape(), OP_LOGE(context, "CeluV2 input and output shapes must match."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(ValidateShape(context, inputShape, totalNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "CeluV2 input shape validation failed."), return ge::GRAPH_FAILED);

    auto* inputDesc = context->GetInputDesc(0);
    auto* outputDesc = context->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputDesc);
    dtype = inputDesc->GetDataType();
    const std::set<ge::DataType> supported = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
    OP_CHECK_IF(supported.count(dtype) == 0 || outputDesc->GetDataType() != dtype,
                OP_LOGE(context, "CeluV2 has an unsupported dtype combination."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetAlpha(gert::TilingContext* context, float& alpha)
{
    alpha = 1.0f;
    auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const float* value = attrs->GetFloat(0);
        if (value != nullptr) {
            alpha = *value;
        }
    }
    OP_CHECK_IF(!std::isfinite(alpha) || alpha == 0.0f, OP_LOGE(context, "CeluV2 alpha must be finite and nonzero."),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SetWorkspace(gert::TilingContext* context)
{
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t sysWorkspaceSize = platform.GetLibApiWorkSpaceSize();
    size_t* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    OP_CHECK_IF(sysWorkspaceSize > std::numeric_limits<size_t>::max() - WS_SYS_SIZE,
                OP_LOGE(context, "CeluV2 workspace size overflows size_t."), return ge::GRAPH_FAILED);
    workspace[0] = static_cast<size_t>(sysWorkspaceSize) + WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CeluV2TilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t hardwareCoreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, hardwareCoreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "Failed to get CeluV2 platform information."), return ge::GRAPH_FAILED);

    int64_t totalNum = 0;
    ge::DataType dtype = ge::DT_UNDEFINED;
    OP_CHECK_IF(GetShapeAndDtype(context, totalNum, dtype) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "Failed to get CeluV2 shape or dtype."), return ge::GRAPH_FAILED);
    float alpha = 1.0f;
    OP_CHECK_IF(GetAlpha(context, alpha) != ge::GRAPH_SUCCESS, OP_LOGE(context, "Failed to get CeluV2 alpha."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(SetWorkspace(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "Failed to set CeluV2 workspace."),
                return ge::GRAPH_FAILED);

    auto* tiling = context->GetTilingData<CeluV2TilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(CeluV2TilingData), 0, sizeof(CeluV2TilingData)) != EOK,
                OP_LOGE(context, "Failed to initialize CeluV2 tiling data."), return ge::GRAPH_FAILED);
    tiling->totalNum = totalNum;
    tiling->alpha = alpha;

    context->SetTilingKey(GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0));
    if (totalNum == 0) {
        context->SetBlockDim(1);
        return ge::GRAPH_SUCCESS;
    }

    uint32_t typeSize = 0;
    OP_CHECK_IF(ge::TypeUtils::GetDataTypeLength(dtype, typeSize) != true || typeSize == 0,
                OP_LOGE(context, "Failed to get CeluV2 dtype size."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(totalNum > std::numeric_limits<int64_t>::max() / static_cast<int64_t>(typeSize),
                OP_LOGE(context, "CeluV2 tensor byte size overflows int64."), return ge::GRAPH_FAILED);
    const int64_t totalBytes = totalNum * static_cast<int64_t>(typeSize);

    int64_t usedCoreNum = totalBytes / MIN_CORE_BYTES;
    if (usedCoreNum < 1) {
        usedCoreNum = 1;
    }
    if (usedCoreNum > hardwareCoreNum) {
        usedCoreNum = hardwareCoreNum;
    }
    if (usedCoreNum > totalNum) {
        usedCoreNum = totalNum;
    }
    OP_CHECK_IF(usedCoreNum <= 0 || usedCoreNum > std::numeric_limits<uint32_t>::max(),
                OP_LOGE(context, "CeluV2 block dimension is out of range."), return ge::GRAPH_FAILED);
    tiling->blockFactor = totalNum / usedCoreNum;
    tiling->blockRemainder = totalNum % usedCoreNum;

    const int64_t availableUb = static_cast<int64_t>(ubSize) - UB_RESERVED_BYTES;
    OP_CHECK_IF(availableUb <= 0, OP_LOGE(context, "CeluV2 available UB is not positive."), return ge::GRAPH_FAILED);
    const int64_t bytesPerElement = BUFFER_NUM * static_cast<int64_t>(typeSize);
    const int64_t alignElements = (256 / static_cast<int64_t>(sizeof(float)) >
                                   BLOCK_SIZE / static_cast<int64_t>(typeSize)) ?
                                      256 / static_cast<int64_t>(sizeof(float)) :
                                      BLOCK_SIZE / static_cast<int64_t>(typeSize);
    int64_t tileDataNum = (availableUb / bytesPerElement / alignElements) * alignElements;
    const int64_t maxBlockNum = tiling->blockFactor + (tiling->blockRemainder > 0 ? 1 : 0);
    if (tileDataNum > maxBlockNum) {
        OP_CHECK_IF(maxBlockNum > std::numeric_limits<int64_t>::max() - (alignElements - 1),
                    OP_LOGE(context, "CeluV2 tile alignment overflows int64."), return ge::GRAPH_FAILED);
        tileDataNum = ((maxBlockNum + alignElements - 1) / alignElements) * alignElements;
    }
    OP_CHECK_IF(tileDataNum <= 0 || tileDataNum > std::numeric_limits<uint32_t>::max() ||
                    tileDataNum > std::numeric_limits<uint32_t>::max() / typeSize,
                OP_LOGE(context, "CeluV2 tile size is out of range."), return ge::GRAPH_FAILED);
    tiling->tileDataNum = tileDataNum;
    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForCeluV2([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(CeluV2).Tiling(CeluV2TilingFunc).TilingParse<CeluV2CompileInfo>(TilingParseForCeluV2);
} // namespace optiling
