/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file elu_grad_v2_tiling.cpp
 */
#include <algorithm>
#include <cstdint>

#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/elu_grad_v2_tiling_data.h"

namespace optiling {
namespace {
constexpr uint32_t FLOAT32_SIZE = 4U;
constexpr uint32_t FLOAT16_SIZE = 2U;
constexpr uint32_t MAX_VECTOR_CORE_NUM = 64U;
constexpr uint32_t UB_BUFFER_COUNT = 9U;
constexpr uint32_t WORKSPACE_SLOTS = 1U;

struct EluGradV2CompileInfo {
};

uint32_t GetTypeSize(ge::DataType dt)
{
    return dt == ge::DT_FLOAT ? FLOAT32_SIZE : FLOAT16_SIZE;
}

uint32_t AlignDown(uint32_t value, uint32_t factor)
{
    if (factor == 0U) {
        return value;
    }
    return (value / factor) * factor;
}

uint32_t Max(uint32_t lhs, uint32_t rhs)
{
    return lhs > rhs ? lhs : rhs;
}
} // namespace

static ge::graphStatus TilingParseForEluGradV2([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingFuncEluGradV2(gert::TilingContext* context)
{
    auto* platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    uint32_t coreNum = ascendcPlatform.GetCoreNum();
    coreNum = std::min(coreNum, MAX_VECTOR_CORE_NUM);

    auto* inputShape = context->GetInputShape(0);
    auto* inputDesc = context->GetInputDesc(0);
    auto* attrs = context->GetAttrs();
    if (inputShape == nullptr || inputDesc == nullptr || attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }

    uint32_t totalLength = inputShape->GetStorageShape().GetShapeSize();
    uint32_t typeSize = GetTypeSize(inputDesc->GetDataType());
    uint32_t alignNum = 32U / typeSize;

    // Large tensors are dominated by per-tile Copy/Compute/CopyOut + barrier overhead; allow a
    // larger max tile (same kernel math) by using a smaller UB divisor only when totalLength
    // is in the large regime. Medium/small keep the conservative budget.
    uint32_t ubBudgetDivisor = UB_BUFFER_COUNT;
    if (totalLength >= ELU_GRAD_V2_LARGE_SHAPE_THRESHOLD) {
        ubBudgetDivisor = UB_BUFFER_COUNT_LARGE;
    }
    uint32_t tilingSize = static_cast<uint32_t>((ubSize / 32U / 2U) / ubBudgetDivisor);
    tilingSize = (tilingSize <= ubBudgetDivisor) ? tilingSize : (tilingSize / ubBudgetDivisor * ubBudgetDivisor);

    uint32_t rawBlockSize = tilingSize * alignNum;
    rawBlockSize = AlignDown(rawBlockSize, ELU_GRAD_V2_COMPUTE_CHUNK);
    rawBlockSize = Max(rawBlockSize, ELU_GRAD_V2_COMPUTE_CHUNK);

    // Keep medium tensors on 1024-element tiles for parallelism, then grow the tile
    // with per-core workload so large tensors spend less time on repeated copy/queue overhead.
    uint32_t targetBlockSize = ELU_GRAD_V2_COMPUTE_CHUNK;
    if (coreNum > 0U && totalLength >= coreNum * ELU_GRAD_V2_COMPUTE_CHUNK) {
        targetBlockSize = AlignDown(totalLength / coreNum, ELU_GRAD_V2_COMPUTE_CHUNK);
        targetBlockSize = Max(targetBlockSize, ELU_GRAD_V2_COMPUTE_CHUNK);
    }

    uint32_t blockSize = std::min(rawBlockSize, targetBlockSize);

    uint32_t usedCoreNum = 1U;
    uint32_t coreSize = 0U;
    uint32_t coreRemain = totalLength;
    if (totalLength >= blockSize) {
        usedCoreNum = std::min(coreNum, totalLength / blockSize);
        usedCoreNum = std::max(usedCoreNum, 1U);
        coreSize = (totalLength / usedCoreNum / blockSize) * blockSize;
        coreRemain = totalLength - usedCoreNum * coreSize;
    }

    auto* tiling = context->GetTilingData<EluGradV2TilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }

    tiling->totalLength = totalLength;
    tiling->alignNum = alignNum;
    tiling->tilingSize = blockSize / alignNum;
    tiling->blockSize = blockSize;
    tiling->coreNum = usedCoreNum;
    tiling->coreSize = coreSize;
    tiling->coreRemain = coreRemain;
    tiling->alpha = static_cast<float>(*(attrs->GetFloat(0)));
    tiling->scale = static_cast<float>(*(attrs->GetFloat(1)));
    tiling->inputScale = static_cast<float>(*(attrs->GetFloat(2)));
    tiling->isResult = *(attrs->GetBool(3));

    size_t* workspace = context->GetWorkspaceSizes(WORKSPACE_SLOTS);
    if (workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = 0U;

    context->SetBlockDim(usedCoreNum);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(EluGradV2).Tiling(TilingFuncEluGradV2).TilingParse<EluGradV2CompileInfo>(TilingParseForEluGradV2);
} // namespace optiling
