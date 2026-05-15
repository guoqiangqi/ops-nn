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
 * @file silu_grad_tiling.cpp
 */
#include <algorithm>
#include <cstdint>
#include "../op_kernel/silu_grad_tiling_data.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {
constexpr uint32_t FLOAT32_SIZE = 4U;
constexpr uint32_t FLOAT16_SIZE = 2U;
constexpr uint32_t MAX_VECTOR_CORE_NUM = 64U;
constexpr uint32_t WORKSPACE_SLOTS = 1U;
constexpr uint32_t BLOCK_SIZE = 32U;

struct SiluGradCompileInfo {
};

uint32_t GetTypeSize(ge::DataType dt)
{
    if (dt == ge::DT_FLOAT) {
        return FLOAT32_SIZE;
    }
    if (dt == ge::DT_BF16) {
        return FLOAT16_SIZE;
    }
    return FLOAT16_SIZE;
}

uint32_t GetUbBufferCount(uint32_t typeSize)
{
    // FP32:  3个队列(各2buf×4B) + 3个计算buf(×4B) = 24+12 = 36字节 → 36/4 = 9
    // FP16/BF16: 3个队列(各2buf×2B) + 3个计算buf(×4B) + 3个castbuf(×4B) = 12+12+12 = 36字节 → 36/2 = 18
    return 36U / typeSize;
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

static ge::graphStatus TilingParseForSiluGrad([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingFuncSiluGrad(gert::TilingContext* context)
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
    if (inputShape == nullptr || inputDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }

    uint32_t totalLength = inputShape->GetStorageShape().GetShapeSize();
    uint32_t typeSize = GetTypeSize(inputDesc->GetDataType());
    uint32_t alignNum = BLOCK_SIZE / typeSize;

    // 计算 tile 大小
    uint32_t tileBlockNum = (ubSize / BLOCK_SIZE) / GetUbBufferCount(typeSize);
    uint32_t tilingSize = tileBlockNum * alignNum;
    tilingSize = tilingSize >= 1 ? tilingSize : 1;

    uint32_t blockSize = tilingSize * typeSize;

    uint32_t usedCoreNum = 1U;
    uint32_t coreSize = 0U;
    uint32_t coreRemain = totalLength;
    if (totalLength >= blockSize / typeSize) {
        usedCoreNum = std::min(coreNum, totalLength / (blockSize / typeSize));
        usedCoreNum = std::max(usedCoreNum, 1U);
        coreSize = (totalLength / usedCoreNum / (blockSize / typeSize)) * (blockSize / typeSize);
        coreSize = AlignDown(coreSize, alignNum);
        coreRemain = totalLength - usedCoreNum * coreSize;
    }

    auto* tiling = context->GetTilingData<SiluGradTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }

    tiling->totalLength = totalLength;
    tiling->alignNum = alignNum;
    tiling->tilingSize = tilingSize;
    tiling->blockSize = blockSize;
    tiling->coreNum = usedCoreNum;
    tiling->coreSize = coreSize;
    tiling->coreRemain = coreRemain;
    tiling->sizeofdatatype = typeSize;

    size_t* workspace = context->GetWorkspaceSizes(WORKSPACE_SLOTS);
    if (workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = 0U;

    context->SetBlockDim(usedCoreNum);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SiluGrad).Tiling(TilingFuncSiluGrad).TilingParse<SiluGradCompileInfo>(TilingParseForSiluGrad);
} // namespace optiling