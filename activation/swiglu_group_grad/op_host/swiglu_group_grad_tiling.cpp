/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cmath>
#include "swiglu_group_grad_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "log/log.h"

using namespace ge;
namespace optiling {
namespace {
constexpr uint32_t DCACHE_SIZE = 32 * 1024;
constexpr int64_t PER_CORE_MIN_ELEMENTS = 1024;

int64_t CeilDiv(int64_t x, int64_t y)
{
    if (y != 0) {
        return (x + y - 1) / y;
    }
    return x;
}
} // namespace

static ge::graphStatus Tiling4SwigluGroupGrad(gert::TilingContext *context)
{
    OP_LOGD(context, "Tiling4SwigluGroupGrad start.");

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    int64_t coreNumAll = static_cast<int64_t>(ascendcPlatform.GetCoreNumAiv());
    if (coreNumAll == 0) {
        OP_LOGE(context, "coreNumAll is 0");
        return ge::GRAPH_FAILED;
    }

    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (ubSize == 0) {
        OP_LOGE(context, "ubSize is 0");
        return ge::GRAPH_FAILED;
    }

    auto gradYShape = context->GetInputShape(0);
    if (gradYShape == nullptr) {
        OP_LOGE(context, "gradYShape is null");
        return ge::GRAPH_FAILED;
    }

    auto gradYStorageShape = gradYShape->GetStorageShape();
    int64_t totalRows = 1;
    for (size_t i = 0; i < gradYStorageShape.GetDimNum() - 1; i++) {
        totalRows *= gradYStorageShape.GetDim(i);
    }
    int64_t H = gradYStorageShape.GetDim(gradYStorageShape.GetDimNum() - 1);

    float clampLimit = 0.0f;
    auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const auto* clampPtr = attrs->GetAttrPointer<float>(0);
        if (clampPtr != nullptr) {
            clampLimit = *clampPtr;
        }
    }

    int64_t blockFactor = CeilDiv(totalRows, coreNumAll);

    int64_t perCoreElements = blockFactor * H;
    if (perCoreElements < PER_CORE_MIN_ELEMENTS && H > 0) {
        int64_t minRows = CeilDiv(PER_CORE_MIN_ELEMENTS, H);
        minRows = CeilDiv(minRows, static_cast<int64_t>(32)) * 32;
        blockFactor = (blockFactor > minRows) ? blockFactor : minRows;
    }

    int64_t needCoreNum = CeilDiv(totalRows, blockFactor);
    if (needCoreNum < 1) { needCoreNum = 1; }

    const auto* weightOptShape = context->GetOptionalInputShape(2);
    const auto* groupIndexOptShape = context->GetOptionalInputShape(4);

    uint64_t hasClamp = (clampLimit > 0.0f) ? 1 : 0;
    uint64_t isWeight = (weightOptShape != nullptr) ? 1 : 0;
    uint64_t isGroupIndex = (groupIndexOptShape != nullptr) ? 1 : 0;

    int64_t groupIndexG = 0;
    if (isGroupIndex && groupIndexOptShape != nullptr) {
        auto giStorageShape = groupIndexOptShape->GetStorageShape();
        groupIndexG = 1;
        for (size_t i = 0; i < giStorageShape.GetDimNum(); i++) {
            groupIndexG *= giStorageShape.GetDim(i);
        }
        if (giStorageShape.GetDimNum() == 0) {
            groupIndexG = 0;
        }
    }

    SwigluGroupGradTilingData tilingData;
    tilingData.set_totalRows(totalRows);
    tilingData.set_H(H);
    tilingData.set_blockFactor(blockFactor);
    tilingData.set_clampLimit(clampLimit);
    tilingData.set_groupIndexG(groupIndexG);
    tilingData.set_hasWeightRuntime(static_cast<int64_t>(isWeight));
    tilingData.set_hasGroupIndexRuntime(static_cast<int64_t>(isGroupIndex));

    context->SetBlockDim(needCoreNum);

    uint64_t tilingKey = (hasClamp << 2) | (isWeight << 1) | isGroupIndex;
    context->SetTilingKey(tilingKey);

    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(sizeof(SwigluGroupGradTilingData));

    if (ubSize > DCACHE_SIZE) {
        auto localMemSize = static_cast<uint32_t>(ubSize - DCACHE_SIZE);
        context->SetLocalMemorySize(localMemSize);
    }

    size_t *workspaces = context->GetWorkspaceSizes(1);
    if (workspaces != nullptr) {
        uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
        workspaces[0] = sysWorkspaceSize;
    }

    OP_LOGD(context, "Tiling end. totalRows=%ld, H=%ld, blockFactor=%ld, cores=%ld, key=%lu",
            totalRows, H, blockFactor, needCoreNum, tilingKey);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SwigluGroupGrad).Tiling(Tiling4SwigluGroupGrad);

} // namespace optiling
