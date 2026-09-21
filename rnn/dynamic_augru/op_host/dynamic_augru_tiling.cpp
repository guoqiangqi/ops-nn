/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file dynamic_augru_tiling.cpp
 * \brief Shared attribute validation, platform parsing and tiling entry.
 */

#include "dynamic_augru_tiling.h"
#include "op_common/log/log.h"
#include "arch35/dynamic_augru_tiling_arch35.h"
#include "op_common/op_host/util/platform_util.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
// Return the unsupported attribute name, or nullptr for a supported configuration.
// Exact comparisons also reject NaN/Inf for the two fixed floating-point attributes.
const char* InvalidDynamicAUGRUAttribute(const DynamicAUGRUAttributes& attrs)
{
    if (attrs.direction != "UNIDIRECTIONAL") {
        return "direction";
    }
    if (attrs.cellDepth != 1) {
        return "cell_depth";
    }
    if (attrs.keepProb != 1.0F) {
        return "keep_prob";
    }
    if (attrs.cellClip != -1.0F) {
        return "cell_clip";
    }
    if (attrs.numProj != 0) {
        return "num_proj";
    }
    if (!attrs.timeMajor) {
        return "time_major";
    }
    if (attrs.activation != "tanh") {
        return "activation";
    }
    if (attrs.gateOrder != "zrh" && attrs.gateOrder != "rzh") {
        return "gate_order";
    }
    if (!attrs.resetAfter) {
        return "reset_after";
    }
    // Both bool values of is_training are legal. Both compute all seven outputs.
    return nullptr;
}

ge::graphStatus TilingPrepare4DynamicAUGRU(gert::TilingParseContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto compileInfo = context->GetCompiledInfo<DynamicAUGRUCompileInfo>();
    if (compileInfo == nullptr) {
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "DynamicAUGRU compile info is null during platform parsing.");
        return ge::GRAPH_FAILED;
    }
    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "DynamicAUGRU platform info is null.");
        return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);

    compileInfo->aicCoreNum = platform.GetCoreNumAic();
    compileInfo->aivCoreNum = platform.GetCoreNumAiv();
    compileInfo->isArch35 = platform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND950;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->ubSize);
    compileInfo->blockSize = Ops::Base::GetUbBlockSize(context);
    compileInfo->vectorLength = Ops::Base::GetVRegSize(context);

    if (!compileInfo->isArch35 || compileInfo->aicCoreNum == 0 || compileInfo->aivCoreNum == 0 ||
        compileInfo->ubSize == 0 || compileInfo->blockSize == 0 || compileInfo->vectorLength == 0) {
        OP_LOGE_WITHOUT_REPORT(
            context->GetNodeName(),
            "Expected Ascend950 with nonzero resources; arch35=%d AIC=%u AIV=%u UB=%lu block=%lu vector=%u.",
            compileInfo->isArch35, compileInfo->aicCoreNum, compileInfo->aivCoreNum, compileInfo->ubSize,
            compileInfo->blockSize, compileInfo->vectorLength);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tiling4DynamicAUGRU(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto compileInfo = context->GetCompileInfo<DynamicAUGRUCompileInfo>();
    if (compileInfo == nullptr) {
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "DynamicAUGRU compile info is null during runtime tiling.");
        return ge::GRAPH_FAILED;
    }
    // Only the configured arch35 target is currently supported. Extend dispatch here when migrating 910B/910C.
    return Tiling4DynamicAUGRUArch35(context, compileInfo);
}

IMPL_OP_OPTILING(DynamicAUGRU)
    .Tiling(Tiling4DynamicAUGRU)
    .TilingParse<DynamicAUGRUCompileInfo>(TilingPrepare4DynamicAUGRU);
} // namespace optiling
