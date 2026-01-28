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
 * \file max_unpool2_d_tiling.cc
 * \brief
 */

#include "max_unpool2_d_tiling.h"
#include "platform/platform_infos_def.h"

using namespace AscendC;
namespace optiling
{
// tiling 分发入口
static ge::graphStatus Tiling4MaxUnpool2D(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "Tiling4MaxUnpool2D running MaxUnpool2D tiling.");
    ScatterElementsV2AscTiling tiling(context);
    tiling.isMaxUnpool_ = true;
    return tiling.DoTiling();
}

static ge::graphStatus TilingParse4MaxUnpool2D(gert::TilingParseContext* context)
{
    OP_LOGD(context, "TilingPrepareForMaxUnpool2D start.");
    auto compileInfo = context->GetCompiledInfo<MaxUnpool2DCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    compileInfo->workspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    uint64_t ubSizePlatForm;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    compileInfo->ubSizePlatForm = static_cast<int64_t>(ubSizePlatForm);
    OP_CHECK_IF(
        (compileInfo->ubSizePlatForm <= 0), OP_LOGE(context, "Failed to get ub size."), return ge::GRAPH_FAILED);
    OP_LOGD(context, "ub_size_platform is %lu.", compileInfo->ubSizePlatForm);
    uint64_t totalUbSize = 0;
    platformInfo->GetLocalMemSize(fe::LocalMemType::UB, totalUbSize);
    OP_LOGD(context, "total_ub_size is %lu.", totalUbSize);
    OP_LOGD(context, "TilingPrepareForMaxUnpool2D end.");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MaxUnpool2D)
    .Tiling(Tiling4MaxUnpool2D)
    .TilingParse<MaxUnpool2DCompileInfo>(TilingParse4MaxUnpool2D);
}