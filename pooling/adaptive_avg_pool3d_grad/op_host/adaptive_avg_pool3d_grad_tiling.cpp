/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file adaptive_avg_pool3d_grad_tiling.cpp
 * \brief
 */

#include "adaptive_avg_pool3d_grad_tiling.h"
#include <iostream>
#include "op_host/tiling_util.h"

using Ops::NN::Optiling::TilingRegistry;

namespace optiling {

ge::graphStatus TilingPrepare4AdaptiveAvgPool3dGrad(gert::TilingParseContext* context)
{
    auto nodeName = context->GetNodeName();
    OP_LOGD(nodeName, "TilingPrepare4AdaptiveAvgPool3dGrad start.");

    auto compileInfo = context->GetCompiledInfo<AdaptiveAvgPool3dGradCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);

    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF((compileInfo->coreNum <= 0),
        OP_LOGE(nodeName, "Failed to get core num."),
        return ge::GRAPH_FAILED);

    compileInfo->sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();

    uint64_t ubSizePlatForm = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    compileInfo->ubSizePlatForm = ubSizePlatForm;
    OP_CHECK_IF((compileInfo->ubSizePlatForm <= 0),
        OP_LOGE(nodeName, "Failed to get ub size."),
        return ge::GRAPH_FAILED);

    OP_LOGD(nodeName, "TilingPrepare4AdaptiveAvgPool3dGrad end.");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingFunc4AdaptiveAvgPool3dGrad(gert::TilingContext* context)
{
    if (!Ops::NN::OpTiling::IsRegbaseSocVersion(context_)) {
        AdaptiveAvgPool3dGradTiling tilingObject(context);
        if (tilingObject.Init() != ge::GRAPH_SUCCESS) {
            OP_LOGE(context, "Init failed!");
            return ge::GRAPH_FAILED;
        }
        return tilingObject.RunKernelTiling();
    } else {
        return TilingRegistry::GetInstance().DoTilingImpl(context);
    }
    
}

IMPL_OP_OPTILING(AdaptiveAvgPool3dGrad)
    .Tiling(TilingFunc4AdaptiveAvgPool3dGrad)
    .TilingParse<AdaptiveAvgPool3dGradCompileInfo>(TilingPrepare4AdaptiveAvgPool3dGrad);

}  // namespace optiling