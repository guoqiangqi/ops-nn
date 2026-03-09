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
 * \file adaptive_avg_pool3d_grad_tiling_legacy.cpp
 * \brief
 */

#include "adaptive_avg_pool3d_grad_tiling.h"
#include "op_host/tiling_util.h"

namespace optiling {

ge::graphStatus AdaptiveAvgPool3dGradTiling::GetShapeAttrsInfo()
{
    OP_LOGD(context, "Enter AdaptiveAvgPool3dGradTiling legacy GetShapeAttrsInfo.");
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    auto socVersion = ascendcPlatform.GetSocVersion();
    if (Ops::NN::OpTiling::IsRegbaseSocVersion(context_)) {
        // Skip the current template
        return ge::GRAPH_PARAM_INVALID;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool3dGradTiling::GetPlatformInfo()
{
    return ge::GRAPH_SUCCESS;
}

bool AdaptiveAvgPool3dGradTiling::IsCapable()
{
    return true;
}

ge::graphStatus AdaptiveAvgPool3dGradTiling::DoOpTiling()
{
    auto ret = Init();
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "AdaptiveAvgPool3dGrad legacy Init failed."),
        return ret);

    SetBaseTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool3dGradTiling::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool3dGradTiling::PostTiling()
{
    return ge::GRAPH_SUCCESS;
}

uint64_t AdaptiveAvgPool3dGradTiling::GetTilingKey() const
{
    return static_cast<uint64_t>(tilingKey);
}

REGISTER_TILING_TEMPLATE("AdaptiveAvgPool3dGrad", AdaptiveAvgPool3dGradTiling, 12);

} // namespace optiling