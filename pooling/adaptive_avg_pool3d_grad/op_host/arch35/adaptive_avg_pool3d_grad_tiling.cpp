/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file avg_pool_v2_grad_tiling.cpp
 * \brief
 */

#include "tiling_base/tiling_templates_registry.h"
#include "adaptive_avg_pool3d_grad_simd_big_kernel_tiling.h"
#include "error_util.h"

namespace optiling
{
using Ops::NN::Optiling::TilingRegistry;
ge::graphStatus Tiling4AdaptiveAvgPool3dGrad(gert::TilingContext* context)
{
    return TilingRegistry::GetInstance().DoTilingImpl(context);
}

ge::graphStatus TilingPrepare4AdaptiveAvgPool3dGrad(gert::TilingParseContext* context) {
   OP_LOGD("AvgPoolGrad", "TilingPrepare4AvgPoolGrad");
   fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
   OP_TILING_CHECK(platformInfoPtr == nullptr, CUBE_INNER_ERR_REPORT(context, "platformInfoPtr info is null"),
       return ge::GRAPH_FAILED);
   auto compileInfoPtr = context->GetCompiledInfo<AdaptiveAvgPool3dGradCompileInfo>();
   OP_TILING_CHECK(compileInfoPtr == nullptr, CUBE_INNER_ERR_REPORT(context, "compileInfoPtr is null"),
       return ge::GRAPH_FAILED);
   auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
   compileInfoPtr->coreNum = ascendcPlatform.GetCoreNum();
   ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
   return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(AdaptiveAvgPool3dGrad)
    .InputsDataDependency({0})
    .Tiling(Tiling4AdaptiveAvgPool3dGrad)
    .TilingParse<AdaptiveAvgPool3dGradCompileInfo>(TilingPrepare4AdaptiveAvgPool3dGrad);
}  // namespace optiling