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
 * \file rms_norm_s_dynamic_mx_quant_base_tiling.cpp
 * \brief Base tiling: TilingPrepare + IMPL_OP_OPTILING registration
 */

#include "rms_norm_s_dynamic_mx_quant_tiling_arch35.h"
#include "log/log.h"
#include "tiling/tiling_api.h"

using namespace ge;

namespace optiling {

static ge::graphStatus TilingForRmsNormSDynamicMxQuant(gert::TilingContext* context)
{
    RmsNormSDmqFullLoadTiling fullLoadTiling(context);
    return fullLoadTiling.DoTiling();
}

static ge::graphStatus TilingPrepareForRmsNormSDynamicMxQuant(gert::TilingParseContext* context)
{
    auto compileInfo = context->GetCompiledInfo<RmsNormSDynamicMxQuantCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);

    auto* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);

    compileInfo->coreNum = platform.GetCoreNumAiv();
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->ubSize);

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(RmsNormSDynamicMxQuant)
    .Tiling(TilingForRmsNormSDynamicMxQuant)
    .TilingParse<RmsNormSDynamicMxQuantCompileInfo>(TilingPrepareForRmsNormSDynamicMxQuant);

}  // namespace optiling
