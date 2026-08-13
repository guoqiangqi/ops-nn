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
 * \file max_pool_v3_tiling.cpp
 * \brief MaxPoolExt2 tiling registration (reuses MaxPoolV3 tiling infrastructure)
 */

#include "op_host/tiling_templates_registry.h"
#include "max_pool_v3_tiling.h"

namespace optiling {

ge::graphStatus Tiling4MaxPoolExt2(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "Tiling for max_pool_ext2 is running.");
    return Ops::NN::Optiling::TilingRegistry::GetInstance().DoTilingImpl(context);
}

ge::graphStatus TilingPrepare4MaxPoolExt2(gert::TilingParseContext* context)
{
    auto compileInfoPtr = context->GetCompiledInfo<MaxPoolV3CompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);

    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->coreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    return ge::GRAPH_SUCCESS;
}

// MaxPoolExt2 注册：无 TilingInputsDataDependency（ksize/strides 是 ATTR，非 INPUT）
IMPL_OP_OPTILING(MaxPoolExt2)
    .Tiling(Tiling4MaxPoolExt2)
    .TilingParse<MaxPoolV3CompileInfo>(TilingPrepare4MaxPoolExt2);

} // namespace optiling
