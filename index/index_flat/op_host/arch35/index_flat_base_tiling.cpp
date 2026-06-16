/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file index_flat_base_tiling.cpp
 * \brief
 */

#include "register/op_impl_registry.h"
#include "op_host/util/math_util.h"
#include "log/log.h"
#include "op_common/log/log.h"
#include "platform/platform_info.h"
#include "platform/platform_infos_def.h"
#include "tiling/platform/platform_ascendc.h"
#include "index_flat_base_tiling.h"
#include "index_flat_tiling_arch35.h"

namespace optiling {
static ge::graphStatus IndexFlatTilingForArch35(gert::TilingContext* context)
{
  OP_LOGD(context->GetNodeName(), "Tiling for IndexFlat start.");
  return Ops::NN::Optiling::TilingRegistry::GetInstance().DoTilingImpl(context);
}

ge::graphStatus TilingArch35PrepareForIndexFlat(gert::TilingParseContext* context)
{
    OP_LOGD(context->GetNodeName(), "Tiling Prepare For IndexFlat start.");
    auto compileInfo = context->GetCompiledInfo<IndexFlatCompileInfoArch35>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    uint64_t ubSizePlatForm;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    compileInfo->ubSizePlatForm = static_cast<uint64_t>(ubSizePlatForm);
    OP_CHECK_IF((compileInfo->ubSizePlatForm <= 0),
                    OP_LOGE(context->GetNodeName(), "Failed to get ub size."),
                    return ge::GRAPH_FAILED);
    OP_LOGD(context->GetNodeName(), "ub_size_platform is %lu.", compileInfo->ubSizePlatForm);

    uint32_t workspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    OP_LOGD(context->GetNodeName(), "workspaceSize is %lu.", compileInfo->workspaceSize);

    OP_LOGD(context->GetNodeName(), "Tiling Prepare For IndexFlat end.");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(IndexFlat)
    .Tiling(IndexFlatTilingForArch35)
    .TilingParse<IndexFlatCompileInfoArch35>(TilingArch35PrepareForIndexFlat);
}
