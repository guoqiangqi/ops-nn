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
 * \file glu_tiling_arch35.cpp
 * \brief Tiling implementation for Ascend950 (arch35)
 */
#include "glu_tiling_arch35.h"
#include "register/op_impl_registry.h"

namespace optiling {

static ge::graphStatus TilingPrepare4GluArch35(gert::TilingParseContext* context)
{
    OP_LOGD(context, "TilingPrepare4GluArch35 enter.");

    auto compileInfo = context->GetCompiledInfo<GluCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    OP_LOGD(context, "Tiling totalCoreNum: %d", compileInfo->totalCoreNum);
    OP_CHECK_IF(
        (compileInfo->totalCoreNum <= 0), OP_LOGE(context, "TilingPrepare4GluArch35 fail to get core num."),
        return ge::GRAPH_FAILED);

    uint64_t ubSizePlatForm;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    compileInfo->ubSizePlatForm = static_cast<int64_t>(ubSizePlatForm);
    OP_CHECK_IF(
        (compileInfo->ubSizePlatForm <= 0), OP_LOGE(context, "TilingPrepare4GluArch35 fail to get ub size."),
        return ge::GRAPH_FAILED);

    compileInfo->socVersion = ascendcPlatform.GetSocVersion();
    OP_LOGD(context, "Tiling socVersion: %d", compileInfo->socVersion);

    OP_LOGD(
        context, "TilingPrepare4GluArch35 exit. coreNum: %d ubSize: %lu socVersion: %d", compileInfo->totalCoreNum,
        compileInfo->ubSizePlatForm, compileInfo->socVersion);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Glu).Tiling(Tiling4GluArch35).TilingParse<GluCompileInfo>(TilingPrepare4GluArch35);
} // namespace optiling
