/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file get_padding_offset_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "util/math_util.h"

#include "get_padding_offset_tiling.h"

namespace optiling {
void PrintTilingDate(gert::TilingContext* context, GetPaddingOffsetTilingData* tilingDataPtr)
{
    OP_LOGD(context, "Start GetPaddingOffsetTilingData priting");
    OP_LOGD(context, "------------------------------------------");
    OP_LOGD(context, "------------------------------------------");
    OP_LOGD(context, "padLength is %u", tilingDataPtr->get_padLength());
    OP_LOGD(context, "batch is %u", tilingDataPtr->get_batch());
    OP_LOGD(context, "------------------------------------------");
    OP_LOGD(context, "------------------------------------------");
    OP_LOGD(context, "End GetPaddingOffsetTilingData priting");
}

ge::graphStatus FillTiling(const gert::TilingContext* context, GetPaddingOffsetTilingData* tilingDataPtr)
{
    tilingDataPtr->set_padLength(context->GetInputShape(0)->GetStorageShape().GetDim(1));
    tilingDataPtr->set_batch(context->GetInputShape(0)->GetStorageShape().GetDim(0));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tiling4GetPaddingOffset(gert::TilingContext* context)
{
    GetPaddingOffsetTilingData tilingData;
    FillTiling(context, &tilingData);
    context->SetBlockDim(1);
    auto platformInfo = context->GetPlatformInfo();
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    auto sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    uint64_t sysWorkspaceSize_ = 16;
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = sysWorkspaceSize_ + sysWorkspaceSize;
    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
    PrintTilingDate(context, &tilingData);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepare4GetPaddingOffset(gert::TilingParseContext* context)
{
    OP_LOGD(context, "TilingPrepare4GetPaddingOffset enter.");
    auto compileInfo = context->GetCompiledInfo<Tiling4GetPaddingOffsetCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(
        (compileInfo->coreNum <= 0),
        OP_LOGE(context, "Get core num failed, core num: %u", static_cast<uint32_t>(compileInfo->coreNum)),
        return ge::GRAPH_FAILED);

    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->ubSize);
    OP_CHECK_IF(
        (compileInfo->ubSize <= 0),
        OP_LOGE(context, "Get ub size failed, ub size: %u", static_cast<uint32_t>(compileInfo->ubSize)),
        return ge::GRAPH_FAILED);

    compileInfo->sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    OP_LOGD(context, "TilingPrepare4GetPaddingOffset exit.");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(GetPaddingOffset)
    .Tiling(Tiling4GetPaddingOffset)
    .TilingParse<Tiling4GetPaddingOffsetCompileInfo>(TilingPrepare4GetPaddingOffset);
} // namespace optiling
