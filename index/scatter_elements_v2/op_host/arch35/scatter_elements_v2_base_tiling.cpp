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
 * \file scatter_elements_v2_base_tiling.cpp
 * \brief
 */

#include <cstring>
#include <limits>
#include "register/op_impl_registry.h"
#include "op_host/util/math_util.h"
#include "log/log.h"
#include "op_common/log/log.h"
#include "platform/platform_info.h"
#include "platform/platform_infos_def.h"
#include "tiling/platform/platform_ascendc.h"
#include "scatter_elements_v2_base_tiling.h"
#include "scatter_elements_v2_asc_tiling.h"

namespace optiling {
static ge::graphStatus TileFirstAxisMax(gert::TilingContext* context)
{
    const auto data = context->GetInputShape(0);
    const auto indices = context->GetInputShape(1);
    const auto updates = context->GetInputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, data);
    OP_CHECK_NULL_WITH_CONTEXT(context, indices);
    OP_CHECK_NULL_WITH_CONTEXT(context, updates);
    const auto& dst = data->GetStorageShape();
    const auto& idx = indices->GetStorageShape();
    const auto& src = updates->GetStorageShape();
    auto axis = context->GetAttrs()->GetAttrPointer<int64_t>(0);
    const auto dtype = context->GetInputDesc(0)->GetDataType();
    if (axis == nullptr || *axis != 0 || dst.GetDimNum() != 2 || src.GetDimNum() != 2 ||
        (idx.GetDimNum() != 1 && idx.GetDimNum() != 2) || idx[0] != src[0] || src[1] != dst[1] ||
        (idx.GetDimNum() == 2 && idx[1] != src[1]) || src[1] <= 0 || src[0] <= 0 || dst[0] <= 0 ||
        src.GetShapeSize() > std::numeric_limits<uint32_t>::max() ||
        dst.GetShapeSize() > std::numeric_limits<uint32_t>::max() ||
        (dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16 && dtype != ge::DT_BF16) ||
        context->GetInputDesc(1)->GetDataType() != ge::DT_INT64 || context->GetInputDesc(2)->GetDataType() != dtype) {
        return ge::GRAPH_FAILED;
    }
    const auto compileInfo = static_cast<const ScatterElementsV2CompileInfoArch35*>(context->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto includeSelf = context->GetAttrs()->GetAttrPointer<bool>(2);
    ScatterElementsV2MaxTilingData tile;
    tile.set_rows(dst[0]);
    tile.set_edges(src[0]);
    tile.set_columns(src[1]);
    tile.set_indexColumns(idx.GetDimNum() == 1 ? 1 : src[1]);
    tile.set_includeSelf(includeSelf == nullptr || *includeSelf);
    auto raw = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, raw);
    if (compileInfo->totalCoreNum <= 0 || raw->GetCapacity() < tile.GetDataSize()) {
        return ge::GRAPH_FAILED;
    }
    tile.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(tile.GetDataSize());
    context->SetTilingKey(4000000);
    context->SetBlockDim(std::min<int64_t>(compileInfo->totalCoreNum, (src[1] + 255) / 256));
    auto ws = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, ws);
    ws[0] = 0;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ScatterElementsV2TilingForArch35(gert::TilingContext* context)
{
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const char* reduction = attrs->GetAttrPointer<char>(1);
    if (reduction != nullptr && std::strcmp(reduction, "max") == 0 &&
        platform_ascendc::PlatformAscendC(context->GetPlatformInfo()).GetSocVersion() ==
            platform_ascendc::SocVersion::ASCEND950) {
        return TileFirstAxisMax(context);
    }
    return Ops::NN::Optiling::TilingRegistry::GetInstance().DoTilingImpl(context);
}

ge::graphStatus TilingArch35PrepareForScatterElementsV2(gert::TilingParseContext* context)
{
    auto compileInfo = context->GetCompiledInfo<ScatterElementsV2CompileInfoArch35>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    uint64_t ubSizePlatForm;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    compileInfo->ubSizePlatForm = static_cast<uint64_t>(ubSizePlatForm);
    if (compileInfo->ubSizePlatForm <= 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "compileInfo->ubSizePlatForm",
                                              std::to_string(compileInfo->ubSizePlatForm).c_str(),
                                              "ubSize must be greater than 0");
    }

    uint32_t workspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ScatterElementsV2)
    .Tiling(ScatterElementsV2TilingForArch35)
    .TilingParse<ScatterElementsV2CompileInfoArch35>(TilingArch35PrepareForScatterElementsV2);
} // namespace optiling
