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
 * \file scatter_update_tiling.cpp
 * \brief
 */
#include "scatter_update_tiling_arch35.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "tiling/tiling_api.h"
#include "register/op_impl_registry.h"
#include "error_util.h"
#include "securec.h"
#include "op_common/op_host/util/op_const_def.h"
#include "index/scatter_update/op_kernel/arch310b/scatter_update_tiling_data.h"

namespace optiling {

static ge::graphStatus Tiling4ScatterUpdate310B(gert::TilingContext* context)
{
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    int64_t coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context->GetNodeName(), "Failed to get core num."), return ge::GRAPH_FAILED);

    const gert::StorageShape* varShape = context->GetInputShape(0);
    const gert::StorageShape* indicesShape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, varShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesShape);

    auto varDesc = context->GetInputDesc(0);
    auto indicesDesc = context->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, varDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesDesc);

    ScatterUpdateTilingData310B tilingData;
    tilingData.dataPreDim = 1;
    tilingData.dataAxisDim = static_cast<uint64_t>(varShape->GetStorageShape().GetDim(0));
    tilingData.dataPostDim = 1;
    for (uint32_t i = 1; i < varShape->GetStorageShape().GetDimNum(); i++) {
        tilingData.dataPostDim *= static_cast<uint64_t>(varShape->GetStorageShape().GetDim(i));
    }
    tilingData.idxLen = static_cast<uint64_t>(indicesShape->GetStorageShape().GetShapeSize());

    // Ascend310B / DAV_3002 integrates a single AI Core (one AIV).
    // The 310B kernel is launched with one block, so CopyAll() and
    // Scatter() are ordered on that core. Do not scale by coreNum:
    // a >1 block count would reintroduce the write-after-write race
    // between the var copy and the scattered updates.
    int64_t usedCores = 1;
    if (usedCores > static_cast<int64_t>(tilingData.dataAxisDim)) {
        usedCores = static_cast<int64_t>(tilingData.dataAxisDim);
    }
    if (usedCores <= 0) {
        usedCores = 1;
    }
    tilingData.usedCores = static_cast<uint64_t>(usedCores);
    tilingData.tileSize = (tilingData.dataAxisDim + tilingData.usedCores - 1) / tilingData.usedCores;
    if (tilingData.tileSize == 0) {
        tilingData.tileSize = 1;
    }

    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    constexpr uint64_t UB_RESERVED = 256;
    auto varDtype = varDesc->GetDataType();
    uint64_t varTypeSize = sizeof(float);
    if (varDtype == ge::DT_FLOAT16) {
        varTypeSize = ge::GetSizeByDataType(ge::DT_FLOAT16);
    } else if (varDtype == ge::DT_INT32) {
        varTypeSize = sizeof(int32_t);
    }
    uint64_t maxColInUb = (ubSize > UB_RESERVED) ? (ubSize - UB_RESERVED) / varTypeSize : 1;
    tilingData.colUbFactor = std::min(tilingData.dataPostDim, maxColInUb);
    if (tilingData.colUbFactor == 0) {
        tilingData.colUbFactor = 1;
    }
    tilingData.colLoop = (tilingData.dataPostDim + tilingData.colUbFactor - 1) / tilingData.colUbFactor;
    tilingData.colTail = tilingData.dataPostDim - (tilingData.colLoop - 1) * tilingData.colUbFactor;
    auto indicesDtype = indicesDesc->GetDataType();
    uint32_t varDtypeCode = 0;
    if (varDtype == ge::DT_FLOAT) {
        varDtypeCode = 1;
    } else if (varDtype == ge::DT_INT32) {
        varDtypeCode = 2;
    }
    uint32_t indicesDtypeCode = 0;
    if (indicesDtype == ge::DT_INT64) {
        indicesDtypeCode = 1;
    }
    uint32_t tilingKey = varDtypeCode * 2 + indicesDtypeCode;

    auto* rawTilingData = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, rawTilingData);
    OP_CHECK_IF(sizeof(tilingData) > rawTilingData->GetCapacity(),
                OP_LOGE(context->GetNodeName(), "raw tiling buffer is too small"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        memcpy_s(rawTilingData->GetData(), rawTilingData->GetCapacity(), &tilingData, sizeof(tilingData)) != EOK,
        OP_LOGE(context->GetNodeName(), "failed to serialize tiling data"), return ge::GRAPH_FAILED);
    rawTilingData->SetDataSize(sizeof(tilingData));

    context->SetTilingKey(tilingKey);
    context->SetBlockDim(static_cast<uint32_t>(usedCores));

    size_t* workspaceSizes = context->GetWorkspaceSizes(1U);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaceSizes);
    workspaceSizes[0] = ascendcPlatform.GetLibApiWorkSpaceSize();

    OP_LOGD(context->GetNodeName(),
            "ScatterUpdate 310B tiling: dataAxisDim=%lu dataPostDim=%lu idxLen=%lu "
            "tileSize=%lu usedCores=%lu colUbFactor=%lu colLoop=%lu colTail=%lu tilingKey=%u",
            tilingData.dataAxisDim, tilingData.dataPostDim, tilingData.idxLen, tilingData.tileSize,
            tilingData.usedCores, tilingData.colUbFactor, tilingData.colLoop, tilingData.colTail, tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus Tiling4ScatterUpdate(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "ScatterUpdateTiling running begin");
    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo != nullptr) {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
        auto curArch = ascendcPlatform.GetCurNpuArch();
        OP_LOGD(context->GetNodeName(), "ScatterUpdate current NpuArch=%u", static_cast<uint32_t>(curArch));
        if (curArch == Ops::Base::DAV_3002) {
            return Tiling4ScatterUpdate310B(context);
        }
    }
    ScatterUpdateTiling tiling(context);
    return tiling.DoTiling();
}

ge::graphStatus TilingPrepareScatterUpdateForAscendC(gert::TilingParseContext* context)
{
    OP_LOGD(context->GetNodeName(), "Start init ScatterUpdate Tiling.");
    auto compile_info = context->GetCompiledInfo<ScatterUpdateCompileInfo>();
    if (compile_info == nullptr) {
        return ReportTilingExecutionFailure(context->GetNodeName(), "compile info storage is null in TilingParse");
    }
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_EXEC_FAILURE(context, platformInfo, "platform info is null in TilingParse");
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compile_info->core_num = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF((compile_info->core_num <= 0),
                ReportTilingExecutionFailure(context->GetNodeName(), "failed to get core num in TilingParse"),
                return ge::GRAPH_FAILED);
    uint64_t ubSize;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    compile_info->ub_size = static_cast<int64_t>(ubSize);
    OP_CHECK_IF((compile_info->ub_size <= 0),
                ReportTilingExecutionFailure(context->GetNodeName(), "failed to get ub size in TilingParse"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepare4ScatterUpdate(gert::TilingParseContext* context)
{
    if (TilingPrepareScatterUpdateForAscendC(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context->GetNodeName(), "AscendC TilingPrepare4ScatterUpdate success.");
    return ge::GRAPH_SUCCESS;
}

// register tiling interface of the ScatterUpdate op.
IMPL_OP_OPTILING(ScatterUpdate)
    .Tiling(Tiling4ScatterUpdate)
    .TilingParse<ScatterUpdateCompileInfo>(TilingPrepare4ScatterUpdate);
} // namespace optiling
