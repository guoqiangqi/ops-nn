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
 * \file scatter_update_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../op_kernel/scatter_update_tiling_data.h"
#include "../op_kernel/scatter_update_tiling_key.h"

namespace optiling {
constexpr uint32_t WS_SYS_SIZE = 0;
struct ScatterUpdateCompileInfo {};

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    size_t usrSize = 0;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = usrSize + sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ScatterUpdateTilingFunc(gert::TilingContext* context)
{
    ScatterUpdateTilingData* tiling = context->GetTilingData<ScatterUpdateTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(ScatterUpdateTilingData), 0, sizeof(ScatterUpdateTilingData)) != EOK,
                OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    // ---------- 1. 平台信息 ----------
    uint64_t ubSize;
    uint32_t coreNum;
    auto plat = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    plat.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    coreNum = plat.GetCoreNum();

    // ---------- 2. 输入 shape ----------
    auto dataShape = context->GetInputShape(0)->GetStorageShape();
    auto idxShape = context->GetInputShape(1)->GetStorageShape();
    auto updShape = context->GetInputShape(2)->GetStorageShape();

    // ---------- 3. 获取 axis（支持负数轴，如官方 ST 用例的 axis=-2）----------
    int64_t axisAttr = 0;
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    axisAttr = *(attrs->GetAttrPointer<int64_t>(0));
    if (axisAttr < 0) {
        axisAttr += static_cast<int64_t>(dataShape.GetDimNum());
    }
    OP_CHECK_IF(axisAttr < 0 || axisAttr >= dataShape.GetDimNum(), OP_LOGE(context, "axis out of range"),
                return ge::GRAPH_FAILED);
    uint64_t axis = static_cast<uint64_t>(axisAttr);

    // ---------- 4. 获取 dtype 长度并计算对齐 ----------
    uint32_t typeLength = 0;
    auto dt = context->GetInputDesc(0)->GetDataType();
    ge::TypeUtils::GetDataTypeLength(dt, typeLength);

    uint32_t alignX = 32 / typeLength;
    constexpr uint32_t alignIdx = 8;
    uint32_t alignNum = (alignX > alignIdx) ? alignX : alignIdx;
    if (alignNum == 0)
        alignNum = 1;

    // ---------- 5. 维度 flatten（scatter 语义：pre / axis / post）----------
    uint32_t dataPre = 1, dataAxis = dataShape.GetDim(axis), dataPost = 1;
    uint32_t updPre = 1, updAxis = 1, updPost = 1;

    for (uint32_t i = 0; i < axis; ++i) {
        dataPre *= dataShape.GetDim(i);
        updPre *= updShape.GetDim(i);
    }
    for (uint32_t i = axis + 1; i < dataShape.GetDimNum(); ++i) {
        dataPost *= dataShape.GetDim(i);
        updPost *= updShape.GetDim(i);
    }
    // indices 一维，长度即 axis 维上被更新的行数；updates 的 axis 维长度须与之一致
    uint32_t idxLen = idxShape.GetDim(idxShape.GetDimNum() - 1);
    updAxis = updShape.GetDim(axis);

    OP_CHECK_IF(idxLen == 0 || dataAxis == 0 || dataPost == 0, OP_LOGE(context, "empty dim"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(updPre != dataPre || updAxis != idxLen || updPost != dataPost,
                OP_LOGE(context, "updates shape mismatch with data/indices"), return ge::GRAPH_FAILED);

    // ---------- 6. usedCores ----------
    uint64_t totalRows = (uint64_t)dataPre * (uint64_t)idxLen;
    uint32_t usedCore = (uint32_t)coreNum;
    if (totalRows < (uint64_t)coreNum && totalRows > 0) {
        usedCore = (uint32_t)totalRows;
    }
    if (usedCore == 0) {
        OP_LOGE(context, "coreNum is 0");
        return ge::GRAPH_FAILED;
    }

    // ---------- 7. tileSize ----------
    constexpr uint64_t RESERVED_UB = 1024;
    uint64_t availUbPerBuffer = (ubSize > RESERVED_UB ? ubSize - RESERVED_UB : ubSize / 2) / 2;

    uint32_t bytesPerElement = sizeof(int32_t) + typeLength;
    uint64_t maxTileElements = (bytesPerElement == 0) ? 0 : (availUbPerBuffer / bytesPerElement);

    if (alignNum > 1) {
        maxTileElements &= ~(uint64_t)(alignNum - 1);
    }
    if (maxTileElements == 0)
        maxTileElements = alignNum;

    uint32_t tileSize = (uint32_t)maxTileElements;
    if (tileSize > dataPost)
        tileSize = dataPost;

    // ---------- 8. 写入 tiling ----------
    tiling->dataPreDim = dataPre;
    tiling->dataAxisDim = dataAxis;
    tiling->dataPostDim = dataPost;
    tiling->idxLen = idxLen;
    tiling->tileSize = tileSize;
    tiling->usedCores = usedCore;
    // 双模式：post 行较大时用模式 1（先 scatter 后整表拷贝），否则模式 0
    tiling->schMode = (dataPost >= tileSize) ? 1 : 0;

    // ---------- 9. workspace / blockDim ----------
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetWorkspaceSize error"),
                return ge::GRAPH_FAILED);
    context->SetBlockDim(tiling->usedCores);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForScatterUpdate([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ScatterUpdate)
    .Tiling(ScatterUpdateTilingFunc)
    .TilingParse<ScatterUpdateCompileInfo>(TilingParseForScatterUpdate);
} // namespace optiling
