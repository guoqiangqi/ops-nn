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
 * \file masked_scatter_v2_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "tiling_base/tiling_util.h"
#include "tiling_base/tiling_templates_registry.h"
#include "masked_scatter_v2_tiling.h"

namespace optiling {
constexpr uint64_t X_INDEX = 0;
constexpr uint64_t MASK_INDEX = 1;
constexpr uint64_t UPDATES_INDEX = 2;
constexpr uint64_t BYTES_MAX_UPDATE = 1024;
constexpr uint64_t MASK_DIV = 8;
constexpr uint64_t MASK_TILE_NUM = 64;

static std::map<ge::DataType, uint64_t> SUPPORT_DTYPE = {
    {ge::DataType::DT_FLOAT, 4}, {ge::DataType::DT_FLOAT16, 2},
    {ge::DataType::DT_UINT8, 1}, {ge::DataType::DT_INT8, 4},
    {ge::DataType::DT_INT16, 2}, {ge::DataType::DT_INT32, 4},
    {ge::DataType::DT_INT64, 8}, {ge::DataType::DT_BF16, 2}
};

inline static bool IsSupportDtype(const std::set<ge::DataType> &supportDtype, const ge::DataType dtype)
{
    return (supportDtype.count(dtype) != 0);
}

class MaskedScatterV2Tiling {
public:
    MaskedScatterV2Tiling() = default;
    ~MaskedScatterV2Tiling() = default;

    MaskedScatterV2TilingData tilingData;
    ge::graphStatus RunKernelTiling(gert::TilingContext* context);

private:
    ge::graphStatus GetCompileInfo(const gert::TilingContext* context);
    ge::graphStatus CheckOpInputDtype(const gert::TilingContext* context);
    ge::graphStatus CheckOpInputShape(const gert::TilingContext* context);
    void SetOpTilingData(gert::TilingContext* context);
    uint64_t ComputeupdateLineLength(gert::TilingContext* context);
    void TilingDataPrint(gert::TilingContext* context);
    MaskedScatterV2CompileInfo compileInfo;
    void SetTilingKeyMode(gert::TilingContext* context);

private:
    uint64_t totalCoreNum_ = 0;
    uint64_t xEleNums_ = 0;
    uint64_t preMaskTileLength = 0;
    uint64_t maskTileLength = 0;
    uint64_t tailCoreData_ = 0;
    uint64_t usedCoreNum_ = 0; // 使用核数
    uint64_t loopNum_ = 0; // 每个核上基础循坏数量
    uint64_t remainNum_ = 0; // 剩余未分配任务数量分摊到前面的核
    uint64_t updatesLineNum = 0;
    uint64_t updateTileLength = 0;
    uint64_t updateTileLoopNum = 0;
    uint64_t tailUpdateTileLength = 0;
    bool isUpdateLengthExceed = false;
    
    // ----------------------
    uint64_t ubSize = 0;
    uint64_t usedCoreNum = 0; // 使用核数
    uint64_t totalCoreNum = 0;
    uint64_t totalMaskLength = 0;
    uint64_t loopNum = 0;
    uint64_t remainNum = 0;
    uint64_t updateLineLength = 0;
};

void MaskedScatterV2Tiling::SetTilingKeyMode(gert::TilingContext* context)
{
    if (!isUpdateLengthExceed) {
        context->SetTilingKey(0);
    } else {
        context->SetTilingKey(1);
    }
}

ge::graphStatus MaskedScatterV2Tiling::GetCompileInfo(const gert::TilingContext* context)
{
    OP_LOGD(context, "GetCompileInfo start.");
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);

    uint64_t ubSizePlatform = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatform);
    ubSize = ubSizePlatform;
    totalCoreNum = ascendcPlatform.GetCoreNumAiv();

    if (ubSize <= 0 || totalCoreNum <= 0) {
        OP_LOGE(context->GetNodeName(), "GetCompileInfo failed!");
        return ge::GRAPH_FAILED;
    }
    compileInfo.sysWorkspace = ascendcPlatform.GetLibApiWorkSpaceSize();
    OP_LOGD(context, "GetCompileInfo end.");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaskedScatterV2Tiling::CheckOpInputShape(const gert::TilingContext* context)
{
    auto xShape = context->GetInputShape(X_INDEX)->GetStorageShape();
    size_t xDimNum = xShape.GetDimNum();
    auto maskShape = context->GetInputShape(MASK_INDEX)->GetStorageShape();
    size_t maskDimNum = maskShape.GetDimNum();
    auto updatesShape = context->GetInputShape(UPDATES_INDEX)->GetStorageShape();
    size_t updatesDimNum = updatesShape.GetDimNum();
    if (xDimNum != static_cast<size_t>(2) || maskDimNum != static_cast<size_t>(2) ||
        updatesDimNum != static_cast<size_t>(2)) {
        OP_LOGE(context->GetNodeName(), "Invalid shape!");
        return ge::GRAPH_FAILED;
    }

    if (xShape.GetDim(1) != updatesShape.GetDim(1) || maskShape.GetDim(1) != 1) {
        OP_LOGE(context->GetNodeName(), "Invalid shape!");
        return ge::GRAPH_FAILED;
    }
    totalMaskLength = maskShape.GetDim(0);
    updatesLineNum = updatesShape.GetDim(1);
    OP_LOGD(context, "CheckOpInputShape end.");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaskedScatterV2Tiling::CheckOpInputDtype(const gert::TilingContext* context)
{
    auto xInputDesc = context->GetInputDesc(X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xInputDesc);
    auto xDtype = xInputDesc->GetDataType();
    if (SUPPORT_DTYPE.find(xDtype) == SUPPORT_DTYPE.end()) {
        OP_LOGE(context->GetNodeName(), "Invalid xDtype!");
        return ge::GRAPH_FAILED;
    }

    auto maskInputDesc = context->GetInputDesc(MASK_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, maskInputDesc);
    auto maskDtype = maskInputDesc->GetDataType();
    if (maskDtype != ge::DataType::DT_BOOL) {
        OP_LOGE(context->GetNodeName(), "Invalid maskDtype!");
        return ge::GRAPH_FAILED;
    }

    auto updatesInputDesc = context->GetInputDesc(UPDATES_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, updatesInputDesc);
    auto updatesDtype = updatesInputDesc->GetDataType();
    if (updatesDtype != xDtype) {
        OP_LOGE(context->GetNodeName(), "Invalid updatesDtype!");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

uint64_t MaskedScatterV2Tiling::ComputeupdateLineLength(gert::TilingContext* context)
{
    auto updatesInputDesc = context->GetInputDesc(UPDATES_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, updatesInputDesc);
    auto updatesDtype = updatesInputDesc->GetDataType();
    return updatesLineNum * SUPPORT_DTYPE[updatesDtype];
}

void MaskedScatterV2Tiling::TilingDataPrint(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "loopNum: %llu.", loopNum);
    OP_LOGD(context->GetNodeName(), "remainNum: %llu.", remainNum);
    OP_LOGD(context->GetNodeName(), "isUpdateLengthExceed: %d.", isUpdateLengthExceed);
    OP_LOGD(context->GetNodeName(), "updatesLineNum: %llu.", updatesLineNum);
    OP_LOGD(context->GetNodeName(), "totalMaskLength: %llu.", totalMaskLength);
    OP_LOGD(context->GetNodeName(), "maskTileLength: %llu.", maskTileLength);
    OP_LOGD(context->GetNodeName(), "ubSize: %llu.", ubSize);
}

void MaskedScatterV2Tiling::SetOpTilingData(gert::TilingContext* context)
{
    usedCoreNum = totalMaskLength < totalCoreNum ? totalMaskLength : totalCoreNum;
    loopNum = totalMaskLength / usedCoreNum;
    remainNum = totalMaskLength % usedCoreNum;
    updateLineLength = ComputeupdateLineLength(context);
    // @todo: 字节对齐？
    if (updateLineLength < BYTES_MAX_UPDATE) {
        isUpdateLengthExceed = false;
        maskTileLength = MASK_TILE_NUM;
        updateTileLength = updatesLineNum;
    } else {
        isUpdateLengthExceed = true;
        maskTileLength = ubSize / MASK_DIV / sizeof(bool);
        if (updateLineLength < ubSize) {
            updateTileLength = updatesLineNum;
        } else {
            updateTileLoopNum = ubSize / updateTileLength;
            updateTileLength = ubSize / updateLineLength;
            tailUpdateTileLength = ubSize % updateLineLength;
        }
    }
    TilingDataPrint(context);
    SetTilingKeyMode(context);
    context->SetBlockDim(usedCoreNum);
    tilingData.set_loopNum(loopNum);
    tilingData.set_remainNum(remainNum);
    tilingData.set_updatesLineNum(updatesLineNum);
    tilingData.set_totalMaskLength(totalMaskLength);
    tilingData.set_maskTileLength(maskTileLength);
    tilingData.set_ubSize(ubSize);
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = compileInfo.sysWorkspace;
    tilingData.SaveToBuffer(
        context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
}

ge::graphStatus MaskedScatterV2Tiling::RunKernelTiling(gert::TilingContext* context)
{
    if (GetCompileInfo(context) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "RunKernelTiling GetCompileInfo failed.");
        return ge::GRAPH_FAILED;
    }

    OP_CHECK_IF(
        (CheckOpInputShape(context) != ge::GRAPH_SUCCESS), OP_LOGE(context->GetNodeName(), "input shape check failed!"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        (CheckOpInputDtype(context) != ge::GRAPH_SUCCESS),
        OP_LOGE(context->GetNodeName(), "dtype is invalid"), return ge::GRAPH_FAILED);
    SetOpTilingData(context);
    return ge::GRAPH_SUCCESS;
}

// tiling 分发入口
static ge::graphStatus MaskedScatterV2TilingFunc(gert::TilingContext* context)
{
    MaskedScatterV2Tiling tiling;
    return tiling.RunKernelTiling(context);
}

static ge::graphStatus TilingParseForMaskedScatterV2(gert::TilingParseContext* context)
{
    OP_LOGD(context, "Enter TilingParseForMaskedScatterV2.");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MaskedScatterV2)
.Tiling(MaskedScatterV2TilingFunc)
.TilingParse<MaskedScatterV2CompileInfo>(TilingParseForMaskedScatterV2);
} // namespace optiling
