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
 * \file glu_tiling.cpp
 * \brief GLU算子Tiling实现（arch35）
 */
#include "glu_tiling.h"
#include "register/tilingdata_base.h"
#include "register/op_impl_registry.h"
#include "log/log.h"

namespace optiling {

static const uint32_t INPUT_IDX = 0;
static const uint32_t ATTR_DIM_INDEX = 0;
static const uint32_t SPLIT_FACTOR = 2;
static const uint32_t SPLIT_ERROR_STATUS = 10000;

// 设置TilingData到context
inline static ge::graphStatus SetTilingDataForGlu(gert::TilingContext* context, GluTilingData& tilingData)
{
    auto rawTilingData = context->GetRawTilingData();
    auto capacity = rawTilingData->GetCapacity();
    auto dataSize = sizeof(GluTilingData);

    OP_CHECK_IF(
        (dataSize > capacity),
        OP_LOGE(context, "TilingData size %zu exceeds capacity %zu", dataSize, capacity),
        return ge::GRAPH_FAILED);

    memcpy(rawTilingData->GetData(), &tilingData, dataSize);
    rawTilingData->SetDataSize(dataSize);
    return ge::GRAPH_SUCCESS;
}

// 获取拆分维度（处理负数dim）
static size_t GetAttrSplitDim(const gert::TilingContext* context)
{
    auto input = context->GetInputTensor(INPUT_IDX);
    auto inputShape = input->GetStorageShape();
    size_t inputShapeSize = static_cast<int64_t>(inputShape.GetDimNum());

    auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    auto* attrDim = attrs->GetAttrPointer<int64_t>(ATTR_DIM_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrDim);
    auto splitDim = static_cast<int64_t>(*attrDim);
    OP_LOGD(context, "splitDim is %ld, inputShapeSize is %zu", splitDim, inputShapeSize);

    size_t splitDimU = splitDim < 0 ? splitDim + inputShapeSize : splitDim;

    OP_CHECK_IF(
        (splitDimU >= inputShapeSize),
        OP_LOGE(
            context, "The value of attr [dim] must be in the range [-%zu, %zu], but got [%zu].", inputShapeSize,
            inputShapeSize, splitDimU),
        return SPLIT_ERROR_STATUS);

    OP_CHECK_IF(
        (inputShape.GetDim(splitDimU) % SPLIT_FACTOR != 0),
        OP_LOGE(
            context, "The dim of: %zu can not be split with factor: %u on value %ld.", splitDimU, SPLIT_FACTOR,
            inputShape.GetDim(splitDimU)),
        return SPLIT_ERROR_STATUS);

    return splitDimU;
}

// TilingPrepare：获取平台信息
static ge::graphStatus TilingPrepare4Glu(gert::TilingParseContext* context)
{
    OP_LOGD(context, "TilingPrepare4Glu enter.");

    auto compileInfo = context->GetCompiledInfo<GluCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    OP_LOGD(context, "Tiling totalCoreNum: %d", compileInfo->totalCoreNum);
    OP_CHECK_IF(
        (compileInfo->totalCoreNum <= 0), OP_LOGE(context, "TilingPrepare4Glu fail to get core num."),
        return ge::GRAPH_FAILED);

    uint64_t ubSizePlatForm;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    compileInfo->ubSizePlatForm = static_cast<int64_t>(ubSizePlatForm);
    OP_CHECK_IF(
        (compileInfo->ubSizePlatForm <= 0), OP_LOGE(context, "TilingPrepare4Glu fail to get ub size."),
        return ge::GRAPH_FAILED);

    OP_LOGD(
        context, "TilingPrepare4Glu exit. coreNum: %d ubSize: %lu", compileInfo->totalCoreNum,
        compileInfo->ubSizePlatForm);
    return ge::GRAPH_SUCCESS;
}

// Tiling函数
static ge::graphStatus Tiling4Glu(gert::TilingContext* context)
{
    OP_LOGD(context, "Tiling4Glu enter.");

    // 获取输入信息
    auto inputDesc = context->GetInputDesc(INPUT_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dtype = inputDesc->GetDataType();

    // 获取拆分维度
    size_t splitDim = GetAttrSplitDim(context);
    OP_CHECK_IF((splitDim == SPLIT_ERROR_STATUS), OP_LOGE(context, "Get Split Dim Failed."), return ge::GRAPH_FAILED);

    // 计算输入和输出的shape
    auto inputShape = context->GetInputShape(INPUT_IDX)->GetStorageShape();
    auto outputShape = context->GetOutputShape(0)->GetStorageShape();

    uint64_t totalLength = outputShape.GetShapeSize();  // 输出元素个数

    // 迭代二：空tensor检查
    OP_CHECK_IF(
        (totalLength == 0),
        OP_LOGE(context, "Input tensor is empty, totalLength is 0."),
        return ge::GRAPH_FAILED);

    uint32_t splitDimSize = inputShape.GetDim(splitDim);      // dim 维度大小
    uint32_t splitOffset = splitDimSize / 2;             // a 和 b 部分的偏移量

    // 计算步长
    uint32_t outerStride = 1;
    for (int32_t i = splitDim + 1; i < inputShape.GetDimNum(); ++i) {
        outerStride *= inputShape.GetDim(i);
    }
    uint32_t innerStride = 1;

    // 计算数据类型大小
    uint32_t typeSize = (dtype == ge::DT_FLOAT16) ? 2 :
                        (dtype == ge::DT_FLOAT) ? 4 : 2;

    // 计算 a 和 b 部分的 GM 偏移
    uint32_t aOffset = 0;
    uint32_t bOffset = splitOffset * innerStride * typeSize;

    // 多核切分
    auto compileInfo = context->GetCompileInfo<GluCompileInfo>();
    uint32_t blockDim = compileInfo->totalCoreNum;
    uint32_t tileLength = (totalLength + blockDim - 1) / blockDim;

    // 设置模板参数（迭代二：支持FP16 + FP32 + BF16）
    int64_t tilingKey = 0;
    uint32_t D_T = 0;

    if (dtype == ge::DT_FLOAT16) {
        tilingKey = static_cast<int64_t>(GluTilingKey::TILINGKEY_FP16);
        D_T = static_cast<uint32_t>(dtype);
    } else if (dtype == ge::DT_FLOAT) {
        tilingKey = static_cast<int64_t>(GluTilingKey::TILINGKEY_FP32);
        D_T = static_cast<uint32_t>(dtype);
    } else if (dtype == ge::DT_BF16) {
        tilingKey = static_cast<int64_t>(GluTilingKey::TILINGKEY_BF16);
        D_T = static_cast<uint32_t>(dtype);
    } else {
        OP_LOGE(context, "Unsupported dtype: %d, only support FP16/FP32/BF16", dtype);
        return ge::GRAPH_FAILED;
    }

    ASCENDC_TPL_SEL_PARAM(context, D_T);

    // 设置 TilingData
    GluTilingData tilingData;
    tilingData.totalLength = totalLength;
    tilingData.tileLength = tileLength;
    tilingData.dim = splitDim;
    tilingData.splitOffset = splitOffset;
    tilingData.aOffset = aOffset;
    tilingData.bOffset = bOffset;
    tilingData.outerStride = outerStride;
    tilingData.innerStride = innerStride;
    tilingData.dataTypeSize = typeSize;

    // 保存TilingData
    OP_CHECK_IF(
        SetTilingDataForGlu(context, tilingData) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GluSetTilingData set tiling data fail."), return ge::GRAPH_FAILED);

    // 设置BlockDim和TilingKey
    context->SetBlockDim(blockDim);
    context->SetTilingKey(tilingKey);

    // 设置workspace大小（迭代一：不需要额外workspace）
    size_t* workspaces = context->GetWorkspaceSizes(1);
    workspaces[0] = 0;

    OP_LOGD(
        context,
        "tilingData is totalLength:%lu, tileLength:%u, dim:%d, splitOffset:%u, aOffset:%u, bOffset:%u, outerStride:%u, innerStride:%u",
        tilingData.totalLength, tilingData.tileLength, tilingData.dim, tilingData.splitOffset,
        tilingData.aOffset, tilingData.bOffset, tilingData.outerStride, tilingData.innerStride);

    OP_LOGD(context, "Tiling4Glu exit.");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Glu).Tiling(Tiling4Glu).TilingParse<GluCompileInfo>(TilingPrepare4Glu);
} // namespace optiling
