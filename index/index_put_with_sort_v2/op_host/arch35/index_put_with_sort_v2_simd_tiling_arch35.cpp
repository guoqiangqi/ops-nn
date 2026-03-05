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
 * \file index_put_with_sort_v2_tiling_arch35.cpp
 * \brief IndexPutWithSortV2 regbase tiling file
 */

#include "util/platform_util.h"
#include "op_host/tiling_util.h"
#include "index_put_with_sort_v2_simd_tiling_arch35.h"
#include "index/index_put_with_sort_v2/op_kernel/arch35/index_put_with_sort_v2_struct.h"

namespace optiling
{
using namespace Ops::NN::OpTiling;

static constexpr int64_t B8_SIZE = 8;
static constexpr int64_t B4_SIZE = 4;
static constexpr int64_t B2_SIZE = 2;
static constexpr int64_t B1_SIZE = 1;

constexpr int64_t INPUT_NUM = 4;
constexpr int64_t OUTPUT_NUM = 1;
constexpr int64_t ATTR_INDEX_0 = 0;
constexpr int64_t ATTR_INDEX_1 = 1;
constexpr int64_t INPUT_INDEX_0 = 0;
constexpr int64_t INPUT_INDEX_1 = 1;
constexpr int64_t INPUT_INDEX_2 = 2;
constexpr int64_t INPUT_INDEX_3 = 3;
constexpr int64_t INPUT_INDEX_4 = 4;
constexpr uint32_t DCACHE_SIZE = 32768;
constexpr uint32_t ASCENDC_TOOLS_WORKSPACE = 16777216;
constexpr int64_t UB_BLOCK = 512;
constexpr int64_t MIN_UB_FOR_INDICES = 8*1024; // 8K;

const std::string OP_NAME = "IndexPutWithSortV2";

ge::graphStatus IndexPutWithSortV2SIMDTiling::GetPlatformInfo()
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
    aivCoreNum_ = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, maxUbSize_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IndexPutWithSortV2SIMDTiling::CheckShapeAllPositive(gert::Shape& shape)
{
    for (size_t i = 0; i < shape.GetDimNum(); i++) {
        OP_CHECK_IF(
            shape.GetDim(i) <= 0,
            OP_LOGE(context_->GetNodeName(),
                                            "Dim %lu of input should be positive, but actual %ld.", i, shape.GetDim(i)),
            return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IndexPutWithSortV2SIMDTiling::CheckShapesEqual(gert::Shape& shape0, gert::Shape& shape1)
{
    OP_CHECK_IF(
        shape0.GetDimNum() != shape1.GetDimNum(),
        OP_LOGE(context_->GetNodeName(), "DimNum of shapes are not equal: %ld vs %ld",
                                        shape0.GetDimNum(), shape1.GetDimNum()),
        return ge::GRAPH_FAILED);

    for (size_t i = 0; i < shape0.GetDimNum(); i++) {
        OP_CHECK_IF(
            shape0.GetDim(i) != shape1.GetDim(i),
            OP_LOGE(context_->GetNodeName(), "Dim %lu of shapes are not equal: %ld vs %ld", i,
                                            shape0.GetDim(i), shape1.GetDim(i)),
            return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IndexPutWithSortV2SIMDTiling::CheckInputsShape()
{
    // check self
    auto inputShape = context_->GetInputShape(INPUT_INDEX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputShape);
    auto storageShape0 = inputShape->GetStorageShape();
    if (CheckShapeAllPositive(storageShape0) != ge::GRAPH_SUCCESS) {
       OP_LOGE(context_->GetNodeName(), "self shape contains zero.");
        return ge::GRAPH_FAILED;
    }

    auto inputXDesc = context_->GetInputDesc(INPUT_INDEX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputXDesc);
    auto inputXDtype = inputXDesc->GetDataType();
    xDataType_ = inputXDtype;

    // check linear_index
    inputShape = context_->GetInputShape(INPUT_INDEX_1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputShape);
    auto storageShape1 = inputShape->GetStorageShape();
    if (CheckShapeAllPositive(storageShape1) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context_->GetNodeName(), "linear_index shape contains zero.");
        return ge::GRAPH_FAILED;
    }
    indexedDimSize_ = storageShape1.GetShapeSize();
    auto indexed = context_->GetInputDesc(INPUT_INDEX_1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, indexed);
    auto indexedDtype = indexed->GetDataType();
    indicesTypeSize_ = (indexedDtype == ge::DT_INT64) ? B8_SIZE : B4_SIZE;

    // check pos_idx
    inputShape = context_->GetInputShape(INPUT_INDEX_2);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputShape);
    auto storageShape2 = inputShape->GetStorageShape();
    if (CheckShapeAllPositive(storageShape1) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context_->GetNodeName(), "pos_idx shape contains zero.");
        return ge::GRAPH_FAILED;
    }

    // check shapes of input1 and input2 are equal
    if (CheckShapesEqual(storageShape1, storageShape2) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context_->GetNodeName(), "Shapes of linear_index and pos_idx are not equal.");
        return ge::GRAPH_FAILED;
    }

    // check values
    inputShape = context_->GetInputShape(INPUT_INDEX_3);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputShape);
    auto storageShape3 = inputShape->GetStorageShape();
    if (CheckShapeAllPositive(storageShape3) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context_->GetNodeName(), "values shape contains zero.");
        return ge::GRAPH_FAILED;
    }

    selfDimNum_ = storageShape0.GetDimNum();
    for (uint32_t i = 0; i < selfDimNum_; i++) {
        selfDims_[i] = storageShape0.GetDim(i);
    }
    return ge::GRAPH_SUCCESS;
}


bool IndexPutWithSortV2SIMDTiling::IsIndexedContinous(const int64_t* arr, int64_t size)
{
    int64_t prevIndex = static_cast<int64_t>(-1);
    for (int64_t i = 0; i < size; i++) {
        if (arr[i] == 1) {
            if (prevIndex != static_cast<int64_t>(-1)) {
                // 检查当前1和前一个1是否有gap
                if (i - prevIndex > 1) {
                    return false;
                }
            }
        }
        prevIndex = i;  // 更新前一个1的位置
    }
    return true;
}

ge::graphStatus IndexPutWithSortV2SIMDTiling::GetShapeAttrsInfo()
{
    if (context_ == nullptr) {
        OP_LOGE(OP_NAME, "Tiling context is null");
        return ge::GRAPH_FAILED;
    }

    // check inputs shape
    if (CheckInputsShape() != ge::GRAPH_SUCCESS) {
        OP_LOGE(context_->GetNodeName(), "Inputs shape invalid.");
        return ge::GRAPH_FAILED;
    }
    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    auto indexedSizesPtr = attrs->GetListInt(0);  // CheckNull
    int64_t indexedSizesDimNum = indexedSizesPtr->GetSize();  // check和selfDimNum_是否一致
    for (int64_t i = 0; i < indexedSizesDimNum; i++) {
        indexedSizes_[i] = indexedSizesPtr->GetData()[i];
    }
    isContinous_ = IsIndexedContinous(indexedSizes_, indexedSizesDimNum);
    accumulate_ = *attrs->GetBool(1);
    return ge::GRAPH_SUCCESS;
}

bool IndexPutWithSortV2SIMDTiling::IsCapable()
{
    return true;
}

uint64_t IndexPutWithSortV2SIMDTiling::GetTilingKey() const
{
    return GET_TPL_TILING_KEY(accumulate_, nonIndexedDimSize_, indexedBlockMode_ , 0);
}

ge::graphStatus IndexPutWithSortV2SIMDTiling::PostTiling()
{
    context_->SetBlockDim(aivCoreNum_);
    context_->SetLocalMemorySize(maxUbSize_ - DCACHE_SIZE);
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
    currentWorkspace[0] = workspaceSize_ + ascendcPlatform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IndexPutWithSortV2SIMDTiling::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IndexPutWithSortV2SIMDTiling::GetWorkspaceSize()
{
    workspaceSize_ = Ops::Base::CeilAlign(nonIndexedDimSize_ * xCastDtypeSize_, UB_BLOCK) * aivCoreNum_ + aivCoreNum_ *128;
    return ge::GRAPH_SUCCESS;
}


void IndexPutWithSortV2SIMDTiling::LogTilingResult()
{
    OP_LOGI(OP_NAME, "indexedDimSize_: %ld, nonIndexedDimSize_: %ld", indexedDimSize_, nonIndexedDimSize_);
}

void IndexPutWithSortV2SIMDTiling::SetTilingData()
{
    IndexPutWithSortV2SimdTilingData* tilingData =
        context_->GetTilingData<IndexPutWithSortV2SimdTilingData>();
    tilingData->nonIndexedDimNum = static_cast<int64_t>(nonIndexedDimNum_);
    tilingData->indexedDimSize = indexedDimSize_;
    tilingData->nonIndexedDimSize = nonIndexedDimSize_;

    tilingData->indicesFactor = indicesFactor_;
    tilingData->ubFactor = ubFactor_;
    tilingData->colLoop = colLoop_;
    tilingData->rowBlockFactor = rowBlockFactor_;
    tilingData->rowUseCoreNum = rowUseCoreNum_;
    tilingData->rowTailBlockFactor = rowTailBlockFactor_;
    tilingData->colBlockFactor = colBlockFactor_;
    tilingData->colUseCoreNum = colUseCoreNum_;
    tilingData->colTailBlockFactor = colTailBlockFactor_;
}

int64_t IndexPutWithSortV2SIMDTiling::GetInputDtypeSize(ge::DataType dtype){
    switch (dtype) {
        case ge::DT_INT64:
            return B8_SIZE;
            break;

        case ge::DT_INT32:
        case ge::DT_FLOAT:
            return B4_SIZE;
            break;
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
            return B2_SIZE;
            break;
        case ge::DT_INT8:
        case ge::DT_UINT8:
        case ge::DT_BOOL:
            return B1_SIZE;
            break;
        default:
            return B1_SIZE;
            break;
    }
}

ge::graphStatus IndexPutWithSortV2SIMDTiling::DoOpTiling()
{
    for (size_t i = 0; i < selfDimNum_; i++) { // 注意之前要校验selfDimNum_和 indexedSizesDimNum一致
        if (indexedSizes_[i] == 0) {
            nonIdxedDims_[nonIndexedDimNum_] = selfDims_[i];
            nonIndexedDimNum_++;
            nonIndexedDimSize_ *= selfDims_[i]; // 非索引轴 合轴
        } else {
            indexedDimNum_++;                   // 索引轴 数
        }
    }

    rowBlockFactor_ = Ops::Base::CeilDiv(indexedDimSize_, aivCoreNum_);
    rowUseCoreNum_ = Ops::Base::CeilDiv(indexedDimSize_, rowBlockFactor_);
    rowTailBlockFactor_ = indexedDimSize_ - (rowUseCoreNum_ - 1) * rowBlockFactor_;
    colBlockFactor_ = nonIndexedDimSize_;
    colUseCoreNum_ = 1;
    colTailBlockFactor_ = nonIndexedDimSize_ - (colUseCoreNum_ - 1) * colBlockFactor_;
    if (rowUseCoreNum_ < aivCoreNum_ / B2_SIZE) {
        int64_t tmpColBlockNum = aivCoreNum_ / rowUseCoreNum_;
        colBlockFactor_ = Ops::Base::CeilDiv(nonIndexedDimSize_, tmpColBlockNum);
        colBlockFactor_ = Ops::Base::CeilAlign(colBlockFactor_, UB_BLOCK);
        colUseCoreNum_ = Ops::Base::CeilDiv(nonIndexedDimSize_, colBlockFactor_);
        colTailBlockFactor_ = nonIndexedDimSize_ - (colUseCoreNum_ - 1) * colBlockFactor_;
    }

    int64_t availableUb = Ops::Base::FloorAlign(maxUbSize_ / B2_SIZE, static_cast<uint64_t>(Ops::Base::GetUbBlockSize(context_)));  // double buff
    auto xTypeSize = GetInputDtypeSize(xDataType_);
    inOutUb_ = Ops::Base::CeilAlign(nonIndexedDimSize_ * xTypeSize, UB_BLOCK);   // 一行输入/输出
    castUb_ = 0;
    xCastDtypeSize_ = xTypeSize;
    if (xTypeSize == B2_SIZE || xDataType_ == ge::DT_INT8 || xDataType_ == ge::DT_UINT8) { /// bool 不懂，  uin8 ,int8 cast to int32
        xCastDtypeSize_ = B4_SIZE;
        castUb_ = inOutUb_ * (B4_SIZE / xTypeSize);
    }
    int64_t resUb = availableUb - (inOutUb_ * B2_SIZE + castUb_); // input + output + cast
    if (resUb >= MIN_UB_FOR_INDICES) {
        indicesFactor_ =  Ops::Base::FloorAlign(resUb / B2_SIZE, UB_BLOCK) / indicesTypeSize_;     // indices + pos    100   98
        ubFactor_ = Ops::Base::CeilAlign(nonIndexedDimSize_ * xCastDtypeSize_, UB_BLOCK) / xCastDtypeSize_; 
        colLoop_ = 1;
    } else {
        indicesFactor_ =  MIN_UB_FOR_INDICES / B2_SIZE / xCastDtypeSize_;
        ubFactor_ = Ops::Base::FloorAlign((availableUb - MIN_UB_FOR_INDICES), UB_BLOCK) / xCastDtypeSize_; 
        colLoop_ = (nonIndexedDimSize_ + ubFactor_ - 1 ) / ubFactor_;
    }

    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(IndexPutWithSortV2, IndexPutWithSortV2SIMDTiling, 0);

}  // namespace optiling
