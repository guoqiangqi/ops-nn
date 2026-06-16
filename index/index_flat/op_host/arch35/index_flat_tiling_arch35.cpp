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
* \file index_flat_tiling_arch35.cpp
* \brief IndexFlat tiling file
*/

#include "util/platform_util.h"
#include "op_host/tiling_util.h"
#include "index_flat_tiling_arch35.h"
#include "index/index_flat/op_kernel/arch35/index_flat_struct.h"

namespace optiling
{
using namespace Ops::NN::OpTiling;

constexpr int64_t OUTPUT_INDEX_IDX = 0;
constexpr int64_t ATTR_DIM_IDX = 0;
constexpr int64_t VAR_IDX = 0;
constexpr int64_t INDICES_IDX = 1;
constexpr int16_t FIRST_AXIS_IDX = 0;
constexpr int16_t DIM_AXIS_IDX = 1;
constexpr int16_t LAST_AXIS_IDX = 2;
constexpr uint32_t WS_SYS_SIZE = 16U * 1024U * 1024U;
constexpr int64_t MIN_UB_SIZE = 128;
constexpr int64_t DOUBLE_BUFFER = 2;

bool IndexFlatTiling::IsCapable()
{
    return true;
}

ge::graphStatus IndexFlatTiling::GetPlatformInfo()
{
    auto compileInfo = reinterpret_cast<const IndexFlatCompileInfoArch35*>(context_->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context_, compileInfo);
    totalCoreNum_ = compileInfo->totalCoreNum;
    ubSize_ = compileInfo->ubSizePlatForm;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IndexFlatTiling::GetShapeAttrsInfo()
{
    auto varShapePtr = context_->GetInputShape(VAR_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, varShapePtr);
    auto varShape = varShapePtr->GetStorageShape();
    rank_ = static_cast<int16_t>(varShape.GetDimNum());

    auto indicesShapePtr = context_->GetInputShape(INDICES_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, indicesShapePtr);
    auto indicesShape = indicesShapePtr->GetStorageShape();
    auto indicesDimNum = static_cast<int16_t>(indicesShape.GetDimNum());
    indicesSize_ = indicesShape.GetShapeSize();

    OP_CHECK_IF(
        (indicesDimNum != rank_),
        OP_LOGE(context_->GetNodeName(), "indices must have the same number of dimensions as var, please check."), return ge::GRAPH_FAILED);
    
    auto const attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    auto axis = attrs->GetAttrPointer<int64_t>(ATTR_DIM_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, axis);
    int64_t dim = static_cast<int64_t>(*axis);

    int16_t dimMax = std::max(-1 * rank_, rank_ - 1);
    int16_t dimMin = std::min(-1 * rank_, rank_ - 1);
    OP_CHECK_IF((dim > dimMax || dim < dimMin),
        OP_LOGE(context_->GetNodeName(), "attr dim must be in range of [%d, %d], but got [%ld].", dimMin, dimMax, dim), return ge::GRAPH_FAILED);

    dim_ = dim < 0 ? static_cast<int16_t>(dim) + rank_ : static_cast<int16_t>(dim);

    OP_CHECK_IF(CheckInputDtype() != ge::GRAPH_SUCCESS,
        OP_LOGE(context_->GetNodeName(), "input dtype check failed."), return ge::GRAPH_FAILED);
    
    CombineShape(varShape, indicesShape);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IndexFlatTiling::CheckInputDtype()
{
    auto indicesPtr = context_->GetInputDesc(INDICES_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, indicesPtr);
    indicesDtype_ = indicesPtr->GetDataType();
    bool dtypeInValid = indicesDtype_ != ge::DT_INT32 && indicesDtype_ != ge::DT_INT64;
    OP_CHECK_IF(dtypeInValid,
        OP_LOGE(context_->GetNodeName(), "indices dtype only support int32 and int64 currently, please check."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

void IndexFlatTiling::CombineShape(const gert::Shape& dataShape, const gert::Shape& indicesShape)
{
    int16_t inputShapeSize = static_cast<int16_t>(dataShape.GetDimNum());
    int16_t j = inputShapeSize - 1;
    int64_t varLastAxis = 1;
    int64_t indicesLastAxis = 1;
    for (; j > dim_; j--) {
        varLastAxis *= static_cast<int64_t>(dataShape.GetDim(j));
        indicesLastAxis *= static_cast<int64_t>(indicesShape.GetDim(j));
    }

    varCombineShape_[LAST_AXIS_IDX] = varLastAxis;
    indicesCombineShape_[LAST_AXIS_IDX] = indicesLastAxis;

    varCombineShape_[DIM_AXIS_IDX] = static_cast<int64_t>(dataShape.GetDim(dim_));
    indicesCombineShape_[DIM_AXIS_IDX] = static_cast<int64_t>(indicesShape.GetDim(dim_));
    
    int64_t varFirstAxis = 1;
    int64_t indicesFirstAxis = 1;
    for (int16_t i = 0; i < dim_; ++i) {
        varFirstAxis *= static_cast<int64_t>(dataShape.GetDim(i));
        indicesFirstAxis *= static_cast<int64_t>(indicesShape.GetDim(i));
    }
    varCombineShape_[FIRST_AXIS_IDX] = varFirstAxis;
    indicesCombineShape_[FIRST_AXIS_IDX] = indicesFirstAxis;
}

void IndexFlatTiling::DoIndexFlatTiling()
{
    perCoreHandleNums_ = Ops::Base::CeilDiv(indicesSize_, totalCoreNum_);
    perCoreHandleNums_ = std::max(perCoreHandleNums_, MIN_UB_SIZE);
    if (indicesSize_ < MIN_UB_SIZE) {
        perCoreHandleNums_ = indicesSize_;
    }
    usedCoreNums_ = Ops::Base::CeilDiv(indicesSize_, perCoreHandleNums_);
    tailCoreHandleNums_ = indicesSize_ - (usedCoreNums_ - 1) * perCoreHandleNums_;
    int64_t oneBlockNum = Ops::Base::GetUbBlockSize(context_) / ge::GetSizeByDataType(indicesDtype_);
    int64_t halfUbSize = static_cast<int64_t>(ubSize) / DOUBLE_BUFFER;
    int64_t ubFactor = halfUbSize / indicesDtype_;
    indicesUbFactor_ = Ops::Base::FloorAlign(ubFactor, oneBlockNum);
    indicesUbLoop_ = Ops::Base::CeilDiv(perCoreHandleNums_, indicesUbFactor_);
    indicesTailUbFactor_ = perCoreHandleNums_ - (indicesUbLoop_ - 1) * indicesUbFactor_;
    indicesTailCoreLoop_ = Ops::Base::CeilDiv(tailCoreHandleNums_, indicesUbFactor_);
    indicesTailCoreTailLoopSize_ = tailCoreHandleNums_ - (indicesTailCoreLoop_ - 1) * indicesUbFactor_;
}

ge::graphStatus IndexFlatTiling::DoOpTiling()
{
    DoIndexFlatTiling();
    SetTilingData();
    return ge::GRAPH_SUCCESS;
}

uint64_t IndexFlatTiling::GetTilingKey() const
{
    return GET_TPL_TILING_KEY(0);
}

ge::graphStatus IndexFlatTiling::PostTiling()
{
    context_->SetBlockDim(usedCoreNums_);
    auto res = context_->SetLocalMemorySize(ubSize_);
    OP_CHECK_IF((res != ge::GRAPH_SUCCESS),
        OP_LOGE(context_->GetNodeName(), "SetLocalMemorySize ubSize = %lu failed.", ubSize_), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IndexFlatTiling::GetWorkspaceSize()
{
    uint32_t sysWorkspace = WS_SYS_SIZE;
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    currentWorkspace[0] = sysWorkspace;
    return ge::GRAPH_SUCCESS;
}

void IndexFlatTiling::SetTilingData()
{
    IndexFlatTilingData* tilingData = context_->GetTilingData<IndexFlatTilingData>();
    tilingData->perCoreHandleNums = perCoreHandleNums_;
    tilingData->usedCoreNums = usedCoreNums_;
    tilingData->indicesUbFactor = indicesUbFactor_;
    tilingData->indicesUbLoop = indicesUbLoop_;
    tilingData->indicesTailUbFactor = indicesTailUbFactor_;
    tilingData->indicesTailCoreLoop = indicesTailCoreLoop_;
    tilingData->indicesTailCoreTailLoopSize = indicesTailCoreTailLoopSize_;
    for (int16_t i = 0; i < COMBINE_AXIS; ++i) {
        tilingData->varCombineShape[i] = varCombineShape_[i];
        tilingData->indicesCombineShape[i] = indicesCombineShape_[i];
    }
}

REGISTER_OPS_TILING_TEMPLATE(IndexFlat, IndexFlatTiling, 0);

}  // namespace optiling