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
 * \file gather_elements_tiling.cpp
 * \brief
 */
#include "gather_elements_tiling.h"
#include "error_util.h"
#include "log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "op_host/tiling_util.h"
#include "graph/utils/type_utils.h"
#include "op_api/runtime2_util.h"
#include "register/op_impl_registry.h"
#include <algorithm>
#include <set>
#include <vector>

namespace {
const int32_t BLOCK_SIZE = 32;
const int32_t PARAMS_CUT_INTO_SLICE_UB = 149984;
const int32_t PARAMS_CARRY_BLOCK_UB = 730 * 1024;
const int32_t CONVERT_TO_AICPU_UB = 3000 * 1024;
const int32_t INDICES_NUM_THRESHOULD = 2048;
const int32_t RESERVED_UB_SIZE = 2 * 1024;
const int32_t DIVISION_BY_ZERO_LOG = -100000;
const int32_t INT_MAX_NUM = 2147483647;
const int32_t HALF = 2;

// A: params larger than cache_ub
// B: indices larger than the number contained in one block for each core
// C: remaining indices larger than one block

const int64_t TILING_MODE_X_LARGE_INDICES_LARGE = 1;
const int64_t TILING_MODE_X_SMALL_INDICES_LARGE = 2;
const int64_t TILING_MODE_X_SLICE_INDICES_LARGE = 3;
const int64_t TILING_MODE_DIF = 3;
// tiling mode when params and indices are so large that both are cut into slices
const int64_t TILING_MODE_FOR_LAST_AXIS = 7;
const int64_t TILING_MODE_FOR_LAST_AXIS_GATHER = 8;
const int64_t TILING_MODE_FOR_LAST_AXIS_DIFF_SHAPE = 9;
const int64_t TILING_MODE_FOR_LAST_AXIS_CUT_GATHER = 10;

const size_t DIM_0 = 0;
const size_t DIM_1 = 1;
const size_t DIM_2 = 2;
const size_t DIM_3 = 3;
const size_t DIM_4 = 4;
const size_t DIM_5 = 5;
const size_t DIM_6 = 6;
const size_t DIM_7 = 7;

const size_t MAX_DIMS = 8;
const int64_t PARAMS_AXIS_PRE_NONE = 1;
const int64_t LEAST_REPEAT_TIME = 1;

const size_t INDEX_ATTR_AXIS = 0;
const size_t SIZE_INT32 = 4;
const size_t EXTRA_THREE_UB = 3;
const std::string OP_NAME = "GatherElements";

const std::set<ge::DataType> GATHER_DTYPES = {ge::DT_INT16,  ge::DT_UINT16, ge::DT_FLOAT16,
                                              ge::DT_BF16,   ge::DT_INT32,  ge::DT_UINT32,
                                              ge::DT_FLOAT};
} // namespace

namespace optiling {

class GatherElementsTiling {
public:
    explicit GatherElementsTiling(gert::TilingContext* context) : tilingContext_(context) {}
    ge::graphStatus Init();
    ge::graphStatus SetKernelTiling();
    void TilingDataPrint();

private:
    int64_t CeilValue(int64_t value, int64_t factor) const;
    bool CheckTensorShape() const;
    bool IfParamsIndicesSameShapeExceptAxis() const;
    void FalseAxis(int32_t axis, int32_t paramsDims);
    void RecordTilingCommonInformation(int32_t axis, int32_t paramsDims);
    void RecordShapeInformation();
    void ConfirmCutIntoSliceInformation();
    void ConfirmIndicesLoopInformation(int64_t availableUbSize);
    void ChooseTilingModeSameShapeExceptAxis();
    bool LastAxisCutIntoSlices(bool sameShapeExceptAxisFlag, int64_t lastDimSize, int64_t availableUbSize);
    int64_t CalcuRepeatUnaligned(int32_t indicesAxis, int32_t largeNumPerBlock) const;
    bool ChooseTilingModeForLastAxis(bool ifSameDimValueExceptAxis);
    bool ChooseTilingMode(bool ifSameDimValueExceptAxis);

    gert::TilingContext* tilingContext_ = nullptr;
    const GatherElementsCompileInfo* compileInfo_ = nullptr;
    GatherElementsTilingData tilingData_;
    CommonInformation commonInformation_;
    gert::Shape paramsShape_;
    gert::Shape indicesShape_;
    gert::Shape yShape_;
    int32_t axis_ = 0;
    int32_t dims_ = 0;
    int32_t paramsDsize_ = 0;
    int32_t indicesDsize_ = 0;
    int32_t supportGather_ = 0;
};

int64_t GatherElementsTiling::CeilValue(int64_t value, int64_t factor) const
{
    OP_TILING_CHECK(factor == static_cast<int64_t>(0),
                    VECTOR_INNER_ERR_REPORT_TILIING("GatherElements", "In the CeilValue function, the divisor is 0."),
                    return DIVISION_BY_ZERO_LOG);
    return (value + factor - 1) / factor;
}

bool GatherElementsTiling::CheckTensorShape() const
{
    int32_t paramsDims = paramsShape_.GetDimNum();
    int32_t indicesDims = indicesShape_.GetDimNum();
    int32_t yDims = yShape_.GetDimNum();
    if (paramsDims != yDims) {
        OP_LOGE(tilingContext_->GetNodeName(),
                "op [GatherElementsTiling] : CheckTensorShape, x shape range and index shape range is not the same.");
        return false;
    }
    if (yDims != indicesDims) {
        OP_LOGE(tilingContext_->GetNodeName(), "op [GatherElementsTiling] : CheckTensorShape, y Shape is invalid.");
        return false;
    }
    for (int32_t i = 0; i < yDims; i++) {
        if (yShape_.GetDim(i) != indicesShape_.GetDim(i)) {
            OP_LOGE(tilingContext_->GetNodeName(),
                    "op [GatherElementsTiling] : CheckTensorShape, y Shape dim is invalid.");
            return false;
        }
    }
    return true;
}

// confirm information of param_slice.
void GatherElementsTiling::ConfirmCutIntoSliceInformation()
{
    tilingData_.set_slice_num(CeilValue(tilingData_.get_params_total() * commonInformation_.params_dsize,
                                        PARAMS_CUT_INTO_SLICE_UB));
    tilingData_.set_slice_thickness_once(CeilValue(tilingData_.get_params_total(), tilingData_.get_slice_num()));
    tilingData_.set_slice_thickness_once(CeilValue(tilingData_.get_slice_thickness_once(),
                                                   commonInformation_.params_block_num) *
                                         commonInformation_.params_block_num);
    tilingData_.set_slice_thickness_last(tilingData_.get_params_total() -
                                         tilingData_.get_slice_thickness_once() * (tilingData_.get_slice_num() - 1));
}

void GatherElementsTiling::ConfirmIndicesLoopInformation(int64_t availableUbSize)
{
    OP_TILING_CHECK(commonInformation_.indices_block_num == 0 || commonInformation_.params_block_num == 0 ||
                        commonInformation_.indices_block_num_large == 0,
                    VECTOR_INNER_ERR_REPORT_TILIING("GatherElements",
                                                    "In the ConfirmIndicesLoopInformation function, the divisor is 0."),
                    return);
    int64_t indicesNumEachLoop = availableUbSize / (static_cast<int64_t>(commonInformation_.indices_dsize) +
                                                    static_cast<int64_t>(commonInformation_.params_dsize));
    indicesNumEachLoop = std::min(indicesNumEachLoop / commonInformation_.indices_block_num *
                                      commonInformation_.indices_block_num,
                                  indicesNumEachLoop / commonInformation_.params_block_num *
                                      commonInformation_.params_block_num);

    tilingData_.set_indices_num_each_core(tilingData_.get_indices_num() / tilingData_.get_need_core_num() /
                                          commonInformation_.indices_block_num_large *
                                          commonInformation_.indices_block_num_large);
    tilingData_.set_indices_num_remaining(tilingData_.get_indices_num() - tilingData_.get_need_core_num() *
                                          tilingData_.get_indices_num_each_core());
    OP_TILING_CHECK(indicesNumEachLoop == static_cast<int64_t>(0),
                    VECTOR_INNER_ERR_REPORT_TILIING("GatherElements",
                                                    "In the ConfirmIndicesLoopInformation function, the divisor is 0."),
                    return);
    tilingData_.set_indices_loop_num(tilingData_.get_indices_num_each_core() / indicesNumEachLoop);
    tilingData_.set_indices_row_num_once(indicesNumEachLoop);
    tilingData_.set_indices_row_num_last(tilingData_.get_indices_num_each_core() % tilingData_.get_indices_row_num_once());
    tilingData_.set_remaining_block_remain(tilingData_.get_indices_num_remaining() %
                                           commonInformation_.indices_block_num_large);
    tilingData_.set_remaining_block_num(tilingData_.get_indices_num_remaining() /
                                        commonInformation_.indices_block_num_large);
}

bool GatherElementsTiling::IfParamsIndicesSameShapeExceptAxis() const
{
    for (int32_t i = 0; i < dims_; i++) {
        if ((i != axis_) && (paramsShape_.GetDim(i) != indicesShape_.GetDim(i))) {
            return false;
        }
    }
    return true;
}

// record shape information
void GatherElementsTiling::RecordShapeInformation()
{
    std::vector<int64_t> paramsShapePerDim(MAX_DIMS, 0);
    std::vector<int64_t> indicesShapePerDim(MAX_DIMS, 0);
    for (int32_t i = 0; i < dims_; i++) {
        paramsShapePerDim[i] = paramsShape_.GetDim(i);
        indicesShapePerDim[i] = indicesShape_.GetDim(i);
    }
    tilingData_.set_indices_shape_0(indicesShapePerDim[DIM_0]);
    tilingData_.set_indices_shape_1(indicesShapePerDim[DIM_1]);
    tilingData_.set_indices_shape_2(indicesShapePerDim[DIM_2]);
    tilingData_.set_indices_shape_3(indicesShapePerDim[DIM_3]);
    tilingData_.set_indices_shape_4(indicesShapePerDim[DIM_4]);
    tilingData_.set_indices_shape_5(indicesShapePerDim[DIM_5]);
    tilingData_.set_indices_shape_6(indicesShapePerDim[DIM_6]);
    tilingData_.set_indices_shape_7(indicesShapePerDim[DIM_7]);

    tilingData_.set_params_shape_0(paramsShapePerDim[DIM_0]);
    tilingData_.set_params_shape_1(paramsShapePerDim[DIM_1]);
    tilingData_.set_params_shape_2(paramsShapePerDim[DIM_2]);
    tilingData_.set_params_shape_3(paramsShapePerDim[DIM_3]);
    tilingData_.set_params_shape_4(paramsShapePerDim[DIM_4]);
    tilingData_.set_params_shape_5(paramsShapePerDim[DIM_5]);
    tilingData_.set_params_shape_6(paramsShapePerDim[DIM_6]);
    tilingData_.set_params_shape_7(paramsShapePerDim[DIM_7]);
}

// params shape convert to 3D:[params_pre, params_axis, params_row]
// indices shape convert to 1D:[indices_num]
// output tensor, y shape convert to:[params_pre, indices_num, params_row]
void GatherElementsTiling::FalseAxis(int32_t axis, int32_t paramsDims)
{
    tilingData_.set_params_pre(PARAMS_AXIS_PRE_NONE);
    tilingData_.set_params_row(PARAMS_AXIS_PRE_NONE);
    for (int32_t i = 0; i < axis; i++) {
        tilingData_.set_params_pre(tilingData_.get_params_pre() * paramsShape_.GetDim(i));
    }
    tilingData_.set_params_axis(paramsShape_.GetDim(axis));
    tilingData_.set_indices_axis(indicesShape_.GetDim(axis));
    if (axis + 1 < paramsDims) {
        for (int32_t i = axis + 1; i < paramsDims; i++) {
            tilingData_.set_params_row(tilingData_.get_params_row() * paramsShape_.GetDim(i));
        }
    }
}

void GatherElementsTiling::RecordTilingCommonInformation(int32_t axis, int32_t paramsDims)
{
    FalseAxis(axis, paramsDims);
    commonInformation_.indices_pre = PARAMS_AXIS_PRE_NONE;
    for (int32_t i = 0; i < axis; i++) {
        commonInformation_.indices_pre *= indicesShape_.GetDim(i);
    }
    int64_t paramsExceptPre = 1;
    for (int32_t i = axis; i < dims_; i++) {
        paramsExceptPre *= paramsShape_.GetDim(i);
    }
    commonInformation_.params_except_pre_size = CeilValue(paramsExceptPre * commonInformation_.params_dsize,
                                                          BLOCK_SIZE) * BLOCK_SIZE;
    commonInformation_.params_dsize = paramsDsize_;
    commonInformation_.indices_dsize = indicesDsize_;
    commonInformation_.params_block_num = BLOCK_SIZE / commonInformation_.params_dsize;
    commonInformation_.indices_block_num = BLOCK_SIZE / commonInformation_.indices_dsize;
    commonInformation_.large_num_per_block = std::max(commonInformation_.params_block_num,
                                                      commonInformation_.indices_block_num);
    int32_t paramSmallerThanIndices = std::max(commonInformation_.indices_dsize / commonInformation_.params_dsize,
                                               static_cast<int32_t>(1));
    commonInformation_.indices_block_num_large = paramSmallerThanIndices * commonInformation_.indices_block_num;
    tilingData_.set_params_total(paramsShape_.GetShapeSize());
    tilingData_.set_indices_num(indicesShape_.GetShapeSize());
    tilingData_.set_slice_num(LEAST_REPEAT_TIME);
    commonInformation_.params_total_ceil = CeilValue(tilingData_.get_params_total(), commonInformation_.params_block_num) *
                                           commonInformation_.params_block_num;
    commonInformation_.params_total_ceil_size = commonInformation_.params_total_ceil *
                                                commonInformation_.params_dsize;
}

void GatherElementsTiling::ChooseTilingModeSameShapeExceptAxis()
{
    int64_t xUbSize = 0;
    tilingData_.set_need_core_num(compileInfo_->core_num);
    if (commonInformation_.params_total_ceil_size > PARAMS_CARRY_BLOCK_UB) {
        tilingData_.set_tilingMode(TILING_MODE_X_LARGE_INDICES_LARGE);
    } else if (commonInformation_.params_total_ceil_size > PARAMS_CUT_INTO_SLICE_UB &&
               commonInformation_.params_total_ceil_size <= PARAMS_CARRY_BLOCK_UB) {
        ConfirmCutIntoSliceInformation();
        tilingData_.set_tilingMode(TILING_MODE_X_SLICE_INDICES_LARGE);
        xUbSize = tilingData_.get_slice_thickness_once() * commonInformation_.params_dsize;
    } else {
        tilingData_.set_tilingMode(TILING_MODE_X_SMALL_INDICES_LARGE);
        xUbSize = commonInformation_.params_total_ceil_size;
    }
    int64_t availableUbSize = compileInfo_->ub_size - xUbSize - RESERVED_UB_SIZE;
    ConfirmIndicesLoopInformation(availableUbSize);
}

bool GatherElementsTiling::LastAxisCutIntoSlices(bool sameShapeExceptAxisFlag, int64_t lastDimSize,
                                                 int64_t availableUbSize)
{
    // same as Python is_last_axis_support: cutting_into_slices_flag requires same_shape_except_axis
    if (sameShapeExceptAxisFlag &&
        lastDimSize >= availableUbSize &&
        tilingData_.get_params_axis() * commonInformation_.params_dsize <= availableUbSize / HALF &&
        tilingData_.get_indices_axis() % commonInformation_.large_num_per_block == 0) {
        int64_t cutSlice = (availableUbSize - tilingData_.get_params_axis() * commonInformation_.params_dsize) /
                           (commonInformation_.params_dsize + SIZE_INT32 * EXTRA_THREE_UB) /
                           commonInformation_.large_num_per_block * commonInformation_.large_num_per_block;
        int64_t sliceNum = CeilValue(tilingData_.get_indices_axis(), cutSlice);
        int64_t lastSlice = tilingData_.get_indices_axis() - (sliceNum - 1) * cutSlice;
        tilingData_.set_slice_num(sliceNum);
        tilingData_.set_slice_thickness_once(cutSlice);
        tilingData_.set_slice_thickness_last(lastSlice);
        tilingData_.set_tilingMode(TILING_MODE_FOR_LAST_AXIS_CUT_GATHER);
        return true;
    }
    return false;
}

int64_t GatherElementsTiling::CalcuRepeatUnaligned(int32_t indicesAxis, int32_t largeNumPerBlock) const
{
    int64_t repeatPerCore = LEAST_REPEAT_TIME;
    if (largeNumPerBlock == static_cast<int32_t>(0)) {
        return repeatPerCore;
    }
    while (repeatPerCore * indicesAxis % largeNumPerBlock != 0) {
        repeatPerCore++;
    }
    return repeatPerCore;
}

bool GatherElementsTiling::ChooseTilingModeForLastAxis(bool ifSameDimValueExceptAxis)
{
    int64_t repeatPerCore = LEAST_REPEAT_TIME;
    if (!ifSameDimValueExceptAxis && tilingData_.get_indices_axis() < commonInformation_.large_num_per_block) {
        return false;
    }
    // Normal branches
    tilingData_.set_tilingMode(ifSameDimValueExceptAxis ? TILING_MODE_FOR_LAST_AXIS : TILING_MODE_FOR_LAST_AXIS_DIFF_SHAPE);
    if (ifSameDimValueExceptAxis && tilingData_.get_indices_axis() % commonInformation_.large_num_per_block != 0) {
        // unaligned cases
        repeatPerCore = CalcuRepeatUnaligned(tilingData_.get_indices_axis(), commonInformation_.large_num_per_block);
    }

    OP_TILING_CHECK(repeatPerCore == 0,
                    OP_LOGW("GatherElements", "op GatherElementsTiling: while repeatPerCore is 0."),
                    return false);
    int64_t availableUbSize = static_cast<int64_t>(compileInfo_->ub_size) - static_cast<int64_t>(RESERVED_UB_SIZE);
    tilingData_.set_repeat_per_core(repeatPerCore);
    tilingData_.set_rounds(CeilValue(commonInformation_.indices_pre, repeatPerCore));
    tilingData_.set_rounds_tail(commonInformation_.indices_pre % repeatPerCore);

    int64_t allDataSize = tilingData_.get_params_axis() * commonInformation_.params_dsize +
        tilingData_.get_indices_axis() * (commonInformation_.params_dsize + commonInformation_.indices_dsize * static_cast<int64_t>(2));
    int64_t lastDimSize = repeatPerCore * tilingData_.get_params_axis() * commonInformation_.params_dsize +
        repeatPerCore * tilingData_.get_indices_axis() * (static_cast<int64_t>(commonInformation_.params_dsize) +
                                                          static_cast<int64_t>(commonInformation_.indices_dsize));
    tilingData_.set_indices_loop_num(tilingData_.get_rounds() / compileInfo_->core_num);
    tilingData_.set_need_core_num(tilingData_.get_rounds() > compileInfo_->core_num ? compileInfo_->core_num :
                                  tilingData_.get_rounds());
    tilingData_.set_indices_row_num_last(tilingData_.get_rounds() % compileInfo_->core_num);

    // Branch judgment for cutting indices into slices
    if (LastAxisCutIntoSlices(ifSameDimValueExceptAxis, lastDimSize, availableUbSize)) {
        return true;
    }

    if ((supportGather_ == 1) && (allDataSize < availableUbSize) && ifSameDimValueExceptAxis) {
        tilingData_.set_tilingMode(TILING_MODE_FOR_LAST_AXIS_GATHER);
        tilingData_.set_dbFlag(allDataSize < availableUbSize / HALF ? 1 : 0);
    } else {
        allDataSize = lastDimSize;
    }
    OP_TILING_CHECK(allDataSize >= availableUbSize,
                    OP_LOGW("GatherElements", "op GatherElementsTiling: while axis is the last dim, the shape is too large."),
                    return false);
    return true;
}

bool GatherElementsTiling::ChooseTilingMode(bool ifSameDimValueExceptAxis)
{
    // 1.tiling mode for last axis.
    // 2.tiling mode for not too large shape.
    // 3.when choose tiling failed, aicpu recommended.
    OP_TILING_CHECK(commonInformation_.params_total_ceil_size > INT_MAX_NUM,
                    OP_LOGW("GatherElements", "op GatherElementsTiling: x is too large, it's not proper to use aicore."),
                    return false);

    OP_TILING_CHECK(tilingData_.get_params_axis() > INT_MAX_NUM / HALF,
                    OP_LOGW(OP_NAME.c_str(),
                            "op [GatherElementsTiling] : shape range of x axis is larger than the threshold, it's not proper to use aicore."),
                    return false);

    bool indicesPreNotEqualOne = commonInformation_.indices_pre != 1;
    bool lastAxisFlag = axis_ == (dims_ - 1);

    if (indicesPreNotEqualOne && lastAxisFlag && ChooseTilingModeForLastAxis(ifSameDimValueExceptAxis)) {
        return true;
    }

    // determine to use aicore or aicpu gatherElements
    OP_TILING_CHECK(
        (commonInformation_.params_total_ceil_size > CONVERT_TO_AICPU_UB && tilingData_.get_indices_num() > INDICES_NUM_THRESHOULD),
        OP_LOGW("GatherElements", "op GatherElementsTiling: it's not proper to use aicore."),
        return false);

    ChooseTilingModeSameShapeExceptAxis();
    if (!ifSameDimValueExceptAxis) {
        tilingData_.set_tilingMode(tilingData_.get_tilingMode() + TILING_MODE_DIF);
    }
    return true;
}

ge::graphStatus GatherElementsTiling::Init()
{
    OP_LOGD(tilingContext_->GetNodeName(), "GatherElementsTiling initing");
    compileInfo_ = static_cast<const GatherElementsCompileInfo*>(tilingContext_->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, compileInfo_);
    auto inputDesc = tilingContext_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputDesc);
    auto indicesDesc = tilingContext_->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, indicesDesc);
    auto attrs = tilingContext_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, attrs);

    uint32_t paramsTypeLen = 0;
    uint32_t indicesTypeLen = 0;
    ge::TypeUtils::GetDataTypeLength(inputDesc->GetDataType(), paramsTypeLen);
    ge::TypeUtils::GetDataTypeLength(indicesDesc->GetDataType(), indicesTypeLen);
    paramsDsize_ = static_cast<int32_t>(paramsTypeLen);
    indicesDsize_ = static_cast<int32_t>(indicesTypeLen);
    OP_CHECK_IF((paramsDsize_ <= 0 || indicesDsize_ <= 0),
                OP_LOGE(tilingContext_->GetNodeName(), "Failed to get data type length"),
                return ge::GRAPH_FAILED);
    supportGather_ = GATHER_DTYPES.count(inputDesc->GetDataType()) > 0 ? 1 : 0;

    paramsShape_ = tilingContext_->GetInputShape(0)->GetStorageShape();
    indicesShape_ = tilingContext_->GetInputShape(1)->GetStorageShape();
    yShape_ = tilingContext_->GetOutputShape(0)->GetStorageShape();
    dims_ = static_cast<int32_t>(paramsShape_.GetDimNum());

    const int64_t* axisPtr = attrs->GetAttrPointer<int64_t>(INDEX_ATTR_AXIS);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, axisPtr);
    int32_t axis = static_cast<int32_t>(*axisPtr);

    // check inputs shape
    int32_t indicesDims = static_cast<int32_t>(indicesShape_.GetDimNum());
    OP_TILING_CHECK(dims_ <= 0 || indicesDims <= 0,
                    VECTOR_INNER_ERR_REPORT_TILIING(tilingContext_->GetNodeName(),
                                                    "GatherElementsTiling: params_dims or indices_dims is 0."),
                    return ge::GRAPH_FAILED);

    OP_TILING_CHECK(axis < -dims_ || axis >= dims_,
                    VECTOR_INNER_ERR_REPORT_TILIING(tilingContext_->GetNodeName(),
                                                    "op GatherElementsTiling: axis is invalid."),
                    return ge::GRAPH_FAILED);
    axis_ = axis < 0 ? axis + dims_ : axis;
    OP_TILING_CHECK(!CheckTensorShape(),
                    VECTOR_INNER_ERR_REPORT_TILIING(tilingContext_->GetNodeName(),
                                                    "op GatherElementsTiling: [checkTensorShape] failed."),
                    return ge::GRAPH_FAILED);

    tilingData_.set_axis(axis_);
    tilingData_.set_dims(dims_);
    RecordTilingCommonInformation(axis_, dims_);
    RecordShapeInformation();

    OP_TILING_CHECK(!ChooseTilingMode(IfParamsIndicesSameShapeExceptAxis()),
                    OP_LOGW(tilingContext_->GetNodeName(), "choose tiling mode failed, aicpu recommended."),
                    return ge::GRAPH_FAILED);
    OP_LOGD(tilingContext_->GetNodeName(), "GatherElementsTiling inited");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GatherElementsTiling::SetKernelTiling()
{
    tilingContext_->SetBlockDim(tilingData_.get_need_core_num());
    size_t* currentWorkSpace = tilingContext_->GetWorkspaceSizes(1);
    currentWorkSpace[0] = compileInfo_->sysWorkspaceSize;
    tilingData_.SaveToBuffer(tilingContext_->GetRawTilingData()->GetData(),
                             tilingContext_->GetRawTilingData()->GetCapacity());
    tilingContext_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());
    TilingDataPrint();
    return ge::GRAPH_SUCCESS;
}

void GatherElementsTiling::TilingDataPrint()
{
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] tilingMode=%ld.", tilingData_.get_tilingMode());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] axis=%ld.", tilingData_.get_axis());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] params_pre=%ld.", tilingData_.get_params_pre());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] params_axis=%ld.", tilingData_.get_params_axis());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] params_row=%ld.", tilingData_.get_params_row());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] params_total=%ld.", tilingData_.get_params_total());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] need_core_num=%ld.", tilingData_.get_need_core_num());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] indices_num=%ld.", tilingData_.get_indices_num());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] indices_axis=%ld.", tilingData_.get_indices_axis());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] indices_num_each_core=%ld.", tilingData_.get_indices_num_each_core());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] indices_num_remaining=%ld.", tilingData_.get_indices_num_remaining());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] indices_loop_num=%ld.", tilingData_.get_indices_loop_num());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] indices_row_num_once=%ld.", tilingData_.get_indices_row_num_once());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] indices_row_num_last=%ld.", tilingData_.get_indices_row_num_last());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] remaining_block_remain=%ld.", tilingData_.get_remaining_block_remain());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] remaining_block_num=%ld.", tilingData_.get_remaining_block_num());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] slice_thickness_once=%ld.", tilingData_.get_slice_thickness_once());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] slice_thickness_last=%ld.", tilingData_.get_slice_thickness_last());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] slice_num=%ld.", tilingData_.get_slice_num());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] indices_slice_thickness_dim1=%ld.",
            tilingData_.get_indices_slice_thickness_dim1());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] indices_slice_thickness_dim1_last=%ld.",
            tilingData_.get_indices_slice_thickness_dim1_last());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] indices_slice_num_dim1=%ld.", tilingData_.get_indices_slice_num_dim1());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] params_shape_0=%ld.", tilingData_.get_params_shape_0());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] params_shape_1=%ld.", tilingData_.get_params_shape_1());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] params_shape_2=%ld.", tilingData_.get_params_shape_2());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] params_shape_3=%ld.", tilingData_.get_params_shape_3());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] params_shape_4=%ld.", tilingData_.get_params_shape_4());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] params_shape_5=%ld.", tilingData_.get_params_shape_5());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] params_shape_6=%ld.", tilingData_.get_params_shape_6());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] params_shape_7=%ld.", tilingData_.get_params_shape_7());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] indices_shape_0=%ld.", tilingData_.get_indices_shape_0());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] indices_shape_1=%ld.", tilingData_.get_indices_shape_1());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] indices_shape_2=%ld.", tilingData_.get_indices_shape_2());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] indices_shape_3=%ld.", tilingData_.get_indices_shape_3());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] indices_shape_4=%ld.", tilingData_.get_indices_shape_4());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] indices_shape_5=%ld.", tilingData_.get_indices_shape_5());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] indices_shape_6=%ld.", tilingData_.get_indices_shape_6());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] indices_shape_7=%ld.", tilingData_.get_indices_shape_7());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] dims=%ld.", tilingData_.get_dims());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] repeat_per_core=%ld.", tilingData_.get_repeat_per_core());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] rounds=%ld.", tilingData_.get_rounds());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] rounds_tail=%ld.", tilingData_.get_rounds_tail());
    OP_LOGD(tilingContext_->GetNodeName(), "[tilingData] dbFlag=%ld.", tilingData_.get_dbFlag());
}

ge::graphStatus Tiling4GatherElements(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "Tiling4GatherElements running begin");
    if (context == nullptr) {
        OP_LOGE("GatherElements", "The context is nullptr.");
        return ge::GRAPH_FAILED;
    }
    GatherElementsTiling tilingObject(context);
    OP_CHECK_IF(tilingObject.Init() != ge::GRAPH_SUCCESS,
                OP_LOGE(context->GetNodeName(), "gather elements tiling init fail"),
                return ge::GRAPH_FAILED);
    return tilingObject.SetKernelTiling();
}

ge::graphStatus TilingPrepare4GatherElements(gert::TilingParseContext *context)
{
    OP_LOGD(context->GetNodeName(), "Tiling Prepare For GatherElements start.");
    auto compileInfo = context->GetCompiledInfo<GatherElementsCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->core_num = ascendcPlatform.GetCoreNumAiv();
    uint64_t ub_size;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);
    compileInfo->ub_size = static_cast<int64_t>(ub_size);
    OP_CHECK_IF((compileInfo->ub_size <= 0), OP_LOGE(context->GetNodeName(), "Failed to get ub size"),
                return ge::GRAPH_FAILED);
    OP_LOGD(context->GetNodeName(), "ub_size_platform is %lu", compileInfo->ub_size);
    compileInfo->sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    OP_LOGD(context->GetNodeName(), "sysWorkspaceSize is %lu", compileInfo->sysWorkspaceSize);
    OP_LOGD(context->GetNodeName(), "Tiling Prepare For GatherElements end.");
    return ge::GRAPH_SUCCESS;
}

// register tiling interface of the GatherElements op.
IMPL_OP_OPTILING(GatherElements)
    .Tiling(Tiling4GatherElements)
    .TilingParse<GatherElementsCompileInfo>(TilingPrepare4GatherElements);
} // namespace optiling
