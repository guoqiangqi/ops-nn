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
 * \file max_pool3d_with_argmax_v2_ksize_one_tiling.cpp
 * \brief
 */

#include <algorithm>
#include <string>
#include "log/log.h"
#include "util/math_util.h"
#include "error_util.h"
#include "op_host/tiling_base.h"
#include "op_host/tiling_templates_registry.h"
#include "max_pool3d_with_argmax_v2_ksize_one_tiling.h"
#include "op_common/op_host/util/platform_util.h"
#include "platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "platform/platform_info.h"
#include "op_host/tiling_util.h"

namespace optiling {
static constexpr int64_t KSIZE_ONE_NO_PADDING_TILING_KEY = 500001;
static constexpr int64_t KSIZE_ONE_PAD_TILING_KEY = 500002;
static constexpr int64_t FLOAT16_OR_BF16_SIZE = 2;
static constexpr int64_t FLOAT32_SIZE = 4;
static constexpr int64_t INT32_SIZE = 4;
static constexpr int64_t INT64_SIZE = 8;
static constexpr int64_t UB_RESERVED_SIZE = 1024;
static constexpr int64_t DOUBLE_BUFFER = 2;
static constexpr int64_t COEXISTING_QUANTITY = 3; // input + output + argmax
static constexpr int64_t NCDHW_DIMS = 5;
static constexpr int64_t KERNEL_POS = 0;
static constexpr int64_t STRIDE_POS = 1;
static constexpr int64_t PADDING_POS = 2;
static constexpr int64_t DILATION_POS = 3;
static constexpr int64_t CEIL_POS = 4;
static constexpr int64_t FORMAT_POS = 5;
static constexpr int64_t DTYPE_POS = 6;
static const int32_t MP_MAX_3D_DIM_ZERO = 0;
static const int32_t MP_MAX_3D_DIM_ONE = 1;
static const int32_t MP_MAX_3D_DIM_TWO = 2;
static const int32_t MP_MAX_3D_DIM_THREE = 3;
static const int32_t MP_MAX_3D_DIM_FOUR = 4;
static const int64_t MP_MAX_3D_TYPE_INT32 = 3;
static const int64_t MP_MAX_3D_TYPE_INT64 = 9;

static const gert::Shape g_vec_1_shape = {1};

static const gert::Shape& EnsureNotScalar(const gert::Shape& in_shape)
{
    if (in_shape.IsScalar()) {
        return g_vec_1_shape;
    }
    return in_shape;
}

ge::graphStatus MaxPool3DWithArgmaxV2KsizeOneTiling::GetPlatformInfo()
{
    auto platformPtr = context_->GetPlatformInfo();
    if (platformPtr == nullptr) {
        auto compileInfoPtr = static_cast<const MaxPool3DWithArgmaxV2CompileInfo*>(context_->GetCompileInfo());
        OP_CHECK_IF(
            compileInfoPtr == nullptr, OP_LOGE(context_->GetNodeName(), "compile info is null"),
            return ge::GRAPH_FAILED);
        coreNum = compileInfoPtr->coreNum;
        ubSize = compileInfoPtr->ubSize;
    } else {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformPtr);
        coreNum = ascendcPlatform.GetCoreNumAiv();
        uint64_t ubSizePlatform;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatform);
        ubSize = ubSizePlatform;
    }
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context_->GetNodeName(), "coreNum is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPool3DWithArgmaxV2KsizeOneTiling::GetShapeAttrsInfo()
{
    auto platformInfo = context_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, platformInfo);
    if (!Ops::NN::OpTiling::IsRegbaseSocVersion(context_)) {
        return ge::GRAPH_PARAM_INVALID;
    }

    auto inputX = context_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputX);
    auto inputShape = EnsureNotScalar(inputX->GetStorageShape());
    OP_CHECK_IF(
        inputShape.GetDimNum() != NCDHW_DIMS,
        OP_LOGE(
            context_->GetNodeName(), "MaxPool3DWithArgmaxV2: input shape dim = %zu, should be equal 5",
            inputShape.GetDimNum()),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        inputShape.GetShapeSize() <= 0,
        OP_LOGE(
            context_->GetNodeName(), "MaxPool3DWithArgmaxV2: input shape size %ld less than zero failed",
            inputShape.GetShapeSize()),
        return ge::GRAPH_FAILED);

    auto inputDesc = context_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputDesc);
    dtype = inputDesc->GetDataType();
    if (dtype != ge::DataType::DT_BF16 && dtype != ge::DataType::DT_FLOAT16 && dtype != ge::DataType::DT_FLOAT) {
        OP_LOGE(context_->GetNodeName(), "MaxPool3DWithArgmaxV2: invalid dtype");
        return ge::GRAPH_FAILED;
    }

    auto outX = context_->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outX);
    auto outShape = EnsureNotScalar(outX->GetStorageShape());
    auto indicesX = context_->GetOutputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, indicesX);
    auto indicesShape = EnsureNotScalar(indicesX->GetStorageShape());
    if (indicesShape != outShape) {
        OP_LOGE(context_->GetNodeName(), "MaxPool3DWithArgmaxV2: indices shape and values shape is different");
        return ge::GRAPH_FAILED;
    }

    auto runtimeAttrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, runtimeAttrs);
    std::string inputFormatStr("NCDHW");
    const char* inputFormat = runtimeAttrs->GetAttrPointer<char>(FORMAT_POS);
    if (inputFormat != nullptr) {
        inputFormatStr = inputFormat;
    }

    int d_dim = MP_MAX_3D_DIM_TWO;
    int h_dim = MP_MAX_3D_DIM_THREE;
    int w_dim = MP_MAX_3D_DIM_FOUR;

    if (inputFormatStr == "NCDHW") {
        inputData.inputFormat = ge::Format::FORMAT_NCDHW;
        inputData.nInput = inputShape.GetDim(MP_MAX_3D_DIM_ZERO);
        inputData.cInput = inputShape.GetDim(MP_MAX_3D_DIM_ONE);
        inputData.batches = inputData.nInput * inputData.cInput;
    } else {
        return ge::GRAPH_PARAM_INVALID;
    }

    OP_CHECK_IF(
        outShape.GetDim(d_dim) < 1 || outShape.GetDim(h_dim) < 1 || outShape.GetDim(w_dim) < 1,
        OP_LOGE(
            context_->GetNodeName(), "MaxPool3DWithArgmaxV2: output shape [%ld, %ld, %ld] not support",
            outShape.GetDim(d_dim), outShape.GetDim(h_dim), outShape.GetDim(w_dim)),
        return ge::GRAPH_FAILED);

    inputData.inputShape = array<uint64_t, DHW_DIMS>{
        uint64_t(inputShape.GetDim(d_dim)), uint64_t(inputShape.GetDim(h_dim)), uint64_t(inputShape.GetDim(w_dim))};
    inputData.outShape = array<uint64_t, DHW_DIMS>{
        uint64_t(outShape.GetDim(d_dim)), uint64_t(outShape.GetDim(h_dim)), uint64_t(outShape.GetDim(w_dim))};

    const gert::TypedContinuousVector<int64_t>* kernelSize = runtimeAttrs->GetListInt(KERNEL_POS);
    OP_CHECK_NULL_WITH_CONTEXT(context_, kernelSize);
    inputData.kernelSize = array<uint64_t, DHW_DIMS>{
        uint64_t(*(kernelSize->GetData() + 0)), uint64_t(*(kernelSize->GetData() + 1)),
        uint64_t(*(kernelSize->GetData() + MP_MAX_3D_DIM_TWO))};

    const gert::TypedContinuousVector<int64_t>* stride = runtimeAttrs->GetListInt(STRIDE_POS);
    OP_CHECK_NULL_WITH_CONTEXT(context_, stride);
    inputData.stride = array<uint64_t, DHW_DIMS>{
        uint64_t(*(stride->GetData() + 0)), uint64_t(*(stride->GetData() + 1)),
        uint64_t(*(stride->GetData() + MP_MAX_3D_DIM_TWO))};

    const gert::TypedContinuousVector<int64_t>* padding = runtimeAttrs->GetListInt(PADDING_POS);
    OP_CHECK_NULL_WITH_CONTEXT(context_, padding);
    inputData.pad = array<uint64_t, DHW_DIMS>{
        uint64_t(*(padding->GetData() + 0)), uint64_t(*(padding->GetData() + 1)),
        uint64_t(*(padding->GetData() + MP_MAX_3D_DIM_TWO))};

    inputData.dilation = array<uint64_t, DHW_DIMS>{1, 1, 1};
    const gert::TypedContinuousVector<int64_t>* dilation = runtimeAttrs->GetListInt(DILATION_POS);
    if (dilation != nullptr) {
        inputData.dilation = array<uint64_t, DHW_DIMS>{
            uint64_t(*(dilation->GetData() + 0)), uint64_t(*(dilation->GetData() + 1)),
            uint64_t(*(dilation->GetData() + MP_MAX_3D_DIM_TWO))};
    }

    inputData.ceilMode = false;
    const bool* ceilModePtr = runtimeAttrs->GetAttrPointer<bool>(CEIL_POS);
    if (ceilModePtr != nullptr) {
        inputData.ceilMode = *ceilModePtr;
    }

    int indexDtype = 3;
    const int* indexDtypePtr = runtimeAttrs->GetAttrPointer<int>(DTYPE_POS);
    if (indexDtypePtr != nullptr) {
        indexDtype = *indexDtypePtr;
    }
    switch (indexDtype) {
        case MP_MAX_3D_TYPE_INT32:
            inputData.indexDtype = ge::DataType::DT_INT32;
            break;
        case MP_MAX_3D_TYPE_INT64:
            inputData.indexDtype = ge::DataType::DT_INT64;
            break;
        default:
            inputData.indexDtype = ge::DataType::DT_INT32;
            break;
    }

    return ge::GRAPH_SUCCESS;
}

bool MaxPool3DWithArgmaxV2KsizeOneTiling::IsCapable()
{
    // Only handle ksize=(1,1,1) and stride=(1,1,1), NCDHW format
    if (inputData.kernelSize[D_DIM] != 1 || inputData.kernelSize[H_DIM] != 1 || inputData.kernelSize[W_DIM] != 1) {
        return false;
    }
    if (inputData.stride[D_DIM] != 1 || inputData.stride[H_DIM] != 1 || inputData.stride[W_DIM] != 1) {
        return false;
    }
    if (inputData.inputFormat != ge::Format::FORMAT_NCDHW) {
        return false;
    }
    isPad_ = (inputData.pad[D_DIM] != 0 || inputData.pad[H_DIM] != 0 || inputData.pad[W_DIM] != 0);
    InitializationVars();
    return true;
}

uint64_t MaxPool3DWithArgmaxV2KsizeOneTiling::GetTilingKey() const
{
    return isPad_ ? KSIZE_ONE_PAD_TILING_KEY : KSIZE_ONE_NO_PADDING_TILING_KEY;
}

void MaxPool3DWithArgmaxV2KsizeOneTiling::InitializationVars()
{
    inputBytes_ = (dtype == ge::DataType::DT_FLOAT) ? FLOAT32_SIZE : FLOAT16_OR_BF16_SIZE;
    indexBytes_ = inputData.indexDtype == ge::DataType::DT_INT32 ? INT32_SIZE : INT64_SIZE;
    ncTotal_ = static_cast<int64_t>(inputData.nInput) * static_cast<int64_t>(inputData.cInput);
    oneBlockNum_ = Ops::Base::GetUbBlockSize(context_) / inputBytes_;
    // Available UB per buffer = (total - reserved) / (doubleBuffer * coexistingBuffers)
    availableUb_ = static_cast<int64_t>(ubSize - UB_RESERVED_SIZE) / (DOUBLE_BUFFER * COEXISTING_QUANTITY);
    // Convert to element count based on the larger of input and index sizes
    int64_t maxElemBytes = std::max(inputBytes_, indexBytes_);
    availableUb_ = availableUb_ / maxElemBytes;
}

void MaxPool3DWithArgmaxV2KsizeOneTiling::DoUBTiling()
{
    int64_t dOut = static_cast<int64_t>(inputData.outShape[D_DIM]);
    int64_t hOut = static_cast<int64_t>(inputData.outShape[H_DIM]);
    int64_t wOut = static_cast<int64_t>(inputData.outShape[W_DIM]);
    int64_t totalDHW = dOut * hOut * wOut;

    // Strategy: try to fit as much as possible into UB
    // Try NC * D * H * W
    if (totalDHW <= availableUb_) {
        int64_t maxNc = availableUb_ / totalDHW;
        ncInner_ = std::min(ncTotal_, maxNc);
        dInner_ = dOut;
        hInner_ = hOut;
        wInner_ = wOut;
    }
    // Try D * H * W
    else if (hOut * wOut <= availableUb_) {
        ncInner_ = 1;
        int64_t maxD = availableUb_ / (hOut * wOut);
        dInner_ = std::min(dOut, maxD);
        hInner_ = hOut;
        wInner_ = wOut;
    }
    // Try H * W
    else if (wOut <= availableUb_) {
        ncInner_ = 1;
        dInner_ = 1;
        int64_t maxH = availableUb_ / wOut;
        hInner_ = std::min(hOut, maxH);
        wInner_ = wOut;
    }
    // Split W
    else {
        ncInner_ = 1;
        dInner_ = 1;
        hInner_ = 1;
        wInner_ = availableUb_;
    }

    ncOuter_ = (ncTotal_ + ncInner_ - 1) / ncInner_;
    dOuter_ = (dOut + dInner_ - 1) / dInner_;
    hOuter_ = (hOut + hInner_ - 1) / hInner_;
    wOuter_ = (wOut + wInner_ - 1) / wInner_;
}

void MaxPool3DWithArgmaxV2KsizeOneTiling::DoBlockTiling()
{
    int64_t totalLoop = ncOuter_ * dOuter_ * hOuter_ * wOuter_;
    blockFactor_ = totalLoop / static_cast<int64_t>(coreNum);
    blockTail_ = totalLoop - blockFactor_ * static_cast<int64_t>(coreNum);
    usedCoreNum_ = (blockFactor_ == 0) ? blockTail_ : static_cast<int64_t>(coreNum);

    // Calculate buffer sizes (aligned to block)
    int64_t maxW = wInner_;
    int64_t inputAligned =
        Ops::Base::CeilAlign(maxW * inputBytes_, static_cast<int64_t>(Ops::Base::GetUbBlockSize(context_)));
    int64_t argmaxAligned =
        Ops::Base::CeilAlign(maxW * indexBytes_, static_cast<int64_t>(Ops::Base::GetUbBlockSize(context_)));
    inputBufferSize_ = inputAligned;
    argmaxBufferSize_ = argmaxAligned;
}

void MaxPool3DWithArgmaxV2KsizeOneTiling::SetTilingData()
{
    int64_t dOut = static_cast<int64_t>(inputData.outShape[D_DIM]);
    int64_t hOut = static_cast<int64_t>(inputData.outShape[H_DIM]);
    int64_t wOut = static_cast<int64_t>(inputData.outShape[W_DIM]);

    tilingData_->dInput = static_cast<int64_t>(inputData.inputShape[D_DIM]);
    tilingData_->hInput = static_cast<int64_t>(inputData.inputShape[H_DIM]);
    tilingData_->wInput = static_cast<int64_t>(inputData.inputShape[W_DIM]);
    tilingData_->dOutput = dOut;
    tilingData_->hOutput = hOut;
    tilingData_->wOutput = wOut;
    tilingData_->padD = static_cast<int64_t>(inputData.pad[D_DIM]);
    tilingData_->padH = static_cast<int64_t>(inputData.pad[H_DIM]);
    tilingData_->padW = static_cast<int64_t>(inputData.pad[W_DIM]);
    tilingData_->ncInner = ncInner_;
    tilingData_->ncTail = ncTotal_ - (ncOuter_ - 1) * ncInner_;
    tilingData_->ncOuter = ncOuter_;
    tilingData_->dInner = dInner_;
    tilingData_->dTail = dOut - (dOuter_ - 1) * dInner_;
    tilingData_->dOuter = dOuter_;
    tilingData_->hInner = hInner_;
    tilingData_->hTail = hOut - (hOuter_ - 1) * hInner_;
    tilingData_->hOuter = hOuter_;
    tilingData_->wInner = wInner_;
    tilingData_->wTail = wOut - (wOuter_ - 1) * wInner_;
    tilingData_->wOuter = wOuter_;
    tilingData_->blockFactor = blockFactor_;
    tilingData_->blockTail = blockTail_;
    tilingData_->usedCoreNum = usedCoreNum_;
    tilingData_->inputBufferSize = inputBufferSize_;
    tilingData_->argmaxBufferSize = argmaxBufferSize_;
}

ge::graphStatus MaxPool3DWithArgmaxV2KsizeOneTiling::DoOpTiling()
{
    DoUBTiling();
    DoBlockTiling();
    SetTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPool3DWithArgmaxV2KsizeOneTiling::PostTiling()
{
    context_->SetBlockDim(usedCoreNum_);
    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE("MaxPool3DWithArgmaxV2", MaxPool3DWithArgmaxV2KsizeOneTiling, 3);

} // namespace optiling