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

namespace optiling
{
static constexpr int64_t KSIZE_ONE_NO_PAD_TILING_KEY = 500001;
static constexpr int64_t KSIZE_ONE_PAD_TILING_KEY = 500002;
static constexpr int64_t FLOAT16_OR_BF16_SIZE = 2;
static constexpr int64_t FLOAT32_SIZE = 4;
static constexpr int64_t INT32_SIZE = 4;
static constexpr int64_t UB_RESERVED_SIZE = 1024;
static constexpr int64_t DOUBLE_BUFFER = 2;
static constexpr int64_t COEXISTING_QUANTITY = 3;  // input + output + argmax
static constexpr int64_t NCDHW_DIMS = 5;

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
    OP_CHECK_IF(
        coreNum == 0, OP_LOGE(context_->GetNodeName(), "coreNum is 0"),
        return ge::GRAPH_FAILED);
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
    OP_CHECK_IF(inputShape.GetDimNum() != NCDHW_DIMS,
                OP_LOGE(context_->GetNodeName(),
                        "MaxPool3DWithArgmaxV2: input shape dim = %zu, should be equal 5",
                        inputShape.GetDimNum()),
                return ge::GRAPH_FAILED);

    auto inputDesc = context_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputDesc);
    dtype = inputDesc->GetDataType();
    if (dtype != ge::DataType::DT_BF16 && dtype != ge::DataType::DT_FLOAT16 && dtype != ge::DataType::DT_FLOAT) {
        OP_LOGE(context_->GetNodeName(), "MaxPool3DWithArgmaxV2: invalid dtype");
        return ge::GRAPH_FAILED;
    }

    inputData.nInput = inputShape.GetDim(0);
    inputData.cInput = inputShape.GetDim(1);
    inputData.inputShape[D_DIM] = inputShape.GetDim(2);
    inputData.inputShape[H_DIM] = inputShape.GetDim(3);
    inputData.inputShape[W_DIM] = inputShape.GetDim(4);

    // Get attrs
    const gert::RuntimeAttrs* attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    auto ksize = attrs->GetAttrPointer<gert::ContinuousVector>(0);
    auto strides = attrs->GetAttrPointer<gert::ContinuousVector>(1);
    auto pads = attrs->GetAttrPointer<gert::ContinuousVector>(2);
    auto dilation = attrs->GetAttrPointer<gert::ContinuousVector>(3);
    OP_CHECK_NULL_WITH_CONTEXT(context_, ksize);
    OP_CHECK_NULL_WITH_CONTEXT(context_, strides);
    OP_CHECK_NULL_WITH_CONTEXT(context_, pads);
    OP_CHECK_NULL_WITH_CONTEXT(context_, dilation);

    inputData.kernelSize[D_DIM] = *(ksize->GetData<int64_t>() + 0);
    inputData.kernelSize[H_DIM] = *(ksize->GetData<int64_t>() + 1);
    inputData.kernelSize[W_DIM] = *(ksize->GetData<int64_t>() + 2);
    inputData.stride[D_DIM] = *(strides->GetData<int64_t>() + 0);
    inputData.stride[H_DIM] = *(strides->GetData<int64_t>() + 1);
    inputData.stride[W_DIM] = *(strides->GetData<int64_t>() + 2);
    inputData.pad[D_DIM] = *(pads->GetData<int64_t>() + 0);
    inputData.pad[H_DIM] = *(pads->GetData<int64_t>() + 2);
    inputData.pad[W_DIM] = *(pads->GetData<int64_t>() + 4);
    inputData.dilation[D_DIM] = *(dilation->GetData<int64_t>() + 0);
    inputData.dilation[H_DIM] = *(dilation->GetData<int64_t>() + 1);
    inputData.dilation[W_DIM] = *(dilation->GetData<int64_t>() + 2);

    auto outX = context_->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outX);
    auto outShape = EnsureNotScalar(outX->GetStorageShape());
    inputData.outShape[D_DIM] = outShape.GetDim(2);
    inputData.outShape[H_DIM] = outShape.GetDim(3);
    inputData.outShape[W_DIM] = outShape.GetDim(4);

    inputData.inputFormat = inputDesc->GetFormat();

    return ge::GRAPH_SUCCESS;
}

bool MaxPool3DWithArgmaxV2KsizeOneTiling::IsCapable()
{
    // Only handle ksize=(1,1,1) and stride=(1,1,1), NCDHW format
    if (inputData.kernelSize[D_DIM] != 1 || inputData.kernelSize[H_DIM] != 1 ||
        inputData.kernelSize[W_DIM] != 1) {
        return false;
    }
    if (inputData.stride[D_DIM] != 1 || inputData.stride[H_DIM] != 1 ||
        inputData.stride[W_DIM] != 1) {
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
    return isPad_ ? KSIZE_ONE_PAD_TILING_KEY : KSIZE_ONE_NO_PAD_TILING_KEY;
}

void MaxPool3DWithArgmaxV2KsizeOneTiling::InitializationVars()
{
    inputBytes_ = (dtype == ge::DataType::DT_FLOAT) ? FLOAT32_SIZE : FLOAT16_OR_BF16_SIZE;
    indexBytes_ = INT32_SIZE;  // argmax is INT32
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
    int64_t inputAligned = Ops::Base::CeilAlign(maxW * inputBytes_, Ops::Base::GetUbBlockSize(context_));
    int64_t argmaxAligned = Ops::Base::CeilAlign(maxW * indexBytes_, Ops::Base::GetUbBlockSize(context_));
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

}  // namespace optiling