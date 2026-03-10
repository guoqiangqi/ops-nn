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
 * \file confusion_softmax_grad_tiling_base.cpp
 * \brief
 */

#include "confusion_softmax_grad_tiling.h"

using namespace AscendC;

namespace optiling
{
ge::graphStatus ConfusionSoftmaxGradTilingBase::GetShapeAttrsInfo()
{
    OP_CHECK_IF(context_ == nullptr, OP_LOGE("SoftmaxV2TilingBase", "context is nullptr."),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(GetAndCheckDtypes() != ge::GRAPH_SUCCESS, , return ge::GRAPH_FAILED);
    OP_CHECK_IF(GetDimsAndCheckShapeValid() != ge::GRAPH_SUCCESS, , return ge::GRAPH_FAILED);

    reduceAxes_ = xShapeSize_ - 1;
    // 合轴(a1_, r_, a0_)
    a1_ = DIM_NUM_ONE;
    r_ = xShape_[reduceAxes_];
    a0_ = DIM_NUM_ONE;
    for (int i = 0; i < xShapeSize_; i++) {
        if (i < reduceAxes_) {
            a1_ *= xShape_[i];
        } else if (i > reduceAxes_) {
            a0_ *= xShape_[i];
        }
    }

    OP_LOGD(context_->GetNodeName(), "input original shape is:(%s), axes is:%ld, fused shape is: (%ld, %ld, %ld)\n",
            VectorToString(xShape_).c_str(), reduceAxes_, a1_, r_, a0_);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ConfusionSoftmaxGradDSLTiling(gert::TilingContext* context, const SoftmaxGradCompileInfo* compileInfo)
{
    // get input
    uint64_t inputNums = context->GetComputeNodeInputNum();
    OP_CHECK_IF(
        (inputNums < 1),
        OP_LOGE(context->GetNodeName(), "inputNums is: %ld, less than one", inputNums),
        return ge::GRAPH_FAILED);
    std::vector<gert::Shape> inputShapes(inputNums);
    for (uint64_t i = 0; i < inputNums; i++) {
        auto inputShape = context->GetInputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
        inputShapes[i] = Ops::NN::OpTiling::EnsureNotScalar(inputShape->GetStorageShape());
    }
    auto desc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, desc);
    DataType dataType = desc->GetDataType();

    // get attr for reduce axis
    std::vector<int64_t> axis;
    auto inputFormat = desc->GetFormat().GetStorageFormat();
    ge::Format oriFormat = desc->GetOriginFormat();
    if (oriFormat == ge::FORMAT_NHWC && inputFormat == ge::Format::FORMAT_NC1HWC0) {
        int64_t reduceAxis0 = NEGATIVE_FOUR;
        int64_t reduceAxis1 = NEGATIVE_ONE;
        axis = {reduceAxis0, reduceAxis1};
    } else if ((oriFormat == ge::FORMAT_NCHW && inputFormat == ge::Format::FORMAT_NC1HWC0) || 
        (oriFormat == ge::FORMAT_NCDHW && inputFormat == ge::Format::FORMAT_NDC1HWC0)) {
        int64_t reduceAxis0 = NEGATIVE_TWO;
        axis = {reduceAxis0};
    } else if ((oriFormat == ge::FORMAT_NDHWC || oriFormat == ge::FORMAT_DHWNC) && (inputFormat == ge::Format::FORMAT_NDC1HWC0)) {
        int64_t reduceAxis0 = NEGATIVE_FOUR;
        int64_t reduceAxis1 = NEGATIVE_ONE;
        axis = {reduceAxis0, reduceAxis1};
    } else if (((oriFormat == ge::FORMAT_CHWN || oriFormat == ge::FORMAT_HWCN) && (inputFormat == ge::Format::FORMAT_NC1HWC0)) 
                || ((oriFormat == ge::FORMAT_DHWCN) && (inputFormat == ge::Format::FORMAT_NDC1HWC0))) {
        int64_t reduceAxis0 = NUM_ZERO;
        axis = {reduceAxis0};
    } else if (inputFormat == ge::Format::FORMAT_FRACTAL_NZ) {
        int64_t reduceAxis0 = NEGATIVE_ONE;
        int64_t reduceAxis1 = NEGATIVE_FOUR;
        axis = {reduceAxis0, reduceAxis1};
    } else {
        int64_t reduceAxis0 = NEGATIVE_ONE;
        axis = {reduceAxis0};
    }
    // do autotiling
    OpInfo opInfo(compileInfo->dslCompileInfo.get());
    opInfo.SetInputShape(&inputShapes);
    opInfo.SetInputType(&dataType);
    opInfo.SetAxes(&axis);
    OP_CHECK_IF(!DoAutoTiling(context, &opInfo),
                OP_LOGE(context->GetNodeName(), "call DoAutoTiling failed."),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingForConfusionSoftmaxGrad(gert::TilingContext* context)
{
    if (context == nullptr) {
        OP_LOGE("ConfusionSoftmaxGradTilingBase", "Tiling context is nullptr");
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context->GetNodeName(), "TilingForConfusionSoftmaxGrad enter");
    auto compileInfo = reinterpret_cast<const SoftmaxGradCompileInfo*>(context->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    if (compileInfo->isAscendC) {
        OP_LOGD(context->GetNodeName(), "ConfusionSoftmaxGradTilingBase Ascendc enter");
        return TilingRegistry::GetInstance().DoTilingImpl(context);
    }
    OP_LOGD(context->GetNodeName(), "ConfusionSoftmaxGradDSLTiling enter");
    return ConfusionSoftmaxGradDSLTiling(context, compileInfo);
}

IMPL_OP_OPTILING(ConfusionSoftmaxGrad)
    .Tiling(TilingForConfusionSoftmaxGrad)
    .TilingParse<SoftmaxGradCompileInfo>(TilingPrepareForSoftmaxGrad);

}  // namespace optiling
