/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv2d_demo_base_tiling.cpp
 * \brief Conv2DDemo base tiling implementation.
 */

#include "conv2d_demo_base_tiling.h"

namespace optiling {
namespace conv_ops_tiling {
// attr index: same order as declared in conv2d_demo_def.cpp (strides, pads, dilations)
constexpr size_t DEMO_ATTR_STRIDES_INDEX = 0;
constexpr size_t DEMO_ATTR_PADS_INDEX = 1;
constexpr size_t DEMO_ATTR_DILATIONS_INDEX = 2;
// input index: x(0, NCHW), filter(1, NCHW), bias(2, optional)
constexpr size_t DEMO_INPUT_FMAP_INDEX = 0;
constexpr size_t DEMO_INPUT_WEIGHT_INDEX = 1;
constexpr size_t DEMO_INPUT_BIAS_INDEX = 2;
// the demo kernel binds cores on the batch axis only, blockDim is fixed to 32
constexpr uint32_t DEMO_BLOCK_DIM = 32;

// calculate total tilingdata
ge::graphStatus Conv2dDemoBaseTiling::DoOpTiling()
{
    auto xShapePtr = context_->GetInputShape(DEMO_INPUT_FMAP_INDEX);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, xShapePtr);
    auto filterShapePtr = context_->GetInputShape(DEMO_INPUT_WEIGHT_INDEX);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, filterShapePtr);
    const auto& xShape = xShapePtr->GetOriginShape();           // (batch, cin, hin, win), NCHW
    const auto& filterShape = filterShapePtr->GetOriginShape(); // (cout, cin, kh, kw), NCHW

    auto attrs = context_->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    const gert::ContinuousVector* stridesList = attrs->GetAttrPointer<gert::ContinuousVector>(DEMO_ATTR_STRIDES_INDEX);
    const gert::ContinuousVector* padsList = attrs->GetAttrPointer<gert::ContinuousVector>(DEMO_ATTR_PADS_INDEX);
    const gert::ContinuousVector* dilationsList =
        attrs->GetAttrPointer<gert::ContinuousVector>(DEMO_ATTR_DILATIONS_INDEX);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, stridesList);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, padsList);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, dilationsList);
    const int64_t* stridesData = reinterpret_cast<const int64_t*>(stridesList->GetData());
    const int64_t* padsData = reinterpret_cast<const int64_t*>(padsList->GetData());
    const int64_t* dilationsData = reinterpret_cast<const int64_t*>(dilationsList->GetData());

    const uint64_t batch = static_cast<uint64_t>(xShape.GetDim(0));
    const uint64_t cin = static_cast<uint64_t>(xShape.GetDim(1));
    const uint64_t hin = static_cast<uint64_t>(xShape.GetDim(2));
    const uint64_t win = static_cast<uint64_t>(xShape.GetDim(3));
    const uint64_t cout = static_cast<uint64_t>(filterShape.GetDim(0));
    const uint64_t kh = static_cast<uint64_t>(filterShape.GetDim(2));
    const uint64_t kw = static_cast<uint64_t>(filterShape.GetDim(3));

    // strides/dilations are 4-elem lists [1, 1, strideH, strideW] / [1, 1, dilationH, dilationW];
    // pads is a 4-elem list [padTop, padBottom, padLeft, padRight]
    const uint64_t strideH = static_cast<uint64_t>(stridesData[2]);
    const uint64_t strideW = static_cast<uint64_t>(stridesData[3]);
    const uint64_t dilationH = static_cast<uint64_t>(dilationsData[2]);
    const uint64_t dilationW = static_cast<uint64_t>(dilationsData[3]);
    const uint64_t padTop = static_cast<uint64_t>(padsData[0]);
    const uint64_t padBottom = static_cast<uint64_t>(padsData[1]);
    const uint64_t padLeft = static_cast<uint64_t>(padsData[2]);
    const uint64_t padRight = static_cast<uint64_t>(padsData[3]);

    const uint64_t hout = (hin + padTop + padBottom - dilationH * (kh - 1) - 1) / strideH + 1;
    const uint64_t wout = (win + padLeft + padRight - dilationW * (kw - 1) - 1) / strideW + 1;

    Conv2DDemoTilingData* tilingData_ = context_->GetTilingData<Conv2DDemoTilingData>();
    OPS_CHECK_NULL_WITH_CONTEXT(context_, tilingData_);

    // According to the input shape, fill in the tiling parameters.
    tilingData_->conv2dDemoRunInfo.batch = batch;
    tilingData_->conv2dDemoRunInfo.cin = cin;
    tilingData_->conv2dDemoRunInfo.hin = hin;
    tilingData_->conv2dDemoRunInfo.win = win;
    tilingData_->conv2dDemoRunInfo.cout = cout;
    tilingData_->conv2dDemoRunInfo.kh = kh;
    tilingData_->conv2dDemoRunInfo.kw = kw;
    tilingData_->conv2dDemoRunInfo.hout = hout;
    tilingData_->conv2dDemoRunInfo.wout = wout;
    tilingData_->conv2dDemoRunInfo.batchDim = 1;
    tilingData_->conv2dDemoRunInfo.nDim = 1;
    tilingData_->conv2dDemoRunInfo.hasBias = context_->GetInputShape(DEMO_INPUT_BIAS_INDEX) != nullptr ? 1 : 0;
    tilingData_->conv2dApiDemoTiling.singleCoreBatch = 1;
    tilingData_->conv2dApiDemoTiling.hoL0 = hout * wout; // the val of hoL0 means mCut, It needs to be set to ho*wo.
    tilingData_->conv2dApiDemoTiling.woL0 = 0;           // the val of woL0 is not in use, so set it to 0.
    tilingData_->conv2dApiDemoTiling.kL0 = 16;
    tilingData_->conv2dApiDemoTiling.nL0 = 16;
    tilingData_->conv2dApiDemoTiling.kAL1 = kh * kw * cin; // both L1 buffers hold the full K
    tilingData_->conv2dApiDemoTiling.kBL1 = kh * kw * cin;
    tilingData_->conv2dApiDemoTiling.strideH = static_cast<uint32_t>(strideH);
    tilingData_->conv2dApiDemoTiling.strideW = static_cast<uint32_t>(strideW);
    tilingData_->conv2dApiDemoTiling.dilationH = static_cast<uint32_t>(dilationH);
    tilingData_->conv2dApiDemoTiling.dilationW = static_cast<uint32_t>(dilationW);
    tilingData_->conv2dApiDemoTiling.padTop = static_cast<uint32_t>(padTop);
    tilingData_->conv2dApiDemoTiling.padBottom = static_cast<uint32_t>(padBottom);
    tilingData_->conv2dApiDemoTiling.padLeft = static_cast<uint32_t>(padLeft);
    tilingData_->conv2dApiDemoTiling.padRight = static_cast<uint32_t>(padRight);
    return ge::GRAPH_SUCCESS;
}

// reset conv2d API's tilingdata
ge::graphStatus Conv2dDemoBaseTiling::DoLibApiTiling()
{
    Conv2DDemoTilingData* tilingData_ = context_->GetTilingData<Conv2DDemoTilingData>();
    OPS_CHECK_NULL_WITH_CONTEXT(context_, tilingData_);
    this->conv2dApiTiling_.GetTiling(tilingData_->conv2dApiDemoTiling);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Conv2dDemoBaseTiling::PostTiling()
{
    context_->SetBlockDim(DEMO_BLOCK_DIM);
    return ge::GRAPH_SUCCESS;
}
} // namespace conv_ops_tiling
} // namespace optiling
