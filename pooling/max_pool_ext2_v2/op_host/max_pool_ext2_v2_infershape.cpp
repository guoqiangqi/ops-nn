/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * the CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file max_pool_ext2_v2_infershape.cpp
 * \brief InferShape and InferDataType for MaxPoolExt2V2
 *        Reads ksize/strides from ATTR (not INPUT). No value dependency.
 */

#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/shape_util.h"
#include <algorithm>

using namespace ge;
namespace ops {
constexpr int64_t UNKNOWN_DIM_VALUE_ = -1LL;
constexpr int64_t UNKNOWN_RANK_DIM_VALUE_ = -2LL;
constexpr size_t SHAPE_NHWC_SIZE = 4;
constexpr size_t INSHAPE_DIM_NUM = 4;

// MaxPoolExt2V2 ATTR 索引: ksize(0), strides(1), padding(2), data_format(3)
constexpr size_t EXT2_INDEX_KSIZE = 0;
constexpr size_t EXT2_INDEX_STRIDES = 1;
constexpr size_t EXT2_INDEX_PADDING = 2;
constexpr size_t EXT2_INDEX_DATA_FORMAT = 3;

using InferShapePaddingFunc = ge::graphStatus (*)(gert::InferShapeContext*, size_t, size_t);

/*!
 * \brief 校验 ksize 属性（ksize 长度==4, ksize[0]==1, ksize[C_dim]==1）
 *        MDE §7.5 要求 infershape + tiling 双重校验
 */
static ge::graphStatus ValidateKsizeAttrs(gert::InferShapeContext* context, size_t hDim)
{
    const char* opName_ = "MaxPoolExt2V2";
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    auto ksize = attrs->GetAttrPointer<gert::ContinuousVector>(EXT2_INDEX_KSIZE);
    OP_CHECK_NULL_WITH_CONTEXT(context, ksize);
    if (static_cast<uint64_t>(ksize->GetSize()) != SHAPE_NHWC_SIZE) {
        OP_LOGE_FOR_INVALID_LISTSIZE(opName_, "Length of ksize",
                                      std::to_string(static_cast<uint64_t>(ksize->GetSize())).c_str(), "4");
        return GRAPH_FAILED;
    }
    auto ksizeData = static_cast<const int64_t*>(ksize->GetData());
    OP_CHECK_IF(ksizeData[0] != 1, OP_LOGE(opName_, "ksize[0] must be 1"), return GRAPH_FAILED);
    size_t cDim = (hDim == 1) ? 3 : 1;  // NHWC: C=3, NCHW: C=1
    OP_CHECK_IF(ksizeData[cDim] != 1, OP_LOGE(opName_, "ksize[C_dim] must be 1"), return GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static int64_t SameUpdateDim(const int64_t ksize, const int64_t strides, int64_t dimSize)
{
    if (dimSize == UNKNOWN_DIM_VALUE_) {
        return UNKNOWN_DIM_VALUE_;
    }
    return (strides == 0) ? (dimSize - ksize + 1) : ((dimSize - ksize + strides) / strides);
}

static ge::graphStatus InferShapePaddingValid(gert::InferShapeContext* context, size_t hDim, size_t wDim)
{
    const char* opName_ = "MaxPoolExt2V2";
    auto inShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inShape);
    auto outShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outShape);
    *outShape = *inShape;

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    auto ksize = attrs->GetAttrPointer<gert::ContinuousVector>(EXT2_INDEX_KSIZE);
    OP_CHECK_NULL_WITH_CONTEXT(context, ksize);
    if (static_cast<uint64_t>(ksize->GetSize()) != SHAPE_NHWC_SIZE) {
        OP_LOGE_FOR_INVALID_LISTSIZE(opName_, "Length of ksize",
                                      std::to_string(static_cast<uint64_t>(ksize->GetSize())).c_str(), "4");
        return GRAPH_FAILED;
    }
    auto ksizeData = static_cast<const int64_t*>(ksize->GetData());
    int64_t hksizeData = ksizeData[hDim];
    int64_t wksizeData = ksizeData[wDim];

    auto strides = attrs->GetAttrPointer<gert::ContinuousVector>(EXT2_INDEX_STRIDES);
    OP_CHECK_NULL_WITH_CONTEXT(context, strides);
    if (static_cast<uint64_t>(strides->GetSize()) != SHAPE_NHWC_SIZE) {
        OP_LOGE_FOR_INVALID_LISTSIZE(opName_, "Length of strides",
                                      std::to_string(static_cast<uint64_t>(strides->GetSize())).c_str(), "4");
        return GRAPH_FAILED;
    }
    auto stridesData = static_cast<const int64_t*>(strides->GetData());
    int64_t hstridesData = stridesData[hDim];
    int64_t wstridesData = stridesData[wDim];
    if (hstridesData <= 0 || wstridesData <= 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            opName_, "strides[h,w]", (std::to_string(hstridesData) + ", " + std::to_string(wstridesData)).c_str(),
            "strides must be greater than 0");
        return GRAPH_FAILED;
    }
    int64_t dimSize = inShape->GetDim(hDim);
    outShape->SetDim(hDim, SameUpdateDim(hksizeData, hstridesData, dimSize));
    dimSize = inShape->GetDim(wDim);
    outShape->SetDim(wDim, SameUpdateDim(wksizeData, wstridesData, dimSize));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShapePaddingSame(gert::InferShapeContext* context, size_t hDim, size_t wDim)
{
    const char* opName_ = "MaxPoolExt2V2";
    auto inShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inShape);
    auto outShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outShape);
    *outShape = *inShape;

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    auto strides = attrs->GetAttrPointer<gert::ContinuousVector>(EXT2_INDEX_STRIDES);
    OP_CHECK_NULL_WITH_CONTEXT(context, strides);
    if (static_cast<uint64_t>(strides->GetSize()) != SHAPE_NHWC_SIZE) {
        OP_LOGE_FOR_INVALID_LISTSIZE(opName_, "Length of strides",
                                      std::to_string(static_cast<uint64_t>(strides->GetSize())).c_str(), "4");
        return GRAPH_FAILED;
    }
    auto stridesData = static_cast<const int64_t*>(strides->GetData());
    int64_t hstridesData = stridesData[hDim];
    int64_t wstridesData = stridesData[wDim];
    if (hstridesData <= 0 || wstridesData <= 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            opName_, "strides[h,w]", (std::to_string(hstridesData) + ", " + std::to_string(wstridesData)).c_str(),
            "strides must be greater than 0");
        return GRAPH_FAILED;
    }
    // SAME 模式: ksize=1, 输出 = ceil(输入 / stride)
    int64_t dimSize = inShape->GetDim(hDim);
    outShape->SetDim(hDim, SameUpdateDim(1, hstridesData, dimSize));
    dimSize = inShape->GetDim(wDim);
    outShape->SetDim(wDim, SameUpdateDim(1, wstridesData, dimSize));
    return ge::GRAPH_SUCCESS;
}

static const std::vector<std::pair<std::string, InferShapePaddingFunc>> kFuncMap = {
    {"SAME", InferShapePaddingSame},
    {"VALID", InferShapePaddingValid},
};

static ge::graphStatus InferShape4MaxPoolExt2V2(gert::InferShapeContext* context)
{
    const char* opName_ = "MaxPoolExt2V2";
    auto inShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inShape);
    auto outShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outShape);
    if (Ops::Base::IsUnknownRank(*inShape)) {
        Ops::Base::SetUnknownShape(INSHAPE_DIM_NUM, *outShape);
        return ge::GRAPH_SUCCESS;
    }

    // 校验输入维度 == 4（MDE §7.5 要求 infershape + tiling 双重校验）
    OP_CHECK_IF(inShape->GetDimNum() != INSHAPE_DIM_NUM,
                OP_LOGE(opName_, "input shape dim must be 4, got %zu", inShape->GetDimNum()),
                return GRAPH_FAILED);

    // 从输入 tensor 的 origin format 确定 h_dim/w_dim
    auto srcTd = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, srcTd);
    auto inputFormat = srcTd->GetOriginFormat();
    size_t hDim = inputFormat == FORMAT_NHWC ? 1 : 2;
    size_t wDim = inputFormat == FORMAT_NHWC ? 2 : 3;

    // 校验 ksize 属性（ksize 长度==4, ksize[0]==1, ksize[C_dim]==1）
    OP_CHECK_IF(ValidateKsizeAttrs(context, hDim) != ge::GRAPH_SUCCESS,
                OP_LOGE(opName_, "ValidateKsizeAttrs error"), return GRAPH_FAILED);

    // 从 ATTR 读取 padding（ATTR index 2）
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    auto paddingMode = attrs->GetAttrPointer<char>(EXT2_INDEX_PADDING);
    OP_CHECK_NULL_WITH_CONTEXT(context, paddingMode);
    auto it = std::find_if(kFuncMap.begin(), kFuncMap.end(),
                           [&paddingMode](const std::pair<std::string, InferShapePaddingFunc>& item) -> bool {
                               return item.first == paddingMode;
                           });
    if (it == kFuncMap.end()) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName_, "padding", paddingMode, "must in (VALID, SAME)");
        return GRAPH_FAILED;
    }

    return it->second(context, hDim, wDim);
}

static ge::graphStatus InferDtype4MaxPoolExt2V2(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "MaxPoolExt2V2InferDtype enter");
    auto inputDtype = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDtype);
    OP_LOGD(context->GetNodeName(), "MaxPoolExt2V2InferDtype end");
    return GRAPH_SUCCESS;
}

// 无 InputsDataDependency（ksize/strides 是 ATTR，不是 INPUT tensor）
IMPL_OP_INFERSHAPE(MaxPoolExt2V2)
    .InferShape(InferShape4MaxPoolExt2V2)
    .InferDataType(InferDtype4MaxPoolExt2V2);
} // namespace ops
