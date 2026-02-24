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
 * \file adaptive_avg_pool3d_infershape.cpp
 * \brief
 */

#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/shape_util.h"
#include "platform/platform_info.h"
#include <string>

using namespace ge;
using namespace std;

namespace {
constexpr size_t X_INDEX = 0;
constexpr size_t Y_INDEX = 0;
constexpr size_t OUTPUT_SIZE_INDEX = 0;

constexpr size_t X_DIMS_4 = 4;
constexpr size_t X_DIMS_5 = 5;
constexpr size_t OUTPUT_SIZE_DIMS_3 = 3;
constexpr size_t OUTPUT_SIZE_DIMS_1 = 1;
constexpr size_t OUTPUT_SIZE_DIMS_0 = 0;
} // namespace

namespace ops {
static ge::graphStatus InferShape4AdaptiveAvgPool3d(gert::InferShapeContext* context)
{
    const gert::Shape* x_shape = context->GetInputShape(X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, x_shape);
    gert::Shape* y_shape = context->GetOutputShape(Y_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, y_shape);
    auto attr_ptr = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attr_ptr);
    auto output_size_ptr = attr_ptr->GetAttrPointer<gert::ContinuousVector>(OUTPUT_SIZE_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, output_size_ptr);
    auto output_size = static_cast<const int64_t*>(output_size_ptr->GetData());

    if (Ops::Base::IsUnknownRank(*x_shape)) {
        Ops::Base::SetUnknownRank(*y_shape);
        return ge::GRAPH_SUCCESS;
    }
    size_t input_dim_num = x_shape->GetDimNum();
    size_t output_size_len = output_size_ptr->GetSize();
    OP_LOGD(context->GetNodeName(), "Begin to do AdaptiveAvgPool3dInferShape");
    fe::PlatformInfo platform_info;
    fe::OptionalInfo optional_info;
    OP_CHECK_IF(
        (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_info, optional_info) !=
         ge::GRAPH_SUCCESS),
        OP_LOGE(context->GetNodeName(), "Cannot get platform info!"), return ge::GRAPH_FAILED);
    OP_LOGD(context->GetNodeName(), "soc version is %s", platform_info.str_info.short_soc_version.c_str());
    if (platform_info.str_info.short_soc_version == "Ascend950") {
        OP_CHECK_IF(input_dim_num != X_DIMS_4 && input_dim_num != X_DIMS_5,
                OP_LOGE(context, "The dims of x must be 4 or 5, but got %zu.", input_dim_num),
                    return GRAPH_FAILED);
        OP_CHECK_IF(output_size_len != OUTPUT_SIZE_DIMS_0
                    && output_size_len != OUTPUT_SIZE_DIMS_1
                    && output_size_len != OUTPUT_SIZE_DIMS_3,
                    OP_LOGE(context, "The size of output_size must be 0, 1, or 3, but got %zu.", output_size_len),
                    return GRAPH_FAILED);
        y_shape->SetDimNum(input_dim_num);

        auto attrs = context->GetAttrs();
        OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
        
        const string *sPtr = attrs->GetAttrPointer<std::string>(1);
        OP_CHECK_NULL_WITH_CONTEXT(context, sPtr);

        const string data_format = *sPtr;

        size_t s_idx = 0; 

        if (data_format == "NCDHW") {
            // NCDHW --> 2,CDHW-->1
            s_idx = (input_dim_num == 5) ? 2 : 1;
        } else { 
            // NDHWC -> 1, DHWC-->0
            s_idx = (input_dim_num == 5) ? 1 : 0;
        }

        int64_t target_d, target_h, target_w;
        if (output_size_len == 0) {
            // 魔鬼数字
            target_d = x_shape->GetDim(s_idx);
            target_h = x_shape->GetDim(s_idx + 1);
            target_w = x_shape->GetDim(s_idx + 2);
        } else if (output_size_len == 1) {
            target_d = target_h = target_w = output_size[0];
        } else {
            target_d = output_size[0];
            target_h = output_size[1];
            target_w = output_size[2];
        }

        for (size_t i = 0; i < input_dim_num; ++i) {
            if (i == s_idx) {
                y_shape->SetDim(i, target_d);
            } else if (i == s_idx + 1) {
                y_shape->SetDim(i, target_h);
            } else if (i == s_idx + 2) {
                y_shape->SetDim(i, target_w);
            } else {
                y_shape->SetDim(i, x_shape->GetDim(i));
            }
        }
    }else {
        OP_CHECK_IF(
            input_dim_num != X_DIMS,
            OP_LOGE(context, "The dims of x not equal 5."), return GRAPH_FAILED);
        y_shape->SetDimNum(input_dim_num);
        OP_CHECK_IF(
            output_size_len != OUTPUT_SIZE_DIMS,
            OP_LOGE(context, "The size of output_size not equal 3."),
            return GRAPH_FAILED);

        y_shape->SetDim(0, x_shape->GetDim(0));
        for (size_t i = 0; i < output_size_len; ++i) {
            y_shape->SetDim(i + 1, output_size[i]);
        }
        y_shape->SetDim(output_size_len + 1, x_shape->GetDim(output_size_len + 1));
    }
    
    return GRAPH_SUCCESS;
}

static graphStatus InferDtype4AdaptiveAvgPool3d(gert::InferDataTypeContext* context)
{
    auto x_dtype = context->GetInputDataType(X_INDEX);
    context->SetOutputDataType(Y_INDEX, x_dtype);

    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AdaptiveAvgPool3d)
    .InferShape(InferShape4AdaptiveAvgPool3d)
    .InferDataType(InferDtype4AdaptiveAvgPool3d);

} // namespace ops