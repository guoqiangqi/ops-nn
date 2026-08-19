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
 * \file conv_common_infer.cpp
 * \brief
 */
#include "conv_common_cube_util.h"
#include "util/shape_util.h"
#include "error_util.h"
#include "graph/utils/type_utils.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "register/op_impl_registry.h"
#include "log/log.h"

namespace Ops {
namespace NN {
namespace Conv {
constexpr size_t X_IDX_CONV = 0;
constexpr size_t Y0_IDX_EXTEND_CONV = 0;
constexpr size_t Y1_IDX_EXTEND_CONV = 1;
constexpr size_t DTYPE0_IDX_EXTEND_CONV = 12;
constexpr size_t DTYPE1_IDX_EXTEND_CONV = 13;

static ge::graphStatus InferDataTypeExtendConv2D(gert::InferDataTypeContext* context)
{
    OP_CHECK(context == nullptr, CUBE_INNER_ERR_REPORT("ConvolutionV2", "context is null."), return ge::GRAPH_FAILED);
    OP_LOGI(context->GetNodeName(), "InferDataTypeExtendConv2D run begin. ");

    const auto attrs = context->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* dtype0Num = attrs->GetAttrPointer<int64_t>(DTYPE0_IDX_EXTEND_CONV);
    const int64_t* dtype1Num = attrs->GetAttrPointer<int64_t>(DTYPE1_IDX_EXTEND_CONV);
    auto xDtype = context->GetInputDataType(X_IDX_CONV);
    bool dtype0ValidFlag = (dtype0Num != nullptr) && (*dtype0Num != static_cast<int64_t>(-1));
    bool dtype1ValidFlag = (dtype1Num != nullptr) && (*dtype1Num != static_cast<int64_t>(-1));

    if (dtype0ValidFlag) {
        ge::DataType out0Dtype = static_cast<ge::DataType>(*dtype0Num);
        context->SetOutputDataType(Y0_IDX_EXTEND_CONV, out0Dtype);
    } else {
        if (xDtype == ge::DT_UNDEFINED) {
            std::string reason = "when the dtype0 attribute is -1, the dtype of x cannot be " +
                                 Ops::Base::ToString(ge::DT_UNDEFINED);
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), "x", Ops::Base::ToString(xDtype).c_str(),
                                                  reason.c_str());
            return ge::GRAPH_FAILED;
        }
        context->SetOutputDataType(Y0_IDX_EXTEND_CONV, xDtype);
    }
    OP_LOGD(context->GetNodeName(), "Set y0 dtype: %s success.",
            ge::TypeUtils::DataTypeToSerialString(context->GetOutputDataType(Y0_IDX_EXTEND_CONV)).c_str());

    if (dtype1ValidFlag) {
        ge::DataType out1Dtype = static_cast<ge::DataType>(*dtype1Num);
        context->SetOutputDataType(Y1_IDX_EXTEND_CONV, out1Dtype);
    } else {
        if (xDtype == ge::DT_UNDEFINED) {
            std::string reason = "when the dtype1 attribute is -1, the dtype of x cannot be " +
                                 Ops::Base::ToString(ge::DT_UNDEFINED);
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), "x", Ops::Base::ToString(xDtype).c_str(),
                                                  reason.c_str());
            return ge::GRAPH_FAILED;
        }
        context->SetOutputDataType(Y1_IDX_EXTEND_CONV, xDtype);
    }

    OP_LOGD(context->GetNodeName(), "Set y1 dtype: %s success.",
            ge::TypeUtils::DataTypeToSerialString(context->GetOutputDataType(Y1_IDX_EXTEND_CONV)).c_str());
    OP_LOGI(context->GetNodeName(), "InferDataTypeExtendConv2D run success. ");
    return ge::GRAPH_SUCCESS;
}
} // namespace Conv

IMPL_OP(ExtendConv2D).InferDataType(Ops::NN::Conv::InferDataTypeExtendConv2D);
} // namespace NN
} // namespace Ops
