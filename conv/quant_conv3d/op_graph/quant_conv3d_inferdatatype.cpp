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
constexpr size_t DTYPE_IDX_QUANT_CONV = 0;

static ge::graphStatus InferDataTypeQuantConv3D(gert::InferDataTypeContext* context)
{
    OP_CHECK(context == nullptr, CUBE_INNER_ERR_REPORT("ConvolutionV2", "context is null."), return ge::GRAPH_FAILED);
    OP_LOGI(context->GetNodeName(), "InferDataTypeQuantConv3D run begin. ");

    const auto attrs = context->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* dtypeNum = attrs->GetAttrPointer<int64_t>(DTYPE_IDX_QUANT_CONV);
    OPS_CHECK_NULL_WITH_CONTEXT(context, dtypeNum);
    ge::DataType outDtype = static_cast<ge::DataType>(*dtypeNum);
    context->SetOutputDataType(0, outDtype);
    OP_LOGD(context->GetNodeName(), "Set y dtype: %s success.",
            ge::TypeUtils::DataTypeToSerialString(outDtype).c_str());
    OP_LOGI(context->GetNodeName(), "InferDataTypeQuantConv3D run success. ");
    return ge::GRAPH_SUCCESS;
}
} // namespace Conv

IMPL_OP(QuantConv3D).InferDataType(Ops::NN::Conv::InferDataTypeQuantConv3D);
} // namespace NN
} // namespace Ops
