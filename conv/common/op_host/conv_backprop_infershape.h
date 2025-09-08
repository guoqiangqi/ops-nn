/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file conv_backprop_infershape.h
 * \brief
 */

#ifndef OPS_CONV_BACKPROP_INFERSHAPE_H_
#define OPS_CONV_BACKPROP_INFERSHAPE_H_

#include <graph/utils/type_utils.h>
#include <exe_graph/runtime/infer_shape_context.h>
#include <log/log.h>
#include <register/op_impl_registry.h>
#include "error_util.h"
#include "common/op_host/log_util.h"

namespace Ops {
namespace NN {
namespace Conv {
    ge::graphStatus InferShapeForConvBackprop(
        gert::InferShapeContext* context, size_t const_tensor_idx, const char* const_tensor_name, size_t dim_num);
    // Conv2DBackpropFilterV2 和 Conv2DBackpropFilterV3 共用
    ge::graphStatus InferShapeForConv2DBackpropFilter(gert::InferShapeContext* context);
    // Conv2DBackpropFilterV2 和 Conv2DBackpropFilterV3 共用
    ge::graphStatus InferDataTypeForConv2DBackpropFilter(gert::InferDataTypeContext* context);
    // Conv2DBackpropInputV2 和 Conv3DBackpropInputV2 共用
    ge::graphStatus InferDataTypeForConvBackpropInputV2(gert::InferDataTypeContext* context);
    // Conv2DTransposeV2 和 Conv3DTransposeV2 共用
    bool CheckOutputAllZero(const gert::Shape* shape);
    // Conv2DTransposeV2 和 Conv3DTransposeV2 共用
    ge::graphStatus InferDataTypeForConvTransposeV2(gert::InferDataTypeContext* context);
    ge::graphStatus InferShapeForConvBackpropExtend3D(
        gert::InferShapeContext* context, size_t const_tensor_idx, const char* const_tensor_name);
    ge::graphStatus SetOutputShapeDim(gert::InferShapeContext* context, const gert::Tensor* const_tensor, gert::Shape* y_shape);
    int32_t GetConvBackpropIndex(ge::Format format); 

}  // namespace Conv
}  // namespace NN
}  // namespace Ops

#endif // OPS_CONV_BACKPROP_INFERSHAPE_H_