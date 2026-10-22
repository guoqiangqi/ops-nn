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
 * \file conv_backprop_infershape.h
 * \brief
 */

#ifndef OPS_CONV_BACKPROP_INFERSHAPE_H_
#define OPS_CONV_BACKPROP_INFERSHAPE_H_

#include <graph/utils/type_utils.h>
#include <exe_graph/runtime/infer_shape_context.h>
#include <exe_graph/runtime/infer_shape_range_context.h>
#include <log/log.h>
#include <util/shape_util.h>
#include <register/op_impl_registry.h>
#include "error_util.h"

namespace Ops {
namespace NN {
namespace Conv {
ge::graphStatus InferShapeForConvBackprop(gert::InferShapeContext* context, size_t const_tensor_idx,
                                          const char* const_tensor_name, size_t dim_num);
// input_size的const数据在编译期不可见(动态图)时补推输出C维：
// filter_index为filter输入下标(dx/dw家族为1，transpose家族为2)；
// channel_multiplier为输出C维相对filter C维的倍数(dx/dw家族为1，transpose家族为groups)
ge::graphStatus PartialInferInputShapeWhenConstInvisible(gert::InferShapeContext* context, size_t filter_index = 1,
                                                         int64_t channel_multiplier = 1);
// InferShapeRange注册：对齐1.0 InferConv2dBpInputOutShapeRange的range语义：
// N维[0,-1]，D/H/W维[1,-1]，C维=filter的C维*channel_multiplier，shape静态维保持[v,v]
ge::graphStatus InferShapeRangeForConvBackprop(gert::InferShapeRangeContext* context, size_t filter_index,
                                               int64_t channel_multiplier);
// Conv2DBackpropFilterV2 和 Conv2DBackpropFilterV3 共用
ge::graphStatus InferShapeForConv2DBackpropFilter(gert::InferShapeContext* context);
ge::graphStatus PartialInferFilterShapeWhenConstInvisible(gert::InferShapeContext* context);
// Conv2DBackpropFilterV2 和 Conv2DBackpropFilterV3 共用
ge::graphStatus InferDataTypeForConv2DBackpropFilter(gert::InferDataTypeContext* context);
// Conv2DBackpropInputV2 和 Conv3DBackpropInputV2 共用
ge::graphStatus InferDataTypeForConvBackpropInputV2(gert::InferDataTypeContext* context);
// Conv2DTransposeV2 和 Conv3DTransposeV2 共用
bool CheckOutputAllZero(const gert::Shape* shape);
bool CheckOutputAllZeroFrom2D(const gert::InferShapeContext* context, const gert::Shape* shape, int32_t d_index);
// Conv2DTransposeV2 和 Conv3DTransposeV2 共用
ge::graphStatus InferDataTypeForConvTransposeV2(gert::InferDataTypeContext* context);
ge::graphStatus InferShapeForConvBackpropExtend3D(gert::InferShapeContext* context, size_t const_tensor_idx,
                                                  const char* const_tensor_name);
ge::graphStatus SetOutputShapeDim(const gert::InferShapeContext* context, const gert::Tensor* const_tensor,
                                  gert::Shape* y_shape);
int32_t GetConvBackpropIndex(ge::Format format);

} // namespace Conv
} // namespace NN
} // namespace Ops

#endif // OPS_CONV_BACKPROP_INFERSHAPE_H_
