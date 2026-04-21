/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */


 #include "register/op_impl_registry.h"
 #include "exe_graph/runtime/infer_shape_context.h"
 #include "log/log.h"
 
 using namespace ge;
 
 namespace ops {
 // 输入索引
 static constexpr int64_t IN_IDX_VAR = 0;
 
 // 输出索引
 static constexpr int64_t OUT_IDX_VAR = 0;
 static constexpr int64_t OUT_IDX_M = 1;
 static constexpr int64_t OUT_IDX_V = 2;
 
 static ge::graphStatus InferShapeApplyAdamW(gert::InferShapeContext* context)
 {
     OP_LOGD(context->GetNodeName(), "Begin to do InferShapeApplyAdamW");
 
     // 获取输入 var 的 shape
     const gert::Shape* varShape = context->GetInputShape(IN_IDX_VAR);
     OP_CHECK_NULL_WITH_CONTEXT(context, varShape);
 
     // 获取三个输出的 shape 指针
     gert::Shape* varOutShape = context->GetOutputShape(OUT_IDX_VAR);
     gert::Shape* mOutShape = context->GetOutputShape(OUT_IDX_M);
     gert::Shape* vOutShape = context->GetOutputShape(OUT_IDX_V);
 
     // 填充输出shape大小：三个输出都和输入 var 完全一致
     if (varOutShape != nullptr) {
         *varOutShape = *varShape;
     }
     if (mOutShape != nullptr) {
         *mOutShape = *varShape;
     }
     if (vOutShape != nullptr) {
         *vOutShape = *varShape;
     }
 
     OP_LOGD(context->GetNodeName(), "End to do InferShapeApplyAdamW");
     return GRAPH_SUCCESS;
 }
 
 IMPL_OP_INFERSHAPE(ApplyAdamW).InferShape(InferShapeApplyAdamW);
 } // namespace ops