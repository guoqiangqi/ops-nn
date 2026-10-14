/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License in the root of the software repository for the full text of the License.
 */

#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"

namespace domi {

static Status ParseParamsNpuSoftmaxCrossEntropyWithLogits(const ge::Operator& op_src, ge::Operator& op_dest)
{
    // 迁移前实现不读取任何 onnx 属性、不写任何属性，恒返回 SUCCESS，语义保持不变
    return SUCCESS;
}

// register op info to GE
REGISTER_CUSTOM_OP("SoftmaxCrossEntropyWithLogits")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("npu::1::NPUSoftmaxCrossEntropyWithLogits"),
                   ge::AscendString("ai.onnx::11::NPUSoftmaxCrossEntropyWithLogits"),
                   ge::AscendString("ai.onnx::12::NPUSoftmaxCrossEntropyWithLogits"),
                   ge::AscendString("ai.onnx::13::NPUSoftmaxCrossEntropyWithLogits"),
                   ge::AscendString("ai.onnx::14::NPUSoftmaxCrossEntropyWithLogits"),
                   ge::AscendString("ai.onnx::15::NPUSoftmaxCrossEntropyWithLogits"),
                   ge::AscendString("ai.onnx::16::NPUSoftmaxCrossEntropyWithLogits"),
                   ge::AscendString("ai.onnx::17::NPUSoftmaxCrossEntropyWithLogits"),
                   ge::AscendString("ai.onnx::18::NPUSoftmaxCrossEntropyWithLogits")})
    .ParseParamsByOperatorFn(ParseParamsNpuSoftmaxCrossEntropyWithLogits)
    .ImplyType(ImplyType::TVM);
} // namespace domi