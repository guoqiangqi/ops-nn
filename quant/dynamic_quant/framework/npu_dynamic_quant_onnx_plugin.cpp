/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"

using namespace ge;

namespace domi {

// 迁移前实现仅做 protobuf 消息对象的 dynamic_cast 判空，不读取/不解析任何属性、不写任何属性，
// 迁移后 op_src 恒为合法 ge::Operator，故恒返回 SUCCESS（attribute JSON 非法也不构成失败分支）
static Status ParseParamsNpuDynamicQuant(const ge::Operator& op_src, ge::Operator& op_dest)
{
    (void)op_src;
    (void)op_dest;
    return SUCCESS;
}

// register npu_dynamic_quant op info to GE
REGISTER_CUSTOM_OP("DynamicQuant")
    .FrameworkType(ONNX)
    .OriginOpType({
        ge::AscendString("npu::1::NPUDynamicQuant"),
        ge::AscendString("ai.onnx::11::NPUDynamicQuant"),
        ge::AscendString("ai.onnx::12::NPUDynamicQuant"),
        ge::AscendString("ai.onnx::13::NPUDynamicQuant"),
        ge::AscendString("ai.onnx::14::NPUDynamicQuant"),
        ge::AscendString("ai.onnx::15::NPUDynamicQuant"),
        ge::AscendString("ai.onnx::16::NPUDynamicQuant"),
        ge::AscendString("ai.onnx::17::NPUDynamicQuant"),
        ge::AscendString("ai.onnx::18::NPUDynamicQuant"),
    })
    .ParseParamsByOperatorFn(ParseParamsNpuDynamicQuant)
    .ImplyType(ImplyType::TVM);

// register npu_dynamic_quant op info to GE
REGISTER_CUSTOM_OP("DynamicQuantV2")
    .FrameworkType(ONNX)
    .OriginOpType({
        ge::AscendString("npu::1::NPUDynamicQuantV2"),
        ge::AscendString("ai.onnx::11::NPUDynamicQuantV2"),
        ge::AscendString("ai.onnx::12::NPUDynamicQuantV2"),
        ge::AscendString("ai.onnx::13::NPUDynamicQuantV2"),
        ge::AscendString("ai.onnx::14::NPUDynamicQuantV2"),
        ge::AscendString("ai.onnx::15::NPUDynamicQuantV2"),
        ge::AscendString("ai.onnx::16::NPUDynamicQuantV2"),
        ge::AscendString("ai.onnx::17::NPUDynamicQuantV2"),
        ge::AscendString("ai.onnx::18::NPUDynamicQuantV2"),
    })
    .ParseParamsByOperatorFn(ParseParamsNpuDynamicQuant)
    .ImplyType(ImplyType::TVM);
} // namespace domi
