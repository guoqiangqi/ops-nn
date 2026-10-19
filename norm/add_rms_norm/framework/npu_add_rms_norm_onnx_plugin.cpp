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
 * \file npu_add_rms_norm_plugin.cc
 * \brief
 */
#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "nlohmann/json.hpp"

namespace domi {
using json = nlohmann::json;

static Status ParseParamsNpuAddRmsNorm(const ge::Operator& op_src, ge::Operator& op_dest)
{
    // 迁移前插件不读取任何 protobuf attribute / 输入，无条件写常量 epsilon=1e-6。
    // 解耦后保持语义：不解析 "attribute" JSON，模型自带的 epsilon 属性被忽略。
    (void)op_src;
    float epsilon = 1e-6;
    op_dest.SetAttr("epsilon", epsilon);
    return SUCCESS;
}

// register npu_rms_norm op info to GE
REGISTER_CUSTOM_OP("AddRmsNorm")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("npu::1::NPUAddRmsNorm"), ge::AscendString("ai.onnx::11::NPUAddRmsNorm"),
                   ge::AscendString("ai.onnx::12::NPUAddRmsNorm"), ge::AscendString("ai.onnx::13::NPUAddRmsNorm"),
                   ge::AscendString("ai.onnx::14::NPUAddRmsNorm"), ge::AscendString("ai.onnx::15::NPUAddRmsNorm"),
                   ge::AscendString("ai.onnx::16::NPUAddRmsNorm"), ge::AscendString("ai.onnx::17::NPUAddRmsNorm"),
                   ge::AscendString("ai.onnx::18::NPUAddRmsNorm")})
    .ParseParamsByOperatorFn(ParseParamsNpuAddRmsNorm)
    .ImplyType(ImplyType::TVM);
} // namespace domi
