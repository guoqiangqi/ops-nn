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
 * \file npu_rms_norm_plugin.cc
 * \brief
 */
#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "nlohmann/json.hpp"

namespace domi {
// 迁移前实现不读取任何 protobuf attribute：仅判空后无条件向 op_dest 写 float 属性 epsilon = 1e-6 并返回 SUCCESS。
// 因此迁移后同样不解析 "attribute" JSON——模型带不带 attribute、JSON 是否合法均不改变结果，语义与迁移前一致。
static Status ParseParamsNpuRmsNorm(const ge::Operator&, ge::Operator& op_dest)
{
    float epsilon = 1e-6;
    op_dest.SetAttr("epsilon", epsilon);
    return SUCCESS;
}

// register npu_rms_norm op info to GE
REGISTER_CUSTOM_OP("RmsNorm")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("npu::1::NPURmsNorm"), ge::AscendString("ai.onnx::11::NPURmsNorm"),
                   ge::AscendString("ai.onnx::12::NPURmsNorm"), ge::AscendString("ai.onnx::13::NPURmsNorm"),
                   ge::AscendString("ai.onnx::14::NPURmsNorm"), ge::AscendString("ai.onnx::15::NPURmsNorm"),
                   ge::AscendString("ai.onnx::16::NPURmsNorm"), ge::AscendString("ai.onnx::17::NPURmsNorm"),
                   ge::AscendString("ai.onnx::18::NPURmsNorm")})
    .ParseParamsByOperatorFn(ParseParamsNpuRmsNorm)
    .ImplyType(ImplyType::TVM);
} // namespace domi
