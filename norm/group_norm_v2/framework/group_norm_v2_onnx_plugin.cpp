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
 * \file group_norm_v2_onnx_plugin.cpp
 * \brief
 */
#include "onnx_common.h"

namespace domi {
static Status ParseParamsGroupNormV2(const Message* op_src, ge::Operator& op_dest)
{
    const ge::onnx::NodeProto* node = dynamic_cast<const ge::onnx::NodeProto*>(op_src);
    if (node == nullptr) {
        OP_LOGE(GetOpName(op_dest).c_str(), "Dynamic cast op_src to NodeProto failed.");
        return FAILED;
    }

    int64_t num_groups = 1;
    float epsilon = 0.00001;
    for (const auto& attr : node->attribute()) {
        if ((attr.name() == "num_groups" || attr.name() == "group") &&
            attr.type() == ge::onnx::AttributeProto::INT) {
            num_groups = attr.i();
        } else if ((attr.name() == "epsilon" || attr.name() == "eps") &&
                   attr.type() == ge::onnx::AttributeProto::FLOAT) {
            epsilon = attr.f();
        }
    }
    op_dest.SetAttr("num_groups", static_cast<int32_t>(num_groups));
    op_dest.SetAttr("eps", epsilon);
    op_dest.SetAttr("data_format", "NHWC");
    op_dest.SetAttr("is_training", true);
    return SUCCESS;
}

// register GroupNormalization op info to GE
REGISTER_CUSTOM_OP("GroupNormV2")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::18::GroupNormalization"),
                   ge::AscendString("ai.onnx::19::GroupNormalization"),
                   ge::AscendString("ai.onnx::20::GroupNormalization"),
                   ge::AscendString("ai.onnx::21::GroupNormalization"),
                   ge::AscendString("ai.onnx::22::GroupNormalization"),
                   ge::AscendString("ai.onnx::23::GroupNormalization"),
                   ge::AscendString("npu::1::NPUGroupNormV2")})
    .ParseParamsFn(ParseParamsGroupNormV2)
    .ImplyType(ImplyType::TVM);
} // namespace domi
