/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file celu_v2_onnx_plugin.cpp
 * \brief ONNX Celu (ai.onnx::8..18::Celu) -> GE CeluV2 plugin.
 *
 * Mirrors the canndev baseline plugin registration (namespace domi,
 * REGISTER_CUSTOM_OP + FrameworkType(ONNX) + OriginOpType(ai.onnx::N::Celu) +
 * ParseParamsFn + ImplyType::TVM), but registers the GE operator name CeluV2
 * instead of the legacy v1 name "Celu" and only maps the single attribute the
 * CeluV2 proto declares (alpha). The legacy baseline copy also wrote alpha1 /
 * alpha2, which are v1-proto attributes and are not attributes of CeluV2.
 */

#include "onnx_common.h"

namespace domi {
using NodeProto = ge::onnx::NodeProto;

static Status ParseParamsCeluV2(const Message* op_src, ge::Operator& op_dest)
{
    const NodeProto* node = dynamic_cast<const NodeProto*>(op_src);
    if (node == nullptr) {
        OP_LOGE(GetOpName(op_dest).c_str(), "Dynamic cast op_src to NodeProto failed.");
        return FAILED;
    }

    float alpha_value = 1.0;
    op_dest.SetAttr("alpha", alpha_value);
    for (const auto& attr : node->attribute()) {
        if (attr.name() == "alpha" && attr.type() == ge::onnx::AttributeProto::FLOAT) {
            alpha_value = attr.f();
            op_dest.SetAttr("alpha", alpha_value);
        }
    }
    return SUCCESS;
}

// register CeluV2 op info to GE from ONNX Celu
REGISTER_CUSTOM_OP("CeluV2")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::Celu"), ge::AscendString("ai.onnx::9::Celu"),
                   ge::AscendString("ai.onnx::10::Celu"), ge::AscendString("ai.onnx::11::Celu"),
                   ge::AscendString("ai.onnx::12::Celu"), ge::AscendString("ai.onnx::13::Celu"),
                   ge::AscendString("ai.onnx::14::Celu"), ge::AscendString("ai.onnx::15::Celu"),
                   ge::AscendString("ai.onnx::16::Celu"), ge::AscendString("ai.onnx::17::Celu"),
                   ge::AscendString("ai.onnx::18::Celu")})
    .ParseParamsFn(ParseParamsCeluV2)
    .ImplyType(ImplyType::TVM);
} // namespace domi
