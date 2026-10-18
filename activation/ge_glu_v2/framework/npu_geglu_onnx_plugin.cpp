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
 * \file npu_ge_glu_v2_plugin.cc
 * \brief
 */
#include "ops_nn_onnx_json.h"

namespace domi {

static Status ParseParamsNpuGeglu(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        op_dest.SetAttr("dim", -1);
        op_dest.SetAttr("approximate", 1);
        return SUCCESS;
    } catch (const std::exception& e) {
        OP_LOGE(GetOpName(op_dest).c_str(), "ONNX attribute parse error: %s", e.what());
        return FAILED;
    } catch (...) {
        OP_LOGE(GetOpName(op_dest).c_str(), "Unknown ONNX attribute parse error.");
        return FAILED;
    }
}

// register npu_ge_glu_v2 op info to GE
REGISTER_CUSTOM_OP("GeGluV2")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("npu::1::NPUGeglu"), ge::AscendString("ai.onnx::11::NPUGeglu"),
                   ge::AscendString("ai.onnx::12::NPUGeglu"), ge::AscendString("ai.onnx::13::NPUGeglu"),

                   ge::AscendString("ai.onnx::14::NPUGeglu"), ge::AscendString("ai.onnx::15::NPUGeglu"),
                   ge::AscendString("ai.onnx::16::NPUGeglu"), ge::AscendString("ai.onnx::17::NPUGeglu"),

                   ge::AscendString("ai.onnx::18::NPUGeglu")})
    .ParseParamsByOperatorFn(ParseParamsNpuGeglu)
    .ImplyType(ImplyType::TVM);
} // namespace domi
