/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "nn_onnx_plugin_util.h"

namespace domi {
static const int32_t DTYPE_INT8 = 2;

static Status ParseParamsNpuGroupQuant(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        const auto& node = op_src;

        ge::DataType attrDstType = ge::DT_INT8;
        for (const auto& attr : GetOnnxAttributes(node)) {
            if (attr.value("name", std::string{}) == "dst_type") {
                int32_t iDstType = attr.value("i", int64_t{0});
                if (iDstType != DTYPE_INT8) {
                    OP_LOGE(GetOpName(op_dest).c_str(), "attr dst_type only support 2(int8)");
                    return FAILED;
                }
                attrDstType = static_cast<ge::DataType>(iDstType);
            }
        }
        op_dest.SetAttr("dst_type", attrDstType);

        return SUCCESS;

    } catch (const nlohmann::json::exception& error) {
        OP_LOGE(GetOpName(op_src).c_str(), "ONNX JSON parse error: %s", error.what());
        return FAILED;
    } catch (const std::exception& error) {
        OP_LOGE(GetOpName(op_src).c_str(), "ONNX attribute error: %s", error.what());
        return FAILED;
    } catch (...) {
        OP_LOGE(GetOpName(op_src).c_str(), "Unexpected ONNX attribute parsing error.");
        return FAILED;
    }
}

// register GroupQuant op info to GE
REGISTER_CUSTOM_OP("GroupQuant")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("npu::1::NPUGroupQuant"), ge::AscendString("ai.onnx::8::NPUGroupQuant"),
                   ge::AscendString("ai.onnx::9::NPUGroupQuant"), ge::AscendString("ai.onnx::10::NPUGroupQuant"),
                   ge::AscendString("ai.onnx::11::NPUGroupQuant"), ge::AscendString("ai.onnx::12::NPUGroupQuant"),
                   ge::AscendString("ai.onnx::13::NPUGroupQuant"), ge::AscendString("ai.onnx::14::NPUGroupQuant"),
                   ge::AscendString("ai.onnx::15::NPUGroupQuant"), ge::AscendString("ai.onnx::16::NPUGroupQuant"),
                   ge::AscendString("ai.onnx::17::NPUGroupQuant"), ge::AscendString("ai.onnx::18::NPUGroupQuant")})
    .ParseParamsByOperatorFn(ParseParamsNpuGroupQuant)
    .ImplyType(ImplyType::TVM);
} // namespace domi
