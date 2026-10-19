/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "nlohmann/json.hpp"

namespace domi {
using json = nlohmann::json;

static constexpr int ONNX_ATTR_INT = 2;

static const int dtype_int8 = 2;
static const int dtype_int32 = 3;

static Status ParseParamsNpuQuantize(const ge::Operator& opSrc, ge::Operator& opDest)
{
    ge::AscendString attrs_string;
    if (opSrc.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (json& attr : attrs["attribute"]) {
                    std::string attr_name = attr.value("name", "");
                    // 迁移前无默认值：属性命中即写，同名重复后写覆盖
                    if (attr_name == "axis" && attr.value("type", 0) == ONNX_ATTR_INT) {
                        int axis = static_cast<int>(attr.contains("i") ? attr["i"].get<int64_t>() : 0);
                        opDest.SetAttr("axis", axis);
                    } else if (attr_name == "dtype" && attr.value("type", 0) == ONNX_ATTR_INT) {
                        int dtype = static_cast<int>(attr.contains("i") ? attr["i"].get<int64_t>() : 0);
                        if (dtype == dtype_int8) {
                            opDest.SetAttr("dtype", "torch.qint8");
                        } else if (dtype == dtype_int32) {
                            opDest.SetAttr("dtype", "torch.qint32");
                        } else {
                            opDest.SetAttr("dtype", "torch.quint8");
                        }
                    }
                }
            }
        } catch (const nlohmann::json::exception& e) {
            OP_LOGE(GetOpName(opDest).c_str(), "JSON parse error: %s", e.what());
            return FAILED;
        } catch (...) {
            OP_LOGE(GetOpName(opDest).c_str(), "get unknown exception, please check compile info json.");
            return FAILED;
        }
    }

    return SUCCESS;
}

REGISTER_CUSTOM_OP("Quantize")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("npu::1::NPUQuantize"), ge::AscendString("ai.onnx::11::NPUQuantize"),
                   ge::AscendString("ai.onnx::12::NPUQuantize"), ge::AscendString("ai.onnx::13::NPUQuantize"),
                   ge::AscendString("ai.onnx::14::NPUQuantize"), ge::AscendString("ai.onnx::15::NPUQuantize"),
                   ge::AscendString("ai.onnx::16::NPUQuantize"), ge::AscendString("ai.onnx::17::NPUQuantize"),
                   ge::AscendString("ai.onnx::18::NPUQuantize")})
    .ParseParamsByOperatorFn(ParseParamsNpuQuantize)
    .ImplyType(ImplyType::TVM);
} // namespace domi
