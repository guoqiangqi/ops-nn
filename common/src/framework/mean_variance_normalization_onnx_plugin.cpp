/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mean_variance_normalization_plugin.cpp
 * \brief
 */
#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "nlohmann/json.hpp"

namespace domi {
using json = nlohmann::json;
const int kTypeInts = 7;
static const int OUTPUT_SIZE = 1;
struct MeanVarianceNormalizationAttr {
    std::vector<int> v_axes = {};
    std::vector<int> DefaultAxes = {0, 2, 3};

    bool set_axes_flag = false;
};

static Status UpdateAttrFromOnnx(const json& attr_array, MeanVarianceNormalizationAttr& node_attr)
{
    for (const json& attr : attr_array) {
        if (attr.value("name", "") == "axes" && attr.value("type", 0) == kTypeInts) {
            node_attr.set_axes_flag = true;
            const std::vector<int64_t> ints = attr.value("ints", std::vector<int64_t>{});
            for (const int64_t v : ints) {
                node_attr.v_axes.push_back(static_cast<int>(v));
            }
        }
    }
    return SUCCESS;
}

static Status SetAttrToDesc(ge::Operator& op_dest, MeanVarianceNormalizationAttr& node_attr)
{
    if (node_attr.set_axes_flag) {
        op_dest.SetAttr("axes", node_attr.v_axes);
    } else {
        OP_LOGD(GetOpName(op_dest).c_str(), "onnx MeanVarianceNormalization op has no axes attr, set it to [0, 2, 3].");
        op_dest.SetAttr("axes", node_attr.DefaultAxes);
    }

    return SUCCESS;
}

static Status ParseParamsMeanVarianceNormalization(const ge::Operator& op_src, ge::Operator& op_dest)
{
    int op_output_size = GetOnnxNodeOutputSize(op_src);
    if (op_output_size == 0) {
        // "output" 列表属性未挂载（本地/UT 场景以 DynamicOutputRegister 模拟）时，退化为动态输出个数
        op_output_size = static_cast<int>(op_src.GetOutputsSize());
    }
    if (op_output_size != OUTPUT_SIZE) {
        OP_LOGE(GetOpName(op_dest).c_str(), "The output of Indices is not support, transforming failed.");
        return FAILED;
    }
    MeanVarianceNormalizationAttr node_attr;
    try {
        json attr_array = json::array();
        ge::AscendString attrs_string;
        if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                attr_array = attrs["attribute"];
            }
        }
        if (UpdateAttrFromOnnx(attr_array, node_attr) != SUCCESS) {
            return FAILED;
        }
    } catch (const nlohmann::json::exception& e) {
        OP_LOGE(GetOpName(op_dest).c_str(), "JSON parse error: %s", e.what());
        return FAILED;
    } catch (...) {
        OP_LOGE(GetOpName(op_dest).c_str(), "get unknown exception, please check compile info json.");
        return FAILED;
    }

    if (SetAttrToDesc(op_dest, node_attr) != SUCCESS) {
        return FAILED;
    }

    return SUCCESS;
}

REGISTER_CUSTOM_OP("MVNV2")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::9::MeanVarianceNormalization"),
                   ge::AscendString("ai.onnx::10::MeanVarianceNormalization"),
                   ge::AscendString("ai.onnx::11::MeanVarianceNormalization"),
                   ge::AscendString("ai.onnx::12::MeanVarianceNormalization"),
                   ge::AscendString("ai.onnx::13::MeanVarianceNormalization"),
                   ge::AscendString("ai.onnx::14::MeanVarianceNormalization"),
                   ge::AscendString("ai.onnx::15::MeanVarianceNormalization"),
                   ge::AscendString("ai.onnx::16::MeanVarianceNormalization"),
                   ge::AscendString("ai.onnx::17::MeanVarianceNormalization"),
                   ge::AscendString("ai.onnx::18::MeanVarianceNormalization")})
    .ParseParamsByOperatorFn(ParseParamsMeanVarianceNormalization)
    .ImplyType(ImplyType::TVM);
} // namespace domi
