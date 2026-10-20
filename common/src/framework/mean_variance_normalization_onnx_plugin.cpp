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
 * \file mean_variance_normalization_plugin.cpp
 * \brief
 */
#include "graph/operator.h"
#include "nn_plugin_json.h"
#include "register/register.h"

namespace domi {
static const int OUTPUT_SIZE = 1;
struct MeanVarianceNormalizationAttr {
    std::vector<int> v_axes = {};
    std::vector<int> DefaultAxes = {0, 2, 3};

    bool set_axes_flag = false;
};

static Status UpdateAttrFromOnnx(const ge::Operator& op_src, MeanVarianceNormalizationAttr& node_attr)
{
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.is_object() && attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (json& attr : attrs["attribute"]) {
                    if (!attr.is_object()) {
                        continue;
                    }
                    if (attr.value("name", "") == "axes" && attr.value("type", 0) == 7) {
                        node_attr.set_axes_flag = true;
                        const json ints_arr = (attr.contains("ints") && attr["ints"].is_array()) ? attr["ints"] :
                                                                                                   json::array();
                        for (const auto& v : ints_arr) {
                            node_attr.v_axes.push_back(v.get<int64_t>());
                        }
                    }
                }
            }
        } catch (const nlohmann::json::exception& e) {
            OP_LOGE("MVN", "JSON parse error: %s", e.what());
            return FAILED;
        } catch (...) {
            OP_LOGE("MVN", "get unknown exception, please check attribute json.");
            return FAILED;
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
    if (op_output_size != OUTPUT_SIZE) {
        OP_LOGE(GetOpName(op_dest).c_str(), "The output of Indices is not support, transforming failed.");
        return FAILED;
    }
    MeanVarianceNormalizationAttr node_attr;
    if (UpdateAttrFromOnnx(op_src, node_attr) != SUCCESS) {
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
