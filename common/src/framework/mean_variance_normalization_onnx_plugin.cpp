/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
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
#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "nlohmann/json.hpp"
#include "nn_onnx_plugin_util.h"

namespace domi {
using json = nlohmann::json;
static const int OUTPUT_SIZE = 1;
static const int32_t ATTR_TYPE_INTS = 7;

struct MeanVarianceNormalizationAttr {
    std::vector<int> v_axes = {};
    std::vector<int> DefaultAxes = {0, 2, 3};

    bool set_axes_flag = false;
};

static Status UpdateAttrFromOnnx(const json& attrs, MeanVarianceNormalizationAttr& node_attr)
{
    if (!attrs.contains("attribute") || !attrs["attribute"].is_array()) {
        return SUCCESS;
    }
    for (const json& attr : attrs["attribute"]) {
        std::string attr_name = attr.value("name", "");
        // 属性 type 与声明不符（非 INTS）时按缺失处理，保留默认值
        const int32_t attr_type = attr.contains("type") ? attr["type"].get<int32_t>() : 0;
        if (attr_name != "axes" || attr_type != ATTR_TYPE_INTS) {
            continue;
        }
        // GE 序列化 ints 属性时会省略空列表的 "ints" 字段，此时等价于空列表；
        // 属性命中即置位 flag，空列表也写出空向量，不落回默认值；同名属性重复出现时累计追加
        node_attr.set_axes_flag = true;
        if (attr.contains("ints") && attr["ints"].is_array()) {
            for (const json& value : attr["ints"]) {
                node_attr.v_axes.push_back(static_cast<int>(value.get<int64_t>()));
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
    if (GetOnnxOutputCount(op_src) != OUTPUT_SIZE) {
        OP_LOGE(GetOpName(op_dest).c_str(), "The output of Indices is not support, transforming failed.");
        return FAILED;
    }
    MeanVarianceNormalizationAttr node_attr;
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            const char* attrs_cstr = attrs_string.GetString();
            if (attrs_cstr == nullptr) {
                return FAILED;
            }
            json attrs = json::parse(attrs_cstr);
            if (UpdateAttrFromOnnx(attrs, node_attr) != SUCCESS) {
                return FAILED;
            }
        } catch (const nlohmann::json::exception& e) {
            OP_LOGE(GetOpName(op_dest).c_str(), "JSON parse error: %s", e.what());
            return FAILED;
        } catch (...) {
            OP_LOGE(GetOpName(op_dest).c_str(), "get unknown exception, please check compile info json.");
            return FAILED;
        }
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
