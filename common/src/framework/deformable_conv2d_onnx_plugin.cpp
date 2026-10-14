/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ops_nn_onnx_util.h"
#include "op_nn_proto_extend.h"

using namespace ge;
namespace domi {
static Status AppendDeformableSpatialAttr(const nlohmann::json& attr, std::vector<int>& values, bool pads)
{
    const auto ints = attr.value("ints", std::vector<int64_t>{});
    if (ints.size() != 1 && ints.size() != 2) {
        OP_LOGE("DeformableConv2D", "the %s attr shape is wrong.", attr.value("name", std::string{}).c_str());
        return FAILED;
    }
    const int first = static_cast<int>(ints[0]);
    const int last = static_cast<int>(ints.back());
    if (pads) {
        values.insert(values.end(), {first, first, last, last});
    } else {
        values.insert(values.end(), {1, 1, first, last});
    }
    return SUCCESS;
}

struct DeformableParseAttrs {
    std::vector<int> strides = {};
    std::vector<int> pads = {};
    std::vector<int> dilations = {1, 1, 1, 1};
    std::string data_format = "NHWC";
    int deformable_groups = 1;
    int groups = 0;
    bool modulated = true;
    bool set_strides = false;
    bool set_pads = false;
};

static Status ReadDeformableAttrs(const ge::Operator& op_src, DeformableParseAttrs& attrs)
{
    for (const auto& attr : GetOnnxAttributes(op_src)) {
        if (attr.value("name", std::string{}) == "strides" && attr.value("type", 0) == 7) {
            if (AppendDeformableSpatialAttr(attr, attrs.strides, false) != SUCCESS) {
                return FAILED;
            }

            attrs.set_strides = true;
        }
        if (attr.value("name", std::string{}) == "pads" && attr.value("type", 0) == 7) {
            if (AppendDeformableSpatialAttr(attr, attrs.pads, true) != SUCCESS) {
                return FAILED;
            }

            attrs.set_pads = true;
        }

        if (attr.value("name", std::string{}) == "dilations" && attr.value("type", 0) == 7) {
            attrs.dilations.clear();
            if (AppendDeformableSpatialAttr(attr, attrs.dilations, false) != SUCCESS) {
                return FAILED;
            }
        }
        if (attr.value("name", std::string{}) == "data_format" && attr.value("type", 0) == 3) {
            attrs.data_format = attr.value("s", std::string{});
        }
        if (attr.value("name", std::string{}) == "deformable_groups" && attr.value("type", 0) == 2) {
            attrs.deformable_groups = attr.value("i", int64_t{0});
        }
        if (attr.value("name", std::string{}) == "groups" && attr.value("type", 0) == 2) {
            attrs.groups = attr.value("i", int64_t{0});
        }
        if (attr.value("name", std::string{}) == "modulated" && attr.value("type", 0) == 2) {
            attrs.modulated = attr.value("i", int64_t{0});
        }
    }
    return SUCCESS;
}

static Status ParseParamsDeformableConv2D(const ge::Operator& op_src, ge::Operator& op_dest)
try {
    DeformableParseAttrs attrs;
    if (ReadDeformableAttrs(op_src, attrs) != SUCCESS) {
        return FAILED;
    }
    if (attrs.set_strides) {
        op_dest.SetAttr("strides", attrs.strides);
    } else {
        OP_LOGE("DeformableConv2D", "onnx DeformableConv2D op has no strides attr.");
    }
    if (attrs.set_pads) {
        op_dest.SetAttr("pads", attrs.pads);
    } else {
        OP_LOGE("DeformableConv2D", "onnx DeformableConv2D op has no pads attr.");
    }

    op_dest.SetAttr("dilations", attrs.dilations);
    op_dest.SetAttr("groups", attrs.groups);
    op_dest.SetAttr("data_format", attrs.data_format);
    op_dest.SetAttr("deformable_groups", attrs.deformable_groups);
    op_dest.SetAttr("modulated", attrs.modulated);

    if (ChangeFormatFromOnnx(op_dest, 0, ge::FORMAT_NCHW, true) != SUCCESS) {
        return FAILED;
    }

    if (ChangeFormatFromOnnx(op_dest, 1, ge::FORMAT_NCHW, true) != SUCCESS) {
        return FAILED;
    }

    if (ChangeFormatFromOnnx(op_dest, 2, ge::FORMAT_NCHW, true) != SUCCESS) {
        return FAILED;
    }

    if (ChangeFormatFromOnnx(op_dest, 0, ge::FORMAT_NCHW, false) != SUCCESS) {
        return FAILED;
    }
    return SUCCESS;
} catch (const std::exception& e) {
    OP_LOGE(GetOpName(op_dest).c_str(), "ONNX attribute parse error: %s", e.what());
    return FAILED;
} catch (...) {
    OP_LOGE(GetOpName(op_dest).c_str(), "Unknown ONNX attribute parse exception.");
    return FAILED;
}

REGISTER_CUSTOM_OP("DeformableConv2D")
    .FrameworkType(ONNX)
    .OriginOpType({"ai.onnx::9::DeformableConv2D", "ai.onnx::10::DeformableConv2D", "ai.onnx::11::DeformableConv2D",
                   "ai.onnx::12::DeformableConv2D", "ai.onnx::13::DeformableConv2D", "ai.onnx::14::DeformableConv2D",
                   "ai.onnx::15::DeformableConv2D", "ai.onnx::16::DeformableConv2D"})
    .ParseParamsByOperatorFn(ParseParamsDeformableConv2D)
    .ImplyType(ImplyType::TVM);
} // namespace domi
