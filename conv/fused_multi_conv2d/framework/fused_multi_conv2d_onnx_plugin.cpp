/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// ONNX lists retain two instances per convolution layer. Private calibration is
// forwarded to GE without exposing it in the public OpDef or generated ACLNN API.
#include <algorithm>
#include <limits>
#include <string>
#include <vector>
#include "../op_host/fused_multi_conv2d_attrs.h"
#include "graph/operator.h"
#include "onnx_common.h"
#include "plugin_util.h"
#include "register/register.h"

namespace domi {
using NodeProto = ge::onnx::NodeProto;
static Status ParseParamsFusedMultiConv2d(const Message* op_src, ge::Operator& op_dst)
{
    const auto* node = dynamic_cast<const NodeProto*>(op_src);
    if (node == nullptr) { return FAILED; }
    using namespace FusedMultiConv2dAttrs;
    op_dst.SetAttr("dtype", int64_t{-1});
    op_dst.SetAttr("strides", std::vector<int64_t>{1,1,1,1});
    op_dst.SetAttr("pads", std::vector<int64_t>(8, 0));
    op_dst.SetAttr("dilations", std::vector<int64_t>(8, 1));
    op_dst.SetAttr("groups", std::vector<int64_t>{1,1});
    op_dst.SetAttr("data_format", std::vector<int64_t>{0,0});
    op_dst.SetAttr("offset_x", std::vector<int64_t>{0,0});
    op_dst.SetAttr("round_mode", std::vector<int64_t>{0,0});
    op_dst.SetAttr("pad_mode", std::vector<int64_t>{0,0});
    op_dst.SetAttr("enable_hf32", std::vector<bool>{false,false});
    op_dst.SetAttr("enable_relu", std::vector<int64_t>{1,1});
    op_dst.SetAttr(FIXED_SHIFT_ATTR, std::vector<int64_t>{DEFAULT_FIXED_SHIFT, DEFAULT_FIXED_SHIFT});
    std::vector<std::string> seen;
    bool hasBiasMask = false;
    for (const auto& attr : node->attribute()) {
        const std::string name = attr.name();
        if (std::find(seen.begin(), seen.end(), name) != seen.end()) {
            OP_LOGE(GetOpName(op_dst).c_str(), "duplicate attribute %s", name.c_str());
            return FAILED;
        }
        seen.push_back(name);
        if (name == "dtype") {
            if (attr.type() != ge::onnx::AttributeProto::INT ||
                (attr.i() != -1 && attr.i() != ge::DT_FLOAT16 && attr.i() != ge::DT_INT8)) {
                OP_LOGE(GetOpName(op_dst).c_str(), "dtype must be -1, DT_FLOAT16 or DT_INT8");
                return FAILED;
            }
            op_dst.SetAttr("dtype", attr.i());
        } else if (name == "bias_mask" || name == "enable_hf32") {
            if (attr.type() != ge::onnx::AttributeProto::INTS || attr.ints_size() != 2) {
                OP_LOGE(GetOpName(op_dst).c_str(), "%s requires two boolean entries encoded as ONNX INTS", name.c_str());
                return FAILED;
            }
            std::vector<bool> values;
            for (auto value : attr.ints()) {
                if ((value != 0 && value != 1) || (name == "enable_hf32" && value != 0)) {
                    OP_LOGE(GetOpName(op_dst).c_str(), "%s has an unsupported boolean value", name.c_str());
                    return FAILED;
                }
                values.push_back(value != 0);
            }
            hasBiasMask |= name == "bias_mask";
            op_dst.SetAttr(name.c_str(), values);
        } else {
            const size_t enumIndex = MappedEnumAttrIndex(name.c_str());
            const bool isMappedEnum = enumIndex != PUBLIC_ATTR_COUNT;
            const size_t count = name == "strides" ? 4 :
                ((name == "pads" || name == "dilations") ? 8 :
                 ((name == "groups" || name == "offset_x" || name == "enable_relu" || name == FIXED_SHIFT_ATTR || isMappedEnum) ? 2 : 0));
            if (count == 0 || attr.type() != ge::onnx::AttributeProto::INTS ||
                attr.ints_size() != static_cast<int>(count)) {
                OP_LOGE(GetOpName(op_dst).c_str(), "unknown attribute or invalid list type/length: %s", name.c_str());
                return FAILED;
            }
            std::vector<int64_t> values(attr.ints().begin(), attr.ints().end());
            if (isMappedEnum) {
                for (size_t i = 0; i < values.size(); ++i) {
                    if (values[i] != 0) {
                        const char* mapped = MappedEnumValueName(enumIndex, values[i]);
                        OP_LOGE(GetOpName(op_dst).c_str(),
                                "%s[%zu]=%ld (%s) is %s; only 0 (%s) is supported",
                                name.c_str(), i, values[i], mapped == nullptr ? "unknown" : mapped,
                                mapped == nullptr ? "an invalid enum code" : "not implemented",
                                MappedEnumValueName(enumIndex, 0));
                        return FAILED;
                    }
                }
            }
            for (auto value : values) {
                bool valid = true;
                if (name == "strides") { valid = value > 0 && value <= std::numeric_limits<int>::max(); }
                if (name == "pads") { valid = value >= 0 && value <= std::numeric_limits<int>::max(); }
                if (name == "dilations" || name == "groups") { valid = value == 1; }
                if (name == "offset_x") { valid = value == 0; }
                if (name == "enable_relu") { valid = value == 0 || value == 1; }
                if (name == FIXED_SHIFT_ATTR) { valid = value >= 0 && value <= 58; }
                if (!valid) {
                    OP_LOGE(GetOpName(op_dst).c_str(), "%s contains an unsupported value", name.c_str());
                    return FAILED;
                }
            }
            if (name == "strides" || name == "pads") {
                for (size_t i = 0; i < count; i += 2) {
                    if (values[i] != values[i + 1]) {
                        OP_LOGE(GetOpName(op_dst).c_str(), "%s requires equal values within each axis pair", name.c_str());
                        return FAILED;
                    }
                }
            }
            op_dst.SetAttr(name.c_str(), values);
        }
    }
    if (!hasBiasMask) {
        OP_LOGE(GetOpName(op_dst).c_str(), "bias_mask is required");
        return FAILED;
    }
    if (node->input_size() != 9) {
        OP_LOGE(GetOpName(op_dst).c_str(), "expected x and two instances of each of four lists (9 inputs)");
        return FAILED;
    }
    op_dst.DynamicInputRegisterByIndex("filters", 2, 1);
    op_dst.DynamicInputRegisterByIndex("bias", 2, 3);
    op_dst.DynamicInputRegisterByIndex("scale", 2, 5);
    op_dst.DynamicInputRegisterByIndex("relu_weight", 2, 7);
    return SUCCESS;
}

REGISTER_CUSTOM_OP("FusedMultiConv2d")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::9::FusedMultiConv2d"), ge::AscendString("ai.onnx::10::FusedMultiConv2d"),
                   ge::AscendString("ai.onnx::11::FusedMultiConv2d"), ge::AscendString("ai.onnx::12::FusedMultiConv2d"),
                   ge::AscendString("ai.onnx::13::FusedMultiConv2d"), ge::AscendString("ai.onnx::14::FusedMultiConv2d"),
                   ge::AscendString("ai.onnx::15::FusedMultiConv2d"), ge::AscendString("ai.onnx::16::FusedMultiConv2d"),
                   ge::AscendString("ai.onnx::17::FusedMultiConv2d"), ge::AscendString("ai.onnx::18::FusedMultiConv2d"),
                   ge::AscendString("ai.onnx::19::FusedMultiConv2d"), ge::AscendString("ai.onnx::20::FusedMultiConv2d"),
                   ge::AscendString("ai.onnx::21::FusedMultiConv2d"), ge::AscendString("ai.onnx::22::FusedMultiConv2d")})
    .ParseParamsFn(ParseParamsFusedMultiConv2d)
    .ImplyType(ImplyType::TVM);
}  // namespace domi
