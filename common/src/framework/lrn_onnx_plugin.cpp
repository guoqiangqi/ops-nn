/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ops_nn_onnx_json.h"

namespace domi {
static const uint32_t DIVID_SIZE = 2;
static Status ParseParamsLRN(const ge::Operator& op_src, ge::Operator& op_dst)
{
    try {
        float alpha = 0.0001;
        float beta = 0.75;
        float bias = 1.0;
        int32_t size = -1;
        int32_t depth_radius = -1;
        bool bfind_size = false;

        const auto attrs = ReadOnnxAttributes(op_src);
        for (auto attr : attrs) {
            if (attr.value("name", "") == "alpha") {
                alpha = ReadOnnxFloat(attr);
            } else if (attr.value("name", "") == "beta") {
                beta = ReadOnnxFloat(attr);
            } else if (attr.value("name", "") == "bias") {
                bias = ReadOnnxFloat(attr);
            } else if (attr.value("name", "") == "size") {
                bfind_size = true;
                size = attr.value("i", int64_t{0});
            }
        }

        if (!bfind_size) {
            OP_LOGE(GetOpName(op_dst).c_str(), "Message do not have attr size");
            return FAILED;
        }

        if (size == 0) {
            OP_LOGE(GetOpName(op_dst).c_str(), "Attr size must be odd num");
            return FAILED;
        }
        alpha = alpha / size;
        depth_radius = (size - 1) / DIVID_SIZE;
        op_dst.SetAttr("depth_radius", depth_radius);
        op_dst.SetAttr("bias", bias);
        op_dst.SetAttr("alpha", alpha);
        op_dst.SetAttr("beta", beta);
        op_dst.SetAttr("norm_region", "ACROSS_CHANNELS");
        return SUCCESS;
    } catch (const std::exception& e) {
        OP_LOGE(GetOpName(op_dst).c_str(), "ONNX attribute parse error: %s", e.what());
        return FAILED;
    } catch (...) {
        OP_LOGE(GetOpName(op_dst).c_str(), "Unknown ONNX attribute parse error.");
        return FAILED;
    }
}

REGISTER_CUSTOM_OP("LRN")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::LRN"), ge::AscendString("ai.onnx::9::LRN"),
                   ge::AscendString("ai.onnx::10::LRN"), ge::AscendString("ai.onnx::11::LRN"),
                   ge::AscendString("ai.onnx::12::LRN"), ge::AscendString("ai.onnx::13::LRN"),
                   ge::AscendString("ai.onnx::14::LRN"), ge::AscendString("ai.onnx::15::LRN"),
                   ge::AscendString("ai.onnx::16::LRN"), ge::AscendString("ai.onnx::17::LRN"),
                   ge::AscendString("ai.onnx::18::LRN")})
    .ParseParamsByOperatorFn(ParseParamsLRN)
    .ImplyType(ImplyType::TVM);
} //  namespace domi
