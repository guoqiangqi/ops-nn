/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * You should have received a copy of the License along with this program.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE.
 * See the License in the root of the software repository for the full text of the License.
 */

#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"

namespace domi {
static Status ParseParamsIf(const ge::Operator& op_src, ge::Operator& op_dest)
{
    int input_size = GetOnnxNodeInputSize(op_src);
    if (input_size == 0) {
        // "input" 属性列表缺失时（如 UT 直接构造的 op_src），回退读取已注册输入个数，
        // 与迁移前 NodeProto::input_size() 语义一致（实机解析链路上 GE 会挂 "input" 属性列表）
        input_size = static_cast<int>(op_src.GetInputsSize());
    }
    int in_size = input_size - 1;
    if (in_size < 0) {
        OP_LOGE(GetOpName(op_dest).c_str(), "If input num is less than 0.");
        return FAILED;
    }
    int out_size = GetOnnxNodeOutputSize(op_src);
    if (out_size == 0) {
        // 同上，回退读取已注册输出个数，与迁移前 node->output_size() 语义一致
        out_size = static_cast<int>(op_src.GetOutputsSize());
    }
    (void)op_dest.DynamicInputRegister("input", in_size);
    (void)op_dest.DynamicOutputRegister("output", out_size);
    return SUCCESS;
}
static Status ParseSubgraphPostFnIf(const ge::AscendString& subgraph_name, const ge::Graph& graph)
{
    AutoMappingSubgraphIOIndexFunc auto_mapping_subgraph_index_func = FrameworkRegistry::Instance()
                                                                          .GetAutoMappingSubgraphIOIndexFunc(ONNX);
    if (auto_mapping_subgraph_index_func == nullptr) {
        OP_LOGE("If", "auto mapping subgraph func is nullptr!");
        return FAILED;
    }
    return auto_mapping_subgraph_index_func(
        graph,
        [&](int data_index, int& parent_index) -> Status {
            parent_index = data_index + 1;
            return SUCCESS;
        },
        [&](int output_index, int& parent_index) -> Status {
            parent_index = output_index;
            return SUCCESS;
        });
}

// register if op info to GE
REGISTER_CUSTOM_OP("If")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::If"), ge::AscendString("ai.onnx::9::If"),
                   ge::AscendString("ai.onnx::10::If"), ge::AscendString("ai.onnx::11::If"),
                   ge::AscendString("ai.onnx::12::If"), ge::AscendString("ai.onnx::13::If"),
                   ge::AscendString("ai.onnx::14::If"), ge::AscendString("ai.onnx::15::If"),
                   ge::AscendString("ai.onnx::16::If"), ge::AscendString("ai.onnx::17::If"),
                   ge::AscendString("ai.onnx::18::If")})
    .ParseParamsByOperatorFn(ParseParamsIf)
    .ParseSubgraphPostFn(ParseSubgraphPostFnIf)
    .ImplyType(ImplyType::GELOCAL);
} // namespace domi
