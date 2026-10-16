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
 * \file global_max_pool_plugin.cpp
 * \brief
 */
#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "stub_ops.h"
#include "op_nn_proto_extend.h"

namespace domi {

static Status ParseParamsGlobalMaxPool(const ge::Operator& op_src, ge::Operator& op_dest)
{
    int input_size = GetOnnxNodeInputSize(op_src);
    if (input_size == 0) {
        // 解耦后 op_src 未挂 "input" 列表属性（如 UT 以 DynamicInputRegister 构造输入个数）时，
        // 与迁移前 node->input_size() 对应的个数由 GetInputsSize() 兜底
        input_size = static_cast<int>(op_src.GetInputsSize());
    }
    int output_size = GetOnnxNodeOutputSize(op_src);
    if (output_size == 0) {
        output_size = static_cast<int>(op_src.GetOutputsSize());
    }

    op_dest.DynamicInputRegister("x", input_size);
    op_dest.DynamicOutputRegister("y", output_size);

    op_dest.SetAttr("name", GetOpName(op_src));
    op_dest.SetAttr("original_type", "ai.onnx::11::GlobalMaxPool");

    return SUCCESS;
}

static Status ParseOpToGraphGlobalMaxPool(const ge::Operator& op, ge::Graph& graph)
{
    std::string ori_name;
    if (op.GetAttr("name", ori_name) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get name from op failed.");
        return FAILED;
    }

    bool keep_dims = true;

    auto data0 = ge::op::Data((ori_name + "_data0").c_str()).set_attr_index(0);

    std::vector<int> axes = {-1, 2};
    auto tensor_axes = Vec2Tensor(axes, {2}, ge::DT_INT32);
    auto const_axes = ge::op::Const((ori_name + "_Const_0").c_str()).set_attr_value(tensor_axes);
    auto global_max_pool = ge::op::ReduceMax((ori_name + "_RedeceMax").c_str())
                               .set_input_x(data0)
                               .set_input_axes(const_axes)
                               .set_attr_keep_dims(keep_dims);

    std::vector<ge::Operator> inputs{data0};
    std::vector<std::pair<ge::Operator, std::vector<size_t>>> outputs;
    outputs.emplace_back(global_max_pool, std::vector<std::size_t>{0});
    graph.SetInputs(inputs).SetOutputs(outputs);
    return SUCCESS;
}

REGISTER_CUSTOM_OP("PartitionedCall")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::GlobalMaxPool"), ge::AscendString("ai.onnx::9::GlobalMaxPool"),
                   ge::AscendString("ai.onnx::10::GlobalMaxPool"), ge::AscendString("ai.onnx::11::GlobalMaxPool"),
                   ge::AscendString("ai.onnx::12::GlobalMaxPool"), ge::AscendString("ai.onnx::13::GlobalMaxPool"),
                   ge::AscendString("ai.onnx::14::GlobalMaxPool"), ge::AscendString("ai.onnx::15::GlobalMaxPool"),
                   ge::AscendString("ai.onnx::16::GlobalMaxPool"), ge::AscendString("ai.onnx::17::GlobalMaxPool"),
                   ge::AscendString("ai.onnx::18::GlobalMaxPool")})
    .ParseParamsByOperatorFn(ParseParamsGlobalMaxPool)
    .ParseOpToGraphFn(ParseOpToGraphGlobalMaxPool)
    .ImplyType(ImplyType::TVM);
} // namespace domi
