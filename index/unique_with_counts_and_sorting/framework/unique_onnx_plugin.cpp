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
 * \file unique_plugin.cc
 * \brief onnx plugin for Unique operator, but not all functions are supported.
 *        Only support same case with UnqiueWithCountsAndSorting, so onnx's axis attribute
 *        and indices output are currently unavailable for use.
 */
#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "nlohmann/json.hpp"
#include "stub_ops.h"
#include "op_nn_proto_extend.h"
#include "../op_graph/unique_with_counts_and_sorting_proto.h"

namespace domi {
using json = nlohmann::json;
const int kTypeInt = 2;

static Status ParseParamsUnique(const ge::Operator& op_src, ge::Operator& op_dest)
{
    bool sorted = true;
    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            json attrs = json::parse(attrs_string.GetString());
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (const json& attr : attrs["attribute"]) {
                    // 迁移前判定条件为 name=="sorted" && type==INT && i==0：单向置 false，无 break；
                    // "i" 键缺省（proto3 省略零值）按 0 处理，同样判定为 false
                    if (attr.value("name", "") == "sorted" && attr.value("type", 0) == kTypeInt &&
                        attr.value("i", static_cast<int64_t>(0)) == 0) {
                        sorted = false;
                    }
                }
            }
        } catch (const nlohmann::json::exception& e) {
            OP_LOGE(GetOpName(op_dest).c_str(), "JSON parse error: %s", e.what());
            return FAILED;
        } catch (...) {
            OP_LOGE(GetOpName(op_dest).c_str(), "get unknown exception, please check compile info json.");
            return FAILED;
        }
    }
    op_dest.SetAttr("name", GetOpName(op_src));
    op_dest.SetAttr("sorted", sorted);
    op_dest.SetAttr("original_type", "ai.onnx::11::Unique");

    // 解耦后 GE 将节点输入/输出名列表以 "input"/"output" 属性挂在 op_src 上，列表长度与
    // 迁移前 NodeProto::input_size()/output_size() 一致（此时 op_src 未挂载数据端口）。
    // 当 "output" 属性缺失时（如 UT 以 DynamicOutputRegister 挂载输出模拟 NodeProto::output_size()），
    // 回退取 op_src 自身输出个数，两条路径均与迁移前 node->output_size() 等价。
    auto input_size = GetOnnxNodeInputSize(op_src);
    auto output_size = GetOnnxNodeOutputSize(op_src);
    if (output_size == 0) {
        output_size = static_cast<int>(op_src.GetOutputsSize());
    }
    op_dest.DynamicInputRegister("x", input_size);
    op_dest.DynamicOutputRegister("y", output_size);
    op_dest.SetAttr("num_output", output_size);
    return SUCCESS;
}

static Status ParseOpToGraphUnique(const ge::Operator& op, ge::Graph& graph)
{
    bool sorted;
    std::string name;

    if (op.GetAttr("name", name) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get name from op failed.");
        return FAILED;
    }
    if (op.GetAttr("sorted", sorted) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get sorted attribute from op failed.");
        return FAILED;
    }

    int output_size = 1;
    if (op.GetAttr("num_output", output_size) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get num_output from op failed.");
        return FAILED;
    }

    auto data_x = ge::op::Data((name + "_x").c_str()).set_attr_index(0);
    auto unique_with_counts_and_sorting = ge::op::UniqueWithCountsAndSorting(
        (name + "_UniqueWithCountsAndSorting").c_str());
    unique_with_counts_and_sorting.set_input_x(data_x)
        .set_attr_return_inverse(true)
        .set_attr_return_counts(true)
        .set_attr_sorted(sorted);

    std::vector<ge::Operator> inputs{data_x};
    std::vector<std::pair<ge::Operator, std::vector<size_t>>> outputs;
    outputs.emplace_back(unique_with_counts_and_sorting, std::vector<size_t>{0});
    constexpr int OUTPUT_COUNT_WITH_INDICES = 2;
    constexpr int OUTPUT_COUNT_WITH_INVERSE = 3;
    constexpr int OUTPUT_COUNT_WITH_COUNTS = 4;
    if (output_size >= OUTPUT_COUNT_WITH_INDICES) {
        auto shape = ge::op::Shape((name + "_shape").c_str()).set_input_x_by_name(unique_with_counts_and_sorting, "y");
        auto empty = ge::op::Empty((name + "_empty").c_str())
                         .set_input_shape(shape)
                         .set_attr_dtype(ge::DT_INT64)
                         .set_attr_init(true);
        outputs.emplace_back(empty, std::vector<size_t>{0});
    }
    if (output_size >= OUTPUT_COUNT_WITH_INVERSE) {
        outputs.emplace_back(unique_with_counts_and_sorting, std::vector<size_t>{1});
    }
    if (output_size >= OUTPUT_COUNT_WITH_COUNTS) {
        outputs.emplace_back(unique_with_counts_and_sorting, std::vector<size_t>{2});
    }

    graph.SetInputs(inputs).SetOutputs(outputs);
    return SUCCESS;
}

// register Unique op info to GE
REGISTER_CUSTOM_OP("PartitionedCall")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::11::Unique"), ge::AscendString("ai.onnx::12::Unique"),
                   ge::AscendString("ai.onnx::13::Unique"), ge::AscendString("ai.onnx::14::Unique"),
                   ge::AscendString("ai.onnx::15::Unique"), ge::AscendString("ai.onnx::16::Unique"),
                   ge::AscendString("ai.onnx::17::Unique"), ge::AscendString("ai.onnx::18::Unique")})
    .ParseParamsByOperatorFn(ParseParamsUnique)
    .ParseOpToGraphFn(ParseOpToGraphUnique)
    .ImplyType(ImplyType::TVM);
} // namespace domi
