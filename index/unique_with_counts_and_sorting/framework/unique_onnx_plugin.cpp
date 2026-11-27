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
 * \file unique_plugin.cc
 * \brief onnx plugin for Unique operator, but not all functions are supported.
 *        Only support same case with UnqiueWithCountsAndSorting, so onnx's axis attribute
 *        and indices output are currently unavailable for use.
 */
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "graph/graph.h"
#include "stub_ops.h"
#include "nlohmann/json.hpp"
// 仅提供拆图所需的 op::Empty（本仓无对应 *_proto.h），不涉及 protobuf
#include "op_nn_proto_extend.h"
#include "index/unique_with_counts_and_sorting/op_graph/unique_with_counts_and_sorting_proto.h"
#include "nn_onnx_plugin_util.h"

namespace domi {
using json = nlohmann::json;

// 对应 ONNX AttributeProto 的 type 枚举值
static const int32_t ATTR_TYPE_INT = 2;

static Status ParseParamsUnique(const ge::Operator& op_src, ge::Operator& op_dest)
{
    bool sorted = true;

    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            const char* attrs_cstr = attrs_string.GetString();
            if (attrs_cstr == nullptr) {
                return FAILED;
            }
            json attrs = json::parse(attrs_cstr);
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                // 逐条扫描的单向判定（无 break）：任一同名 sorted 属性命中且取值为 0 即置 false，
                // 之后出现 sorted=1 也不会回置为 true
                for (json& attr : attrs["attribute"]) {
                    if (!attr.is_object()) {
                        continue;
                    }
                    const std::string attr_name = attr.value("name", "");
                    // 属性 type 校验，类型与声明不符时按缺失处理
                    const int32_t attr_type = attr.contains("type") ? attr["type"].get<int32_t>() : 0;
                    if (attr_name == "sorted" && attr_type == ATTR_TYPE_INT) {
                        // proto3 序列化会省略值为 0 的 "i" 字段，此时属性实际值为 0，判定为 false
                        const int64_t sorted_value = attr.contains("i") ? attr["i"].get<int64_t>() : 0;
                        if (sorted_value == 0) {
                            sorted = false;
                        }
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

    // 节点名取 op_src 的算子名
    std::string onnx_op_name;
    if (GetOpNameChecked(op_src, onnx_op_name) != SUCCESS) {
        return FAILED;
    }
    op_dest.SetAttr("name", onnx_op_name);
    op_dest.SetAttr("sorted", sorted);
    op_dest.SetAttr("original_type", "ai.onnx::11::Unique");

    // 优先读 ONNX 声明的输入/输出个数（input/output
    // 属性列表），取不到时回退描述符计数
    const int input_size = static_cast<int>(GetOnnxInputCount(op_src));
    const int output_size = static_cast<int>(GetOnnxOutputCount(op_src));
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
