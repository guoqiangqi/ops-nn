/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// ============================================================================
// UniqueConsecutive 算子 GE IR 构图调用示例
//
// 展平模式（axis=1000）去除连续重复元素，保留每段连续重复元素的第一个元素（Pre 语义，
// 对齐 torch.unique_consecutive）。输入含 +0/-0 混合段（IEEE754 中 +0 与 -0 数值相等，
// 属同一段）：
//   x = [1, +0, -0, -0, 2, 2, 3, 3]，连续等值段为 [1] [+0,-0,-0] [2,2] [3,3]
// 期望输出（保留段首；return_idx=false 时 idx 输出无效，Ascend950 AICore 路径仅支持 false）：
//   y      = [1, +0, 2, 3]（bits: 0x3F800000 0x00000000 0x40000000 0x40400000，
//            +0/-0 段保留段首 +0；若保留段尾 -0 则 bits 为 0x80000000）
//   counts = [1, 3, 2, 2]（各段长度，Post/Pre 语义下不变）
// 输出个数 K=4 由计算决定（OutputShapeDependOnCompute），运行后由 GE 按实际 shape 回填
// ============================================================================

#include <cstdint>
#include <cstring>
#include <ctime>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "array_ops.h"
#include "ge_api.h"
#include "ge_api_types.h"
#include "ge_error_codes.h"
#include "ge_ir_build.h"
#include "graph.h"
#include "tensor.h"
#include "types.h"

// UniqueConsecutive 算子原型（REG_OP）已由内置 op_proto 头 array_ops.h 提供，
// 与本算子仓 op_graph/unique_consecutive_proto.h 定义一致，此处直接复用
namespace {
constexpr int kFailed = -1;
constexpr int kSuccess = 0;
constexpr uint32_t kDeviceId = 0;

std::string GetTime()
{
    time_t now;
    time(&now);
    char buf[64] = {0};
    strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S,000", localtime(&now));
    return buf;
}

ge::Tensor BuildFloatTensor(const std::vector<int64_t>& shape, const std::vector<float>& values)
{
    ge::TensorDesc desc(ge::Shape(shape), ge::FORMAT_ND, ge::DT_FLOAT);
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetRealDimCnt(shape.size());
    return ge::Tensor(desc, reinterpret_cast<const uint8_t*>(values.data()), values.size() * sizeof(float));
}

int CreateGraph(std::vector<ge::Tensor>& inputs, std::vector<ge::Operator>& graphInputs,
                std::vector<ge::Operator>& graphOutputs, ge::Graph& graph)
{
    auto data = ge::op::Data("x").set_attr_index(0);
    const std::vector<int64_t> inputShape = {8};
    const std::vector<float> inputValues = {1.0f, 0.0f, -0.0f, -0.0f, 2.0f, 2.0f, 3.0f, 3.0f};
    ge::Tensor inputTensor = BuildFloatTensor(inputShape, inputValues);
    ge::TensorDesc inputDesc = inputTensor.GetTensorDesc();
    data.update_input_desc_x(inputDesc);
    data.update_output_desc_y(inputDesc);
    graph.AddOp(data);

    // 展平模式 axis=1000；return_idx 仅支持 false；return_counts=true 产出 count 输出
    auto uniqueConsecutive = ge::op::UniqueConsecutive("unique_consecutive");
    uniqueConsecutive.set_input_x(data);
    uniqueConsecutive.set_attr_return_idx(false);
    uniqueConsecutive.set_attr_return_counts(true);
    uniqueConsecutive.set_attr_axis(1000);
    uniqueConsecutive.set_attr_out_idx(ge::DT_INT64);

    inputs.push_back(inputTensor);
    graphInputs.push_back(data);
    graphOutputs.push_back(uniqueConsecutive);
    return kSuccess;
}

int CheckOutput(const std::vector<ge::Tensor>& outputs)
{
    // 图输出依次为 y / idx / count，其中 return_idx=false 时 idx 输出无效
    if (outputs.size() != 3) {
        std::cerr << "Unexpected output count: " << outputs.size() << std::endl;
        return kFailed;
    }

    const auto& yTensor = outputs[0];
    const int64_t yCount = yTensor.GetTensorDesc().GetShape().GetShapeSize();
    const auto* yData = reinterpret_cast<const float*>(yTensor.GetData());
    std::cout << "y shape size = " << yCount << std::endl;
    const float expectedY[] = {1.0f, 0.0f, 2.0f, 3.0f};
    const uint32_t expectedYBits[] = {0x3F800000u, 0x00000000u, 0x40000000u, 0x40400000u};
    if (yCount != 4) {
        std::cerr << "Unexpected y element count: " << yCount << std::endl;
        return kFailed;
    }
    for (int64_t i = 0; i < yCount; ++i) {
        uint32_t bits = 0;
        memcpy(&bits, &yData[i], sizeof(bits));
        std::cout << "y[" << i << "] = " << yData[i] << " (bits: 0x" << std::hex << bits << std::dec << ")"
                  << std::endl;
        if (bits != expectedYBits[i]) {
            std::cerr << "Unexpected y bits at index " << i << ": 0x" << std::hex << bits << ", expected 0x"
                      << expectedYBits[i] << std::dec << std::endl;
            return kFailed;
        }
    }

    const auto& idxTensor = outputs[1];
    std::cout << "idx shape size = " << idxTensor.GetTensorDesc().GetShape().GetShapeSize()
              << " (invalid, return_idx=false)" << std::endl;

    const auto& countTensor = outputs[2];
    const int64_t countSize = countTensor.GetTensorDesc().GetShape().GetShapeSize();
    if (countTensor.GetTensorDesc().GetDataType() != ge::DT_INT64 || countSize != 4) {
        std::cerr << "Unexpected count dtype or size" << std::endl;
        return kFailed;
    }
    const auto* countData = reinterpret_cast<const int64_t*>(countTensor.GetData());
    const int64_t expectedCounts[] = {1, 3, 2, 2};
    for (int64_t i = 0; i < countSize; ++i) {
        std::cout << "counts[" << i << "] = " << countData[i] << std::endl;
        if (countData[i] != expectedCounts[i]) {
            std::cerr << "Unexpected counts at index " << i << ": " << countData[i] << ", expected "
                      << expectedCounts[i] << std::endl;
            return kFailed;
        }
    }
    return kSuccess;
}
} // namespace

int main()
{
    std::cout << GetTime() << " - INFO - Start UniqueConsecutive GEIR example" << std::endl;
    std::map<ge::AscendString, ge::AscendString> globalOptions = {
        {"ge.exec.deviceId", std::to_string(kDeviceId).c_str()},
        {"ge.graphRunMode", "1"},
    };
    if (ge::GEInitialize(globalOptions) != ge::SUCCESS) {
        std::cerr << "GEInitialize failed" << std::endl;
        return kFailed;
    }

    ge::Graph graph("unique_consecutive_graph");
    std::vector<ge::Tensor> inputs;
    std::vector<ge::Operator> graphInputs;
    std::vector<ge::Operator> graphOutputs;
    if (CreateGraph(inputs, graphInputs, graphOutputs, graph) != kSuccess) {
        ge::GEFinalize();
        return kFailed;
    }
    graph.SetInputs(graphInputs).SetOutputs(graphOutputs);

    std::map<ge::AscendString, ge::AscendString> sessionOptions;
    ge::Session session(sessionOptions);
    if (session.AddGraph(0, graph) != ge::SUCCESS) {
        std::cerr << "AddGraph failed" << std::endl;
        ge::GEFinalize();
        return kFailed;
    }

    std::vector<ge::Tensor> outputs;
    if (session.RunGraph(0, inputs, outputs) != ge::SUCCESS) {
        std::cerr << "RunGraph failed" << std::endl;
        ge::GEFinalize();
        return kFailed;
    }

    const int ret = CheckOutput(outputs);
    ge::GEFinalize();
    if (ret != kSuccess) {
        return kFailed;
    }
    std::cout << GetTime() << " - INFO - UniqueConsecutive GEIR example success: y keeps the first element of each"
              << " consecutive group (Pre semantics), +0/-0 group keeps leading +0" << std::endl;
    return kSuccess;
}
