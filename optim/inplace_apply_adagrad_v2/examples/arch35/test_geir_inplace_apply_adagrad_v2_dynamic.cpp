/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file test_geir_inplace_apply_adagrad_v2_dynamic.cpp
 * @brief Ascend950 GE IR dynamic-shape verification for InplaceApplyAdagradV2.
 */

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "array_ops.h"
#include "elewise_calculation_ops.h"
#include "ge_api.h"
#include "graph.h"
#include "state_ops.h"
#include "tensor.h"
#include "types.h"

#include "../../op_graph/inplace_apply_adagrad_v2_proto.h"

namespace {

constexpr int kFailed = -1;
constexpr int kSuccess = 0;
constexpr size_t kOutputCount = 2;
constexpr float kEpsilon = 1.0e-4F;
constexpr float kTolerance = 1.0e-4F;

struct Scenario {
    std::string name;
    std::vector<int64_t> declaredShape;
    std::vector<std::vector<int64_t>> concreteShapes;
};

struct RunValues {
    float var;
    float accum;
    float lr;
    float grad;
};

struct ExpectedValues {
    float var;
    float accum;
};

std::string ShapeToString(const std::vector<int64_t>& shape)
{
    std::string result = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        result += std::to_string(shape[i]);
        if (i + 1 < shape.size()) {
            result += ",";
        }
    }
    return result + "]";
}

int64_t ElementCount(const std::vector<int64_t>& shape)
{
    int64_t count = 1;
    for (const int64_t dim : shape) {
        count *= dim;
    }
    return count;
}

ge::TensorDesc MakeDesc(const std::vector<int64_t>& shape)
{
    ge::TensorDesc desc(ge::Shape(shape), ge::FORMAT_ND, ge::DT_FLOAT);
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetFormat(ge::FORMAT_ND);
    desc.SetRealDimCnt(shape.size());
    return desc;
}

ge::Tensor MakeFloatTensor(const std::vector<int64_t>& shape, float value)
{
    const ge::TensorDesc desc = MakeDesc(shape);
    std::vector<float> data(static_cast<size_t>(ElementCount(shape)), value);
    return ge::Tensor(desc, reinterpret_cast<const uint8_t*>(data.data()), data.size() * sizeof(float));
}

ge::Operator AddData(const std::string& name, uint32_t index, const ge::TensorDesc& desc, ge::Graph& graph,
                     std::vector<ge::Operator>& inputs)
{
    auto data = ge::op::Data(name.c_str()).set_attr_index(index);
    data.update_input_desc_x(desc);
    data.update_output_desc_y(desc);
    graph.AddOp(data);
    inputs.push_back(data);
    return data;
}

ge::Operator AddVariable(const std::string& name, uint32_t index, ge::Operator& initializer, const ge::TensorDesc& desc,
                         ge::Graph& graph)
{
    auto variable = ge::op::Variable(name.c_str())
                        .set_input_x(initializer)
                        .set_attr_index(index)
                        .set_attr_value(ge::Tensor(desc))
                        .set_attr_shared_name(name.c_str());
    variable.update_input_desc_x(desc);
    variable.update_output_desc_y(desc);
    graph.AddOp(variable);
    return variable;
}

ge::Operator AddInitializerAssign(const std::string& name, ge::Operator& variable, ge::Operator& value,
                                  const ge::TensorDesc& desc, ge::Graph& graph)
{
    auto assign = ge::op::Assign(name.c_str())
                      .set_input_ref(variable)
                      .set_input_value(value)
                      .set_attr_validate_shape(false)
                      .set_attr_use_locking(false);
    assign.update_input_desc_ref(desc);
    assign.update_input_desc_value(desc);
    assign.update_output_desc_ref(desc);
    graph.AddOp(assign);
    return assign;
}

void BuildGraph(const Scenario& scenario, ge::Graph& graph, std::vector<ge::Operator>& inputs,
                std::vector<ge::Operator>& outputs)
{
    const std::string prefix = "inplace_apply_adagrad_v2_" + scenario.name;
    const ge::TensorDesc tensorDesc = MakeDesc(scenario.declaredShape);
    const ge::TensorDesc scalarDesc = MakeDesc({1});

    uint32_t index = 0;
    auto varData = AddData(prefix + "_var_data", index++, tensorDesc, graph, inputs);
    auto accumData = AddData(prefix + "_accum_data", index++, tensorDesc, graph, inputs);
    auto lr = AddData(prefix + "_lr", index++, scalarDesc, graph, inputs);
    auto grad = AddData(prefix + "_grad", index, tensorDesc, graph, inputs);

    auto var = AddVariable(prefix + "_var", 0, varData, tensorDesc, graph);
    auto accum = AddVariable(prefix + "_accum", 1, accumData, tensorDesc, graph);
    auto assignVar = AddInitializerAssign(prefix + "_assign_var", var, varData, tensorDesc, graph);
    auto assignAccum = AddInitializerAssign(prefix + "_assign_accum", accum, accumData, tensorDesc, graph);

    auto op = ge::op::InplaceApplyAdagradV2((prefix + "_op").c_str());
    op.set_input_var(var);
    op.set_input_accum(accum);
    op.set_input_lr(lr);
    op.set_input_grad(grad);
    op.set_attr_epsilon(kEpsilon);
    op.set_attr_update_slots(true);
    op.set_attr_use_locking(false);
    op.update_input_desc_var(tensorDesc);
    op.update_input_desc_accum(tensorDesc);
    op.update_input_desc_lr(scalarDesc);
    op.update_input_desc_grad(tensorDesc);
    op.update_output_desc_var(tensorDesc);
    op.update_output_desc_accum(tensorDesc);
    op.AddControlInput(assignVar);
    op.AddControlInput(assignAccum);
    graph.AddOp(op);
    outputs.push_back(op);
}

RunValues ValuesForRun(size_t runIndex)
{
    const float offset = static_cast<float>(runIndex);
    return {1.0F + 0.2F * offset, 0.5F + 0.3F * offset, 0.1F + 0.01F * offset, 0.25F + 0.1F * offset};
}

ExpectedValues Golden(const RunValues& values)
{
    ExpectedValues expected;
    expected.accum = values.accum + values.grad * values.grad;
    expected.var = values.var - values.lr * values.grad / (std::sqrt(expected.accum) + kEpsilon);
    return expected;
}

std::vector<ge::Tensor> MakeFeeds(const std::vector<int64_t>& shape, const RunValues& values)
{
    return {MakeFloatTensor(shape, values.var), MakeFloatTensor(shape, values.accum), MakeFloatTensor({1}, values.lr),
            MakeFloatTensor(shape, values.grad)};
}

bool VerifyOutput(const std::vector<ge::Tensor>& outputs, const std::vector<int64_t>& shape,
                  const ExpectedValues& expected)
{
    if (outputs.size() != kOutputCount) {
        std::cerr << "Expected " << kOutputCount << " outputs, got " << outputs.size() << std::endl;
        return false;
    }

    const std::array<float, kOutputCount> expectedValues = {expected.var, expected.accum};
    const int64_t count = ElementCount(shape);
    const size_t expectedBytes = static_cast<size_t>(count) * sizeof(float);
    for (size_t outputIndex = 0; outputIndex < outputs.size(); ++outputIndex) {
        const ge::Tensor& output = outputs[outputIndex];
        if (output.GetTensorDesc().GetShape().GetDims() != shape) {
            std::cerr << "Output " << outputIndex << " shape mismatch: actual "
                      << ShapeToString(output.GetTensorDesc().GetShape().GetDims()) << ", expected "
                      << ShapeToString(shape) << std::endl;
            return false;
        }
        if (output.GetTensorDesc().GetDataType() != ge::DT_FLOAT) {
            std::cerr << "Output " << outputIndex << " dtype mismatch: actual " << output.GetTensorDesc().GetDataType()
                      << ", expected " << ge::DT_FLOAT << std::endl;
            return false;
        }
        const auto* data = reinterpret_cast<const float*>(output.GetData());
        if (data == nullptr || output.GetSize() != expectedBytes) {
            std::cerr << "Output " << outputIndex << " buffer mismatch: actual bytes " << output.GetSize()
                      << ", expected " << expectedBytes << std::endl;
            return false;
        }
        for (int64_t elementIndex = 0; elementIndex < count; ++elementIndex) {
            if (!std::isfinite(data[elementIndex]) ||
                std::abs(data[elementIndex] - expectedValues[outputIndex]) > kTolerance) {
                std::cerr << "Output " << outputIndex << " value mismatch at element " << elementIndex << ": actual "
                          << data[elementIndex] << ", expected " << expectedValues[outputIndex] << std::endl;
                return false;
            }
        }
    }
    return true;
}

bool RunScenario(ge::Session& session, uint32_t graphId, const Scenario& scenario)
{
    std::cout << "Scenario " << scenario.name << ", declared shape " << ShapeToString(scenario.declaredShape)
              << std::endl;

    ge::Graph graph(("inplace_apply_adagrad_v2_" + scenario.name + "_graph").c_str());
    std::vector<ge::Operator> inputs;
    std::vector<ge::Operator> outputs;
    BuildGraph(scenario, graph, inputs, outputs);
    graph.SetInputs(inputs).SetOutputs(outputs);

    const std::map<ge::AscendString, ge::AscendString> graphOptions;
    const ge::Status addStatus = session.AddGraph(graphId, graph, graphOptions);
    if (addStatus != ge::SUCCESS) {
        std::cerr << "AddGraph failed for scenario " << scenario.name << ": " << ge::GEGetErrorMsgV2().GetString()
                  << std::endl;
        return false;
    }
    std::cout << "AddGraph " << scenario.name << " count=1" << std::endl;

    size_t passCount = 0;
    for (size_t runIndex = 0; runIndex < scenario.concreteShapes.size(); ++runIndex) {
        const std::vector<int64_t>& shape = scenario.concreteShapes[runIndex];
        std::cout << "Run concrete shape " << ShapeToString(shape) << std::endl;
        const RunValues values = ValuesForRun(runIndex);
        const std::vector<ge::Tensor> feeds = MakeFeeds(shape, values);
        std::vector<ge::Tensor> result;
        const ge::Status runStatus = session.RunGraph(graphId, feeds, result);
        if (runStatus != ge::SUCCESS) {
            std::cerr << "RunGraph failed for " << ShapeToString(shape) << ": " << ge::GEGetErrorMsgV2().GetString()
                      << std::endl;
            continue;
        }
        if (!VerifyOutput(result, shape, Golden(values))) {
            std::cerr << "Shape, dtype or values FAILED for " << ShapeToString(shape) << std::endl;
            continue;
        }
        ++passCount;
        std::cout << "Shape, dtype and values PASSED for " << ShapeToString(shape) << std::endl;
    }

    std::cout << "Scenario " << scenario.name << " summary: " << passCount << "/" << scenario.concreteShapes.size()
              << " passed" << std::endl;
    return passCount == scenario.concreteShapes.size();
}

} // namespace

int main()
{
    const std::map<ge::AscendString, ge::AscendString> globalOptions = {{"ge.exec.deviceId", "0"},
                                                                        {"ge.graphRunMode", "1"}};
    if (ge::GEInitialize(globalOptions) != ge::SUCCESS) {
        std::cerr << "GEInitialize failed: " << ge::GEGetErrorMsgV2().GetString() << std::endl;
        return kFailed;
    }

    const Scenario unknownDim = {"unknown_dim_minus_1", {-1, -1}, {{2, 3}, {1, 8}, {4, 5}}};
    const Scenario unknownRank = {"unknown_rank_minus_2", {-2}, {{7}, {2, 4}, {2, 2, 3}}};

    bool passed = false;
    {
        const std::map<ge::AscendString, ge::AscendString> sessionOptions;
        ge::Session session(sessionOptions);
        const bool unknownDimPassed = RunScenario(session, 0, unknownDim);
        const bool unknownRankPassed = RunScenario(session, 1, unknownRank);
        passed = unknownDimPassed && unknownRankPassed;
    }

    const ge::Status finalizeStatus = ge::GEFinalize();
    if (finalizeStatus != ge::SUCCESS) {
        std::cerr << "GEFinalize failed" << std::endl;
        return kFailed;
    }
    if (!passed) {
        std::cerr << "InplaceApplyAdagradV2 dynamic GEIR verification FAILED" << std::endl;
        return kFailed;
    }
    std::cout << "InplaceApplyAdagradV2 dynamic GEIR verification PASSED (-1 and -2)" << std::endl;
    return kSuccess;
}
