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
 * @file test_geir_inplace_apply_adagrad_da_dynamic.cpp
 * @brief Ascend950 GE IR dynamic-shape verification for InplaceApplyAdagradDA.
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

#include "../../op_graph/inplace_apply_adagrad_da_proto.h"

namespace {

constexpr int kFailed = -1;
constexpr int kSuccess = 0;
constexpr size_t kOutputCount = 3;
constexpr float kTolerance = 1.0e-4F;

struct Scenario {
    std::string name;
    std::vector<int64_t> declaredShape;
    std::vector<std::vector<int64_t>> concreteShapes;
};

struct RunValues {
    float var;
    float gradientAccumulator;
    float gradientSquaredAccumulator;
    float grad;
    float lr;
    float l1;
    float l2;
    int32_t globalStep;
};

struct ExpectedValues {
    float var;
    float gradientAccumulator;
    float gradientSquaredAccumulator;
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

ge::TensorDesc MakeDesc(const std::vector<int64_t>& shape, ge::DataType dtype)
{
    ge::TensorDesc desc(ge::Shape(shape), ge::FORMAT_ND, dtype);
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetFormat(ge::FORMAT_ND);
    desc.SetRealDimCnt(shape.size());
    return desc;
}

ge::Tensor MakeFloatTensor(const std::vector<int64_t>& shape, float value)
{
    const ge::TensorDesc desc = MakeDesc(shape, ge::DT_FLOAT);
    std::vector<float> data(static_cast<size_t>(ElementCount(shape)), value);
    return ge::Tensor(desc, reinterpret_cast<const uint8_t*>(data.data()), data.size() * sizeof(float));
}

ge::Tensor MakeInt32Tensor(int32_t value)
{
    const std::vector<int64_t> shape = {1};
    const ge::TensorDesc desc = MakeDesc(shape, ge::DT_INT32);
    return ge::Tensor(desc, reinterpret_cast<const uint8_t*>(&value), sizeof(value));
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
    const std::string prefix = "inplace_apply_adagrad_da_" + scenario.name;
    const ge::TensorDesc tensorDesc = MakeDesc(scenario.declaredShape, ge::DT_FLOAT);
    const ge::TensorDesc floatScalarDesc = MakeDesc({1}, ge::DT_FLOAT);
    const ge::TensorDesc intScalarDesc = MakeDesc({1}, ge::DT_INT32);

    uint32_t index = 0;
    auto varData = AddData(prefix + "_var_data", index++, tensorDesc, graph, inputs);
    auto gradientAccumulatorData = AddData(prefix + "_gradient_accumulator_data", index++, tensorDesc, graph, inputs);
    auto gradientSquaredAccumulatorData = AddData(prefix + "_gradient_squared_accumulator_data", index++, tensorDesc,
                                                  graph, inputs);
    auto grad = AddData(prefix + "_grad", index++, tensorDesc, graph, inputs);
    auto lr = AddData(prefix + "_lr", index++, floatScalarDesc, graph, inputs);
    auto l1 = AddData(prefix + "_l1", index++, floatScalarDesc, graph, inputs);
    auto l2 = AddData(prefix + "_l2", index++, floatScalarDesc, graph, inputs);
    auto globalStep = AddData(prefix + "_global_step", index, intScalarDesc, graph, inputs);

    auto var = AddVariable(prefix + "_var", 0, varData, tensorDesc, graph);
    auto gradientAccumulator = AddVariable(prefix + "_gradient_accumulator", 1, gradientAccumulatorData, tensorDesc,
                                           graph);
    auto gradientSquaredAccumulator = AddVariable(prefix + "_gradient_squared_accumulator", 2,
                                                  gradientSquaredAccumulatorData, tensorDesc, graph);

    auto assignVar = AddInitializerAssign(prefix + "_assign_var", var, varData, tensorDesc, graph);
    auto assignGradientAccumulator = AddInitializerAssign(prefix + "_assign_gradient_accumulator", gradientAccumulator,
                                                          gradientAccumulatorData, tensorDesc, graph);
    auto assignGradientSquaredAccumulator = AddInitializerAssign(prefix + "_assign_gradient_squared_accumulator",
                                                                 gradientSquaredAccumulator,
                                                                 gradientSquaredAccumulatorData, tensorDesc, graph);

    auto op = ge::op::InplaceApplyAdagradDA((prefix + "_op").c_str());
    op.set_input_var(var);
    op.set_input_gradient_accumulator(gradientAccumulator);
    op.set_input_gradient_squared_accumulator(gradientSquaredAccumulator);
    op.set_input_grad(grad);
    op.set_input_lr(lr);
    op.set_input_l1(l1);
    op.set_input_l2(l2);
    op.set_input_global_step(globalStep);
    op.set_attr_use_locking(false);
    op.update_input_desc_var(tensorDesc);
    op.update_input_desc_gradient_accumulator(tensorDesc);
    op.update_input_desc_gradient_squared_accumulator(tensorDesc);
    op.update_input_desc_grad(tensorDesc);
    op.update_input_desc_lr(floatScalarDesc);
    op.update_input_desc_l1(floatScalarDesc);
    op.update_input_desc_l2(floatScalarDesc);
    op.update_input_desc_global_step(intScalarDesc);
    op.update_output_desc_var(tensorDesc);
    op.update_output_desc_gradient_accumulator(tensorDesc);
    op.update_output_desc_gradient_squared_accumulator(tensorDesc);
    op.AddControlInput(assignVar);
    op.AddControlInput(assignGradientAccumulator);
    op.AddControlInput(assignGradientSquaredAccumulator);
    graph.AddOp(op);
    outputs.push_back(op);
}

RunValues ValuesForRun(size_t runIndex)
{
    const float offset = static_cast<float>(runIndex);
    return {10.0F + offset, 0.5F + 0.25F * offset, 1.0F + 0.5F * offset, 0.25F + 0.125F * offset, 0.1F, 0.0F, 0.5F, 2};
}

ExpectedValues Golden(const RunValues& values)
{
    ExpectedValues expected;
    expected.gradientAccumulator = values.gradientAccumulator + values.grad;
    expected.gradientSquaredAccumulator = values.gradientSquaredAccumulator + values.grad * values.grad;
    const float denominator = values.l2 * static_cast<float>(values.globalStep) * values.lr +
                              std::sqrt(expected.gradientSquaredAccumulator);
    expected.var = -values.lr * expected.gradientAccumulator / denominator;
    return expected;
}

std::vector<ge::Tensor> MakeFeeds(const std::vector<int64_t>& shape, const RunValues& values)
{
    return {MakeFloatTensor(shape, values.var),
            MakeFloatTensor(shape, values.gradientAccumulator),
            MakeFloatTensor(shape, values.gradientSquaredAccumulator),
            MakeFloatTensor(shape, values.grad),
            MakeFloatTensor({1}, values.lr),
            MakeFloatTensor({1}, values.l1),
            MakeFloatTensor({1}, values.l2),
            MakeInt32Tensor(values.globalStep)};
}

bool VerifyOutput(const std::vector<ge::Tensor>& outputs, const std::vector<int64_t>& shape,
                  const ExpectedValues& expected)
{
    if (outputs.size() != kOutputCount) {
        std::cerr << "Expected " << kOutputCount << " outputs, got " << outputs.size() << std::endl;
        return false;
    }

    const std::array<float, kOutputCount> expectedValues = {expected.var, expected.gradientAccumulator,
                                                            expected.gradientSquaredAccumulator};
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

    ge::Graph graph(("inplace_apply_adagrad_da_" + scenario.name + "_graph").c_str());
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
        std::cerr << "InplaceApplyAdagradDA dynamic GEIR verification FAILED" << std::endl;
        return kFailed;
    }
    std::cout << "InplaceApplyAdagradDA dynamic GEIR verification PASSED (-1 and -2)" << std::endl;
    return kSuccess;
}
