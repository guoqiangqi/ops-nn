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
 * @file test_geir_inplace_apply_adadelta_dynamic.cpp
 * @brief Ascend950 GE IR dynamic shape/rank verification for InplaceApplyAdadelta.
 */

#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "array_ops.h"
#include "ge_api.h"
#include "ge_api_types.h"
#include "ge_error_codes.h"
#include "graph.h"
#include "tensor.h"
#include "types.h"

#include "../../op_graph/inplace_apply_adadelta_proto.h"

using std::string;
using std::vector;

namespace {
constexpr int kSuccess = 0;
constexpr int kFailure = 1;
constexpr float kRtol = 1.22e-4F;
constexpr float kAtol = 1.22e-4F;
constexpr float kVar = 1.0F;
constexpr float kAccum = 0.1F;
constexpr float kAccumUpdate = 0.05F;
constexpr float kLr = 0.01F;
constexpr float kRho = 0.9F;
constexpr float kEpsilon = 1.0e-6F;
constexpr float kGrad = 0.2F;

size_t ShapeSize(const vector<int64_t>& shape)
{
    size_t size = 1;
    for (const int64_t dim : shape) {
        size *= static_cast<size_t>(dim);
    }
    return size;
}

string ShapeString(const vector<int64_t>& shape)
{
    string value = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        value += std::to_string(shape[i]);
        if (i + 1 < shape.size()) {
            value += ",";
        }
    }
    return value + "]";
}

bool SameShape(const vector<int64_t>& expected, const ge::Shape& actual)
{
    if (expected.size() != actual.GetDimNum()) {
        return false;
    }
    for (size_t i = 0; i < expected.size(); ++i) {
        if (expected[i] != actual.GetDim(i)) {
            return false;
        }
    }
    return true;
}

ge::Tensor MakeTensor(const vector<int64_t>& shape, float value)
{
    vector<float> values(ShapeSize(shape), value);
    ge::TensorDesc desc(ge::Shape(shape), ge::FORMAT_ND, ge::DT_FLOAT);
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetFormat(ge::FORMAT_ND);
    desc.SetRealDimCnt(shape.size());
    return ge::Tensor(desc, reinterpret_cast<uint8_t*>(values.data()), values.size() * sizeof(float));
}

template <typename InputSetter, typename DescSetter>
void AddInput(int index, const string& name, const vector<int64_t>& declaredShape, InputSetter inputSetter,
              DescSetter descSetter, ge::Graph& graph, vector<ge::Operator>& graphInputs)
{
    auto data = ge::op::Data(name.c_str()).set_attr_index(index);
    ge::TensorDesc desc(ge::Shape(declaredShape), ge::FORMAT_ND, ge::DT_FLOAT);
    desc.SetFormat(ge::FORMAT_ND);
    desc.SetRealDimCnt(declaredShape.size());
    data.update_input_desc_x(desc);
    data.update_output_desc_y(desc);
    graph.AddOp(data);
    inputSetter(data);
    descSetter(desc);
    graphInputs.push_back(data);
}

void BuildGraph(const string& scenario, const vector<int64_t>& stateShape, ge::Graph& graph,
                vector<ge::Operator>& graphInputs, vector<ge::Operator>& graphOutputs)
{
    auto opNode = ge::op::InplaceApplyAdadelta(("inplace_apply_adadelta_" + scenario).c_str());
    opNode.set_attr_use_locking(false);
    const vector<int64_t> scalarShape = {1};

    AddInput(
        0, scenario + "_var", stateShape, [&](ge::Operator& data) { opNode.set_input_var(data); },
        [&](const ge::TensorDesc& desc) { opNode.update_input_desc_var(desc); }, graph, graphInputs);
    AddInput(
        1, scenario + "_accum", stateShape, [&](ge::Operator& data) { opNode.set_input_accum(data); },
        [&](const ge::TensorDesc& desc) { opNode.update_input_desc_accum(desc); }, graph, graphInputs);
    AddInput(
        2, scenario + "_accum_update", stateShape, [&](ge::Operator& data) { opNode.set_input_accum_update(data); },
        [&](const ge::TensorDesc& desc) { opNode.update_input_desc_accum_update(desc); }, graph, graphInputs);
    AddInput(
        3, scenario + "_lr", scalarShape, [&](ge::Operator& data) { opNode.set_input_lr(data); },
        [&](const ge::TensorDesc& desc) { opNode.update_input_desc_lr(desc); }, graph, graphInputs);
    AddInput(
        4, scenario + "_rho", scalarShape, [&](ge::Operator& data) { opNode.set_input_rho(data); },
        [&](const ge::TensorDesc& desc) { opNode.update_input_desc_rho(desc); }, graph, graphInputs);
    AddInput(
        5, scenario + "_epsilon", scalarShape, [&](ge::Operator& data) { opNode.set_input_epsilon(data); },
        [&](const ge::TensorDesc& desc) { opNode.update_input_desc_epsilon(desc); }, graph, graphInputs);
    AddInput(
        6, scenario + "_grad", stateShape, [&](ge::Operator& data) { opNode.set_input_grad(data); },
        [&](const ge::TensorDesc& desc) { opNode.update_input_desc_grad(desc); }, graph, graphInputs);

    ge::TensorDesc outputDesc(ge::Shape(stateShape), ge::FORMAT_ND, ge::DT_FLOAT);
    outputDesc.SetFormat(ge::FORMAT_ND);
    outputDesc.SetRealDimCnt(stateShape.size());
    opNode.update_output_desc_var(outputDesc);
    opNode.update_output_desc_accum(outputDesc);
    opNode.update_output_desc_accum_update(outputDesc);
    graphOutputs.push_back(opNode);
    graph.SetInputs(graphInputs).SetOutputs(graphOutputs);
}

vector<ge::Tensor> MakeFeeds(const vector<int64_t>& concreteShape)
{
    return {
        MakeTensor(concreteShape, kVar),
        MakeTensor(concreteShape, kAccum),
        MakeTensor(concreteShape, kAccumUpdate),
        MakeTensor({1}, kLr),
        MakeTensor({1}, kRho),
        MakeTensor({1}, kEpsilon),
        MakeTensor(concreteShape, kGrad),
    };
}

bool VerifyConstant(const ge::Tensor& output, const vector<int64_t>& shape, float expected)
{
    const auto& desc = output.GetTensorDesc();
    if (!SameShape(shape, desc.GetShape()) || desc.GetDataType() != ge::DT_FLOAT) {
        return false;
    }
    const float* actual = reinterpret_cast<const float*>(output.GetData());
    if (actual == nullptr) {
        return false;
    }
    const float tolerance = kAtol + kRtol * std::fabs(expected);
    for (size_t i = 0; i < ShapeSize(shape); ++i) {
        if (std::fabs(actual[i] - expected) > tolerance) {
            return false;
        }
    }
    return true;
}

bool VerifyOutputs(const vector<int64_t>& shape, const vector<ge::Tensor>& outputs)
{
    if (outputs.size() != 3) {
        return false;
    }
    const float accumNew = kRho * kAccum + (1.0F - kRho) * kGrad * kGrad;
    const float update = std::sqrt(kAccumUpdate + kEpsilon) / std::sqrt(accumNew + kEpsilon) * kGrad;
    const float varNew = kVar - kLr * update;
    const float accumUpdateNew = kRho * kAccumUpdate + (1.0F - kRho) * update * update;
    return VerifyConstant(outputs[0], shape, varNew) && VerifyConstant(outputs[1], shape, accumNew) &&
           VerifyConstant(outputs[2], shape, accumUpdateNew);
}

bool RunScenario(const string& scenario, const vector<int64_t>& declaredShape,
                 const vector<vector<int64_t>>& concreteShapes)
{
    std::cout << "Scenario " << scenario << ", declared shape " << ShapeString(declaredShape) << std::endl;
    ge::Graph graph(("inplace_apply_adadelta_" + scenario).c_str());
    vector<ge::Operator> graphInputs;
    vector<ge::Operator> graphOutputs;
    BuildGraph(scenario, declaredShape, graph, graphInputs, graphOutputs);

    std::map<ge::AscendString, ge::AscendString> options;
    std::unique_ptr<ge::Session> session(new (std::nothrow) ge::Session(options));
    if (session == nullptr) {
        std::cerr << "Session allocation failed for " << scenario << std::endl;
        return false;
    }
    constexpr uint32_t graphId = 0;
    if (session->AddGraph(graphId, graph, options) != ge::SUCCESS) {
        std::cerr << "AddGraph failed for " << scenario << ": " << ge::GEGetErrorMsgV2().GetString() << std::endl;
        return false;
    }

    size_t passed = 0;
    for (const auto& shape : concreteShapes) {
        std::cout << "Run concrete shape " << ShapeString(shape) << std::endl;
        vector<ge::Tensor> feeds = MakeFeeds(shape);
        vector<ge::Tensor> outputs;
        if (session->RunGraph(graphId, feeds, outputs) != ge::SUCCESS || !VerifyOutputs(shape, outputs)) {
            std::cerr << "Verification failed for " << scenario << " shape " << ShapeString(shape) << ": "
                      << ge::GEGetErrorMsgV2().GetString() << std::endl;
            continue;
        }
        ++passed;
        std::cout << "Shape, dtype and values PASSED for " << ShapeString(shape) << std::endl;
    }
    std::cout << "Scenario " << scenario << " summary: " << passed << "/" << concreteShapes.size() << " passed"
              << std::endl;
    return passed == concreteShapes.size();
}
} // namespace

int main()
{
    std::map<ge::AscendString, ge::AscendString> options = {
        {"ge.exec.deviceId", "0"},
        {"ge.graphRunMode", "1"},
    };
    if (ge::GEInitialize(options) != ge::SUCCESS) {
        std::cerr << "GEInitialize failed: " << ge::GEGetErrorMsgV2().GetString() << std::endl;
        return kFailure;
    }

    bool passed = true;
    passed &= RunScenario("unknown_dim_minus_1", {-1, -1}, {{4, 2}, {1, 8}, {3, 5}});
    passed &= RunScenario("unknown_rank_minus_2", {-2}, {{8}, {4, 2}, {2, 3, 4}});

    if (ge::GEFinalize() != ge::SUCCESS) {
        std::cerr << "GEFinalize failed: " << ge::GEGetErrorMsgV2().GetString() << std::endl;
        return kFailure;
    }
    if (!passed) {
        std::cerr << "InplaceApplyAdadelta dynamic GEIR verification failed" << std::endl;
        return kFailure;
    }
    std::cout << "InplaceApplyAdadelta dynamic GEIR verification PASSED (-1 and -2)" << std::endl;
    return kSuccess;
}
