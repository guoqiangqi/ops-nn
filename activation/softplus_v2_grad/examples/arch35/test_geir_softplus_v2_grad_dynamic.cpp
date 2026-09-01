/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file test_geir_softplus_v2_grad_dynamic.cpp
 * @brief SoftplusV2Grad dynamic-shape and dynamic-rank GE IR verification.
 *
 * Both scenarios reuse one GE Session. Each scenario adds one dynamic graph
 * (AddGraph once) and runs that graph three times with distinct concrete
 * same-shape inputs. Every run checks the only output's shape, dtype and all
 * values against the CPU golden
 *   backprops = (beta * features > threshold) ? gradients
 *             : gradients / (1 + exp(-beta * features))
 * computed in double, per docs/spec.yaml of SoftplusV2Grad.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <new>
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

#include "../../op_graph/softplus_v2_grad_proto.h"

namespace {

constexpr int kSuccess = 0;
constexpr int kFailed = -1;
constexpr float kBeta = 1.0F;
constexpr float kThreshold = 20.0F;
constexpr float kAtol = 1.0e-4F;
constexpr float kRtol = 1.0e-4F;

using ShapeVector = std::vector<int64_t>;
using ShapeCases = std::vector<ShapeVector>;

std::string ShapesToString(const std::vector<ShapeVector>& shapes)
{
    std::string result = "[";
    for (size_t index = 0; index < shapes.size(); ++index) {
        if (index != 0U) {
            result += ",";
        }
        result += "[";
        for (size_t dim = 0; dim < shapes[index].size(); ++dim) {
            if (dim != 0U) {
                result += ",";
            }
            result += std::to_string(shapes[index][dim]);
        }
        result += "]";
    }
    result += "]";
    return result;
}

int64_t ElementCount(const ShapeVector& shape)
{
    int64_t count = 1;
    for (int64_t dim : shape) {
        count *= dim;
    }
    return count;
}

std::vector<float> MakePatternInput(int64_t count, const std::vector<float>& pattern)
{
    std::vector<float> input(static_cast<size_t>(count));
    for (int64_t index = 0; index < count; ++index) {
        input[static_cast<size_t>(index)] = pattern[static_cast<size_t>(index) % pattern.size()];
    }
    return input;
}

double GoldenValue(double grad, double features, double beta, double threshold)
{
    const double scaled = beta * features;
    if (scaled > threshold) {
        return grad;
    }
    return grad / (1.0 + std::exp(-scaled));
}

ge::TensorDesc MakeTensorDesc(const ShapeVector& shape, bool hostPlacement)
{
    ge::TensorDesc desc(ge::Shape(shape), ge::FORMAT_ND, ge::DT_FLOAT);
    if (hostPlacement) {
        desc.SetPlacement(ge::kPlacementHost);
    }
    desc.SetFormat(ge::FORMAT_ND);
    desc.SetRealDimCnt(shape.size());
    return desc;
}

struct Feeds {
    std::vector<float> gradients;
    std::vector<float> features;
    std::vector<ge::Tensor> tensors;
};

Feeds MakeFeeds(const ShapeVector& shape)
{
    const std::vector<float> gradPattern = {-2.0F, -0.5F, 0.5F, 1.0F, 2.0F, 4.0F, 7.0F, 16.0F};
    const std::vector<float> featPattern = {-8.0F, -1.0F, 0.0F, 0.5F, 3.0F, 25.0F, 30.0F, 100.0F};
    Feeds feeds;
    feeds.gradients = MakePatternInput(ElementCount(shape), gradPattern);
    feeds.features = MakePatternInput(ElementCount(shape), featPattern);
    const ge::TensorDesc desc = MakeTensorDesc(shape, true);
    const uint32_t gradBytes = static_cast<uint32_t>(feeds.gradients.size() * sizeof(float));
    const uint32_t featBytes = static_cast<uint32_t>(feeds.features.size() * sizeof(float));
    feeds.tensors.emplace_back(desc, reinterpret_cast<uint8_t*>(feeds.gradients.data()), gradBytes);
    feeds.tensors.emplace_back(desc, reinterpret_cast<uint8_t*>(feeds.features.data()), featBytes);
    return feeds;
}

int BuildGraph(const std::string& scenarioName, const ShapeVector& declaredShape, ge::Graph& graph)
{
    const ge::TensorDesc inputDesc = MakeTensorDesc(declaredShape, false);
    const ge::TensorDesc outputDesc = MakeTensorDesc(declaredShape, false);

    const std::string gradDataName = scenarioName + "_input_gradients";
    auto gradData = ge::op::Data(gradDataName.c_str()).set_attr_index(0);
    gradData.update_input_desc_x(inputDesc);
    gradData.update_output_desc_y(inputDesc);
    graph.AddOp(gradData);

    const std::string featDataName = scenarioName + "_input_features";
    auto featData = ge::op::Data(featDataName.c_str()).set_attr_index(1);
    featData.update_input_desc_x(inputDesc);
    featData.update_output_desc_y(inputDesc);
    graph.AddOp(featData);

    const std::string opName = "softplus_v2_grad_" + scenarioName;
    auto op = ge::op::SoftplusV2Grad(opName.c_str());
    op.set_input_input_gradients(gradData);
    op.set_input_input_features(featData);
    op.update_input_desc_input_gradients(inputDesc);
    op.update_input_desc_input_features(inputDesc);
    op.update_output_desc_output_backprops(outputDesc);
    op.set_attr_beta(kBeta);
    op.set_attr_threshold(kThreshold);
    graph.AddOp(op);

    std::vector<ge::Operator> inputs = {gradData, featData};
    std::vector<ge::Operator> outputs = {op};
    graph.SetInputs(inputs).SetOutputs(outputs);
    return kSuccess;
}

bool HasExpectedShape(const ge::Shape& actual, const ShapeVector& expected)
{
    if (actual.GetDimNum() != expected.size()) {
        return false;
    }
    for (size_t index = 0; index < expected.size(); ++index) {
        if (actual.GetDim(index) != expected[index]) {
            return false;
        }
    }
    return true;
}

bool VerifyOutput(const std::vector<ge::Tensor>& outputs, const ShapeVector& shape, const Feeds& feeds)
{
    if (outputs.size() != 1U) {
        std::cerr << "Expected exactly one SoftplusV2Grad output, got " << outputs.size() << std::endl;
        return false;
    }

    const ge::Tensor& output = outputs[0];
    const ge::TensorDesc outputDesc = output.GetTensorDesc();
    if (!HasExpectedShape(outputDesc.GetShape(), shape)) {
        std::cerr << "SoftplusV2Grad output shape mismatch for " << ShapesToString({shape, shape}) << std::endl;
        return false;
    }
    if (outputDesc.GetDataType() != ge::DT_FLOAT) {
        std::cerr << "SoftplusV2Grad output dtype mismatch: expected DT_FLOAT, got " << outputDesc.GetDataType()
                  << std::endl;
        return false;
    }

    const int64_t total = ElementCount(shape);
    const float* actual = reinterpret_cast<const float*>(output.GetData());
    const size_t expectedBytes = static_cast<size_t>(total) * sizeof(float);
    if (actual == nullptr || output.GetSize() != expectedBytes) {
        std::cerr << "SoftplusV2Grad output buffer mismatch: actual bytes=" << output.GetSize()
                  << ", expected bytes=" << expectedBytes << std::endl;
        return false;
    }

    for (int64_t index = 0; index < total; ++index) {
        const double golden = GoldenValue(static_cast<double>(feeds.gradients[static_cast<size_t>(index)]),
                                          static_cast<double>(feeds.features[static_cast<size_t>(index)]),
                                          static_cast<double>(kBeta), static_cast<double>(kThreshold));
        const float expected = static_cast<float>(golden);
        const float error = std::fabs(actual[index] - expected);
        const float tolerance = kAtol + kRtol * std::fabs(expected);
        if (!std::isfinite(actual[index]) || error > tolerance) {
            std::cerr << "SoftplusV2Grad value mismatch at index " << index << ": actual=" << actual[index]
                      << ", expected=" << expected << ", tolerance=" << tolerance << std::endl;
            return false;
        }
    }
    return true;
}

int RunScenario(ge::Session& session, uint32_t graphId, const std::string& scenarioName,
                const ShapeVector& declaredShape, const ShapeCases& concreteShapes)
{
    std::cout << "Scenario " << scenarioName << ", declared shape " << ShapesToString({declaredShape, declaredShape})
              << std::endl;

    const std::string graphName = "softplus_v2_grad_" + scenarioName + "_graph";
    ge::Graph graph(graphName.c_str());
    if (BuildGraph(scenarioName, declaredShape, graph) != kSuccess) {
        std::cerr << "ERROR: unable to build graph for scenario " << scenarioName << std::endl;
        return kFailed;
    }

    std::map<ge::AscendString, ge::AscendString> graphOptions;
    ge::Status status = session.AddGraph(graphId, graph, graphOptions);
    if (status != kSuccess) {
        std::cerr << "ERROR: AddGraph failed for scenario " << scenarioName << ": " << ge::GEGetErrorMsgV2().GetString()
                  << std::endl;
        return kFailed;
    }

    size_t passed = 0U;
    for (const ShapeVector& shape : concreteShapes) {
        std::cout << "Run concrete shape " << ShapesToString({shape, shape}) << std::endl;
        Feeds feeds = MakeFeeds(shape);
        std::vector<ge::Tensor> outputs;
        status = session.RunGraph(graphId, feeds.tensors, outputs);
        if (status != kSuccess) {
            std::cerr << "ERROR: RunGraph failed for scenario " << scenarioName << ", shape "
                      << ShapesToString({shape, shape}) << ": " << ge::GEGetErrorMsgV2().GetString() << std::endl;
            continue;
        }
        if (!VerifyOutput(outputs, shape, feeds)) {
            std::cerr << "ERROR: output verification failed for scenario " << scenarioName << ", shape "
                      << ShapesToString({shape, shape}) << std::endl;
            continue;
        }

        ++passed;
        std::cout << "Shape, dtype and values PASSED for " << ShapesToString({shape, shape}) << std::endl;
    }

    std::cout << "Scenario " << scenarioName << " summary: " << passed << "/" << concreteShapes.size() << " passed"
              << std::endl;
    return passed == concreteShapes.size() ? kSuccess : kFailed;
}

} // namespace

int main()
{
    std::map<ge::AscendString, ge::AscendString> globalOptions = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    ge::Status status = ge::GEInitialize(globalOptions);
    if (status != kSuccess) {
        std::cerr << "ERROR: GEInitialize failed: " << ge::GEGetErrorMsgV2().GetString() << std::endl;
        return kFailed;
    }

    std::map<ge::AscendString, ge::AscendString> buildOptions;
    ge::Session* session = new (std::nothrow) ge::Session(buildOptions);
    if (session == nullptr) {
        std::cerr << "ERROR: unable to create GE Session" << std::endl;
        (void)ge::GEFinalize();
        return kFailed;
    }

    const int dimResult = RunScenario(*session, 0U, "unknown_dim_minus_1", {-1, -1},
                                      {{4, 2}, {1, 8}, {3, 5}});
    const int rankResult = RunScenario(*session, 1U, "unknown_rank_minus_2", {-2},
                                      {{8}, {4, 2}, {2, 3, 4}});

    delete session;
    session = nullptr;
    status = ge::GEFinalize();
    if (status != kSuccess) {
        std::cerr << "ERROR: GEFinalize failed" << std::endl;
        return kFailed;
    }

    if (dimResult != kSuccess || rankResult != kSuccess) {
        std::cerr << "ERROR: SoftplusV2Grad dynamic GEIR verification did not pass all scenarios" << std::endl;
        return kFailed;
    }

    std::cout << "SoftplusV2Grad dynamic GEIR verification PASSED (-1 and -2)" << std::endl;
    return kSuccess;
}
