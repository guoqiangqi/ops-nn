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
 * @file test_geir_softplus_v2_grad.cpp
 * @brief SoftplusV2Grad static GE IR verification.
 *
 * Build one concrete graph (input_gradients/input_features -> SoftplusV2Grad
 * -> output_backprops) in one GE Session and run it twice: a same-shape case
 * and a broadcast case (grad [1,8] broadcast against features [4,8]).
 * Checks the output shape, dtype and all element values against the CPU golden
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

// CPU golden in double: backprops = (beta*features > threshold) ? gradients
//                                                        : gradients/(1+exp(-beta*features))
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

Feeds MakeFeeds(const ShapeVector& gradShape, const ShapeVector& featShape)
{
    const std::vector<float> gradPattern = {-2.0F, -0.5F, 0.5F, 1.0F, 2.0F, 4.0F, 7.0F, 16.0F};
    const std::vector<float> featPattern = {-8.0F, -1.0F, 0.0F, 0.5F, 3.0F, 25.0F, 30.0F, 100.0F};
    Feeds feeds;
    feeds.gradients = MakePatternInput(ElementCount(gradShape), gradPattern);
    feeds.features = MakePatternInput(ElementCount(featShape), featPattern);
    const ge::TensorDesc gradDesc = MakeTensorDesc(gradShape, true);
    const ge::TensorDesc featDesc = MakeTensorDesc(featShape, true);
    const uint32_t gradBytes = static_cast<uint32_t>(feeds.gradients.size() * sizeof(float));
    const uint32_t featBytes = static_cast<uint32_t>(feeds.features.size() * sizeof(float));
    feeds.tensors.emplace_back(gradDesc, reinterpret_cast<uint8_t*>(feeds.gradients.data()), gradBytes);
    feeds.tensors.emplace_back(featDesc, reinterpret_cast<uint8_t*>(feeds.features.data()), featBytes);
    return feeds;
}

int BuildGraph(const ShapeVector& gradShape, const ShapeVector& featShape, const ShapeVector& outShape,
               ge::Graph& graph)
{
    const ge::TensorDesc gradDesc = MakeTensorDesc(gradShape, false);
    const ge::TensorDesc featDesc = MakeTensorDesc(featShape, false);
    const ge::TensorDesc outDesc = MakeTensorDesc(outShape, false);

    auto gradData = ge::op::Data("softplus_v2_grad_static_gradients").set_attr_index(0);
    gradData.update_input_desc_x(gradDesc);
    gradData.update_output_desc_y(gradDesc);
    graph.AddOp(gradData);

    auto featData = ge::op::Data("softplus_v2_grad_static_features").set_attr_index(1);
    featData.update_input_desc_x(featDesc);
    featData.update_output_desc_y(featDesc);
    graph.AddOp(featData);

    auto op = ge::op::SoftplusV2Grad("softplus_v2_grad_static");
    op.set_input_input_gradients(gradData);
    op.set_input_input_features(featData);
    op.update_input_desc_input_gradients(gradDesc);
    op.update_input_desc_input_features(featDesc);
    op.update_output_desc_output_backprops(outDesc);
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

bool VerifyOutput(const std::vector<ge::Tensor>& outputs, const ShapeVector& gradShape, const ShapeVector& featShape,
                  const ShapeVector& outShape, const Feeds& feeds, const std::string& caseName)
{
    if (outputs.size() != 1U) {
        std::cerr << "Expected exactly one SoftplusV2Grad output, got " << outputs.size() << std::endl;
        return false;
    }

    const ge::Tensor& output = outputs[0];
    const ge::TensorDesc outputDesc = output.GetTensorDesc();
    if (!HasExpectedShape(outputDesc.GetShape(), outShape)) {
        std::cerr << "SoftplusV2Grad output shape mismatch for case " << caseName << std::endl;
        return false;
    }
    if (outputDesc.GetDataType() != ge::DT_FLOAT) {
        std::cerr << "SoftplusV2Grad output dtype mismatch: expected DT_FLOAT, got " << outputDesc.GetDataType()
                  << std::endl;
        return false;
    }

    const int64_t total = ElementCount(outShape);
    const float* actual = reinterpret_cast<const float*>(output.GetData());
    const size_t expectedBytes = static_cast<size_t>(total) * sizeof(float);
    if (actual == nullptr || output.GetSize() != expectedBytes) {
        std::cerr << "SoftplusV2Grad output buffer mismatch: actual bytes=" << output.GetSize()
                  << ", expected bytes=" << expectedBytes << std::endl;
        return false;
    }

    // Broadcast golden: right-align grad/feat dims against outShape; broadcast
    // dim (size 1) contributes stride 0, otherwise C-order stride.
    int64_t gradStride[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int64_t featStride[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int64_t gradAcc = 1;
    int64_t featAcc = 1;
    const int64_t gradPad = static_cast<int64_t>(outShape.size()) - static_cast<int64_t>(gradShape.size());
    const int64_t featPad = static_cast<int64_t>(outShape.size()) - static_cast<int64_t>(featShape.size());
    for (int64_t d = static_cast<int64_t>(outShape.size()) - 1; d >= 0; --d) {
        const int64_t gradDim = (d < gradPad) ? 1 : gradShape[d - gradPad];
        const int64_t featDim = (d < featPad) ? 1 : featShape[d - featPad];
        gradStride[d] = (gradDim == 1) ? 0 : gradAcc;
        featStride[d] = (featDim == 1) ? 0 : featAcc;
        gradAcc *= gradDim;
        featAcc *= featDim;
    }

    for (int64_t index = 0; index < total; ++index) {
        int64_t outCoord[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int64_t rem = index;
        for (int64_t d = static_cast<int64_t>(outShape.size()) - 1; d >= 0; --d) {
            outCoord[d] = rem % outShape[d];
            rem /= outShape[d];
        }
        int64_t gradOffset = 0;
        int64_t featOffset = 0;
        for (size_t d = 0; d < outShape.size(); ++d) {
            gradOffset += outCoord[d] * gradStride[d];
            featOffset += outCoord[d] * featStride[d];
        }
        const double golden = GoldenValue(static_cast<double>(feeds.gradients[static_cast<size_t>(gradOffset)]),
                                          static_cast<double>(feeds.features[static_cast<size_t>(featOffset)]),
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

bool RunCase(ge::Session& session, uint32_t graphId, const ShapeVector& gradShape, const ShapeVector& featShape,
             const ShapeVector& outShape, const std::string& caseName)
{
    ge::Graph graph("softplus_v2_grad_static_graph");
    if (BuildGraph(gradShape, featShape, outShape, graph) != kSuccess) {
        std::cerr << "ERROR: unable to build SoftplusV2Grad static graph for case " << caseName << std::endl;
        return false;
    }
    std::map<ge::AscendString, ge::AscendString> graphOptions;
    ge::Status status = session.AddGraph(graphId, graph, graphOptions);
    if (status != kSuccess) {
        std::cerr << "ERROR: AddGraph failed for case " << caseName << ": " << ge::GEGetErrorMsgV2().GetString()
                  << std::endl;
        return false;
    }
    Feeds feeds = MakeFeeds(gradShape, featShape);
    std::vector<ge::Tensor> outputs;
    status = session.RunGraph(graphId, feeds.tensors, outputs);
    if (status != kSuccess) {
        std::cerr << "ERROR: RunGraph failed for case " << caseName << ": " << ge::GEGetErrorMsgV2().GetString()
                  << std::endl;
        return false;
    }
    if (!VerifyOutput(outputs, gradShape, featShape, outShape, feeds, caseName)) {
        std::cerr << "ERROR: output verification failed for case " << caseName << std::endl;
        return false;
    }
    std::cout << "Shape, dtype and values PASSED for " << ShapesToString({gradShape, featShape}) << std::endl;
    return true;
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

    // Case 1: same-shape [4,8] + [4,8] -> [4,8]
    const bool caseSame = RunCase(*session, 0U, {4, 8}, {4, 8}, {4, 8}, "same_shape");
    // Case 2: broadcast [1,8] + [4,8] -> [4,8]
    const bool caseBroadcast = RunCase(*session, 1U, {1, 8}, {4, 8}, {4, 8}, "broadcast");

    delete session;
    status = ge::GEFinalize();
    if (status != kSuccess) {
        std::cerr << "ERROR: GEFinalize failed" << std::endl;
        return kFailed;
    }

    if (!caseSame || !caseBroadcast) {
        std::cerr << "ERROR: SoftplusV2Grad static GEIR verification did not pass all cases" << std::endl;
        return kFailed;
    }

    std::cout << "SoftplusV2Grad static GEIR verification PASSED" << std::endl;
    return kSuccess;
}
