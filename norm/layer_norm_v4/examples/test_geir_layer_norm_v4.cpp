/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_geir_layer_norm_v4.cpp
 * \brief GE graph construction sample for LayerNormV4.
 */

#include <cmath>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <map>
#include <new>
#include <string>
#include <vector>

#include "array_ops.h"
#include "ge_api.h"
#include "ge_api_types.h"
#include "graph.h"
#include "tensor.h"
#include "types.h"
#include "../op_graph/layer_norm_v4_proto.h"

#define FAILED (-1)
#define SUCCESS 0

using namespace ge;
using std::vector;

namespace {
bool CheckGeStatus(const std::string& apiName, uint32_t status)
{
    if (status == GRAPH_SUCCESS) {
        return true;
    }
    const AscendString errorMessage = GEGetErrorMsgV2();
    const std::string detail = errorMessage.GetString() == nullptr ? "" : errorMessage.GetString();
    std::printf("[ERROR] %s failed, status=%u, error=%s\n", apiName.c_str(), status, detail.c_str());
    return false;
}

int32_t GenerateData(const vector<int64_t>& shape, DataType dtype, double value, TensorDesc& desc, Tensor& tensor)
{
    int64_t elementCount = 1;
    for (const int64_t dim : shape) {
        if (dim <= 0) {
            std::printf("[ERROR] Input dimensions must be positive.\n");
            return FAILED;
        }
        elementCount *= dim;
    }
    desc.SetRealDimCnt(shape.size());
    if (!CheckGeStatus("Tensor::SetTensorDesc", tensor.SetTensorDesc(desc))) {
        return FAILED;
    }
    if (dtype == DT_FLOAT) {
        vector<float> data(elementCount, static_cast<float>(value));
        return CheckGeStatus("Tensor::SetData",
                             tensor.SetData(reinterpret_cast<uint8_t*>(data.data()), data.size() * sizeof(float))) ?
                   SUCCESS :
                   FAILED;
    }
    if (dtype == DT_INT32) {
        vector<int32_t> data(elementCount, static_cast<int32_t>(value));
        return CheckGeStatus("Tensor::SetData",
                             tensor.SetData(reinterpret_cast<uint8_t*>(data.data()), data.size() * sizeof(int32_t))) ?
                   SUCCESS :
                   FAILED;
    }
    return FAILED;
}

#define ADD_INPUT(index, inputName, inputDtype, inputShape, inputValue)                                            \
    vector<int64_t> input##index##Shape = inputShape;                                                              \
    auto input##index##Op = op::Data("input_" #index).set_attr_index((index) - 1);                                 \
    TensorDesc input##index##Desc(Shape(input##index##Shape), FORMAT_ND, inputDtype);                              \
    input##index##Desc.SetPlacement(kPlacementHost);                                                               \
    Tensor input##index##Tensor;                                                                                   \
    if (GenerateData(input##index##Shape, inputDtype, inputValue, input##index##Desc, input##index##Tensor) !=     \
        SUCCESS) {                                                                                                 \
        return FAILED;                                                                                             \
    }                                                                                                              \
    if (!CheckGeStatus("Data::update_input_desc_x", input##index##Op.update_input_desc_x(input##index##Desc))) {   \
        return FAILED;                                                                                             \
    }                                                                                                              \
    if (!CheckGeStatus("Data::update_output_desc_y", input##index##Op.update_output_desc_y(input##index##Desc))) { \
        return FAILED;                                                                                             \
    }                                                                                                              \
    if (!CheckGeStatus("Operator::update_input_desc_" #inputName,                                                  \
                       node.update_input_desc_##inputName(input##index##Desc))) {                                  \
        return FAILED;                                                                                             \
    }                                                                                                              \
    node.set_input_##inputName(input##index##Op);                                                                  \
    inputTensors.push_back(input##index##Tensor);                                                                  \
    inputOps.push_back(input##index##Op);                                                                          \
    if (!CheckGeStatus("Graph::AddOp", graph.AddOp(input##index##Op))) {                                           \
        return FAILED;                                                                                             \
    }

#define SET_OUTPUT(outputName, outputDtype, outputShape)                          \
    TensorDesc outputName##Desc(Shape(outputShape), FORMAT_ND, outputDtype);      \
    if (!CheckGeStatus("Operator::update_output_desc_" #outputName,               \
                       node.update_output_desc_##outputName(outputName##Desc))) { \
        return FAILED;                                                            \
    }

int32_t BuildGraph(Graph& graph, vector<Tensor>& inputTensors, vector<Operator>& inputOps, vector<Operator>& outputOps)
{
    auto node = op::LayerNormV4("layer_norm_v4");
    vector<int64_t> xShape = {2, 3, 4};
    vector<int64_t> normalizedShapeTensorShape = {1};
    vector<int64_t> parameterShape = {4};
    vector<int64_t> statisticShape = {2, 3, 1};

    ADD_INPUT(1, x, DT_FLOAT, xShape, 1.0);
    // Six identical rows [1, 2, 2, 3]: mean=2, variance=0.5.
    const float row[] = {1.0f, 2.0f, 2.0f, 3.0f};
    vector<float> xValues(24);
    for (size_t i = 0; i < xValues.size(); ++i) {
        xValues[i] = row[i % 4];
    }
    if (!CheckGeStatus("Tensor::SetData(x)", inputTensors[0].SetData(reinterpret_cast<uint8_t*>(xValues.data()),
                                                                     xValues.size() * sizeof(float)))) {
        return FAILED;
    }
    // normalized_shape is a one-element Tensor whose value is 4.
    ADD_INPUT(2, normalized_shape, DT_INT32, normalizedShapeTensorShape, 4);
    ADD_INPUT(3, gamma, DT_FLOAT, parameterShape, 2.0);
    ADD_INPUT(4, beta, DT_FLOAT, parameterShape, 3.0);
    node.set_attr_epsilon(0.5f);

    SET_OUTPUT(y, DT_FLOAT, xShape);
    SET_OUTPUT(mean, DT_FLOAT, statisticShape);
    SET_OUTPUT(rstd, DT_FLOAT, statisticShape);
    outputOps.push_back(node);
    return SUCCESS;
}

// These examples use simple FP32 inputs, so every output has a simple
// analytically known value. Check all elements, not only the printed preview.
bool CheckOutput(const Tensor& tensor, const std::string& name, const vector<int64_t>& shape,
                 const vector<float>& expectedPattern)
{
    const auto desc = tensor.GetTensorDesc();
    size_t count = 1;
    for (const int64_t dim : shape) {
        count *= static_cast<size_t>(dim);
    }
    if (desc.GetShape().GetDims() != shape || desc.GetDataType() != DT_FLOAT || desc.GetFormat() != FORMAT_ND ||
        tensor.GetSize() != count * sizeof(float) || tensor.GetData() == nullptr) {
        std::printf("[CHECK] %s FAIL: unexpected shape, dtype, format, or data size\n", name.c_str());
        return false;
    }
    vector<float> values(count);
    std::memcpy(values.data(), tensor.GetData(), count * sizeof(float));
    if (expectedPattern.empty() || count % expectedPattern.size() != 0) {
        std::printf("[CHECK] %s FAIL: invalid expected pattern\n", name.c_str());
        return false;
    }
    size_t mismatches = 0;
    for (size_t i = 0; i < count; ++i) {
        const float expected = expectedPattern[i % expectedPattern.size()];
        const float tolerance = 1e-4f + 1e-5f * std::fabs(expected);
        if (!std::isfinite(values[i]) || std::fabs(values[i] - expected) > tolerance) {
            if (mismatches == 0) {
                std::printf("[CHECK] %s[%zu]=%.9g expected=%.9g tolerance=%.9g\n", name.c_str(), i, values[i], expected,
                            tolerance);
            }
            ++mismatches;
        }
    }
    std::printf("[CHECK] %s first values=[", name.c_str());
    for (size_t i = 0; i < count && i < 4; ++i) {
        std::printf("%s%.9g", i == 0 ? "" : ", ", values[i]);
    }
    std::printf("] expected pattern=[");
    for (size_t i = 0; i < expectedPattern.size(); ++i) {
        std::printf("%s%.9g", i == 0 ? "" : ", ", expectedPattern[i]);
    }
    std::printf("], checked=%zu, mismatches=%zu: %s\n", count, mismatches, mismatches == 0 ? "PASS" : "FAIL");
    return mismatches == 0;
}

int32_t ValidateOutputs(const vector<Tensor>& outputs)
{
    if (outputs.size() != 3) {
        std::printf("[CHECK] FAIL: expected 3 outputs, got %zu\n", outputs.size());
        return FAILED;
    }
    bool ok = true;
    // mean=2, variance=0.5, epsilon=0.5 -> rstd=1.
    // gamma=2, beta=3 -> y=(x-2)*2+3=[1,3,3,5] per row.
    ok = CheckOutput(outputs[0], "y", {2, 3, 4}, {1.0f, 3.0f, 3.0f, 5.0f}) && ok;
    ok = CheckOutput(outputs[1], "mean", {2, 3, 1}, {2.0f}) && ok;
    ok = CheckOutput(outputs[2], "rstd", {2, 3, 1}, {1.0f}) && ok;
    std::printf("[CHECK] total: %s\n", ok ? "PASS" : "FAIL");
    return ok ? SUCCESS : FAILED;
}

int32_t RunGraph(Graph& graph, const vector<Tensor>& inputTensors)
{
    std::map<AscendString, AscendString> buildOptions;
    Session* session = new (std::nothrow) Session(buildOptions);
    if (session == nullptr) {
        std::printf("[ERROR] Session allocation failed.\n");
        return FAILED;
    }

    constexpr uint32_t graphId = 0;
    std::map<AscendString, AscendString> graphOptions;
    Status ret = session->AddGraph(graphId, graph, graphOptions);
    if (!CheckGeStatus("Session::AddGraph", ret)) {
        delete session;
        return FAILED;
    }

    vector<Tensor> outputTensors;
    ret = session->RunGraph(graphId, inputTensors, outputTensors);
    if (CheckGeStatus("Session::RunGraph", ret)) {
        std::printf("LayerNormV4 graph run success, output count: %zu\n", outputTensors.size());
    }
    const int32_t result = ret == SUCCESS ? ValidateOutputs(outputTensors) : FAILED;
    delete session;
    return result;
}
} // namespace

int main()
{
    std::map<AscendString, AscendString> globalOptions = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    if (!CheckGeStatus("GEInitialize", GEInitialize(globalOptions))) {
        return FAILED;
    }

    Graph graph("layer_norm_v4_graph");
    vector<Tensor> inputTensors;
    vector<Operator> inputOps;
    vector<Operator> outputOps;
    int32_t ret = BuildGraph(graph, inputTensors, inputOps, outputOps);
    if (ret == SUCCESS) {
        graph.SetInputs(inputOps).SetOutputs(outputOps);
        ret = RunGraph(graph, inputTensors);
    }

    if (!CheckGeStatus("GEFinalize", GEFinalize())) {
        return FAILED;
    }
    return ret;
}
