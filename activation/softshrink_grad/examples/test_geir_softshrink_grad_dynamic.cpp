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
 * @file test_geir_softshrink_grad_dynamic.cpp
 * @brief GE IR (graph mode) calling example for SoftShrinkGrad with DYNAMIC shape
 *
 * Builds a single-node GE graph (SoftShrinkGrad) with dynamic shape [-2],
 * then tests multiple actual shapes to verify DynamicShapeSupportFlag(true) works.
 *
 * Test shapes:
 *   [16], [256], [1024], [8192], [32768]
 *
 * Graph construction uses [-2] to declare all dimensions as dynamic.
 */

#include <iostream>
#include <fstream>
#include <string.h>
#include <stdint.h>
#include <vector>
#include <string>
#include <map>
#include <ctime>

#include "graph.h"
#include "types.h"
#include "tensor.h"
#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "array_ops.h"
#include "ge_ir_build.h"

#include "../op_graph/softshrink_grad_proto.h"

#define FAILED -1
#define SUCCESS 0

using namespace ge;
using std::map;
using std::string;
using std::vector;

static string GetTime()
{
    time_t timep;
    time(&timep);
    char tmp[64];
    strftime(tmp, sizeof(tmp), "%Y-%m-%d %H:%M:%S,000", localtime(&timep));
    return tmp;
}

// input_grad: fp32, shape (N,), values random
static Tensor MakeGradTensor(const vector<int64_t>& shape, TensorDesc& desc)
{
    desc = TensorDesc(ge::Shape(shape), FORMAT_ND, DT_FLOAT);
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetFormat(FORMAT_ND);
    desc.SetRealDimCnt(shape.size());
    size_t n = 1;
    for (auto d : shape) n *= static_cast<size_t>(d);
    std::vector<float> buf(n);
    for (size_t i = 0; i < n; ++i) {
        buf[i] = 0.5f + 0.1f * static_cast<float>(i % 10);
    }
    return Tensor(desc, reinterpret_cast<uint8_t*>(buf.data()), n * sizeof(float));
}

// input_x: fp32, shape (N,), values random
static Tensor MakeXTensor(const vector<int64_t>& shape, TensorDesc& desc)
{
    desc = TensorDesc(ge::Shape(shape), FORMAT_ND, DT_FLOAT);
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetFormat(FORMAT_ND);
    desc.SetRealDimCnt(shape.size());
    size_t n = 1;
    for (auto d : shape) n *= static_cast<size_t>(d);
    std::vector<float> buf(n);
    for (size_t i = 0; i < n; ++i) {
        buf[i] = 1.0f + 0.2f * static_cast<float>(i % 10);
    }
    return Tensor(desc, reinterpret_cast<uint8_t*>(buf.data()), n * sizeof(float));
}

static int CreateOppInGraph(std::vector<Operator>& inputs, std::vector<Operator>& outputs, Graph& graph)
{
    auto op1 = op::SoftShrinkGrad("SoftShrinkGrad");
    op1.set_attr_lambd(0.5f);

    // input 1: input_grad (fp32, DYNAMIC shape [-2], data index 0)
    vector<int64_t> gradShape = {-2};  // all dimensions dynamic
    TensorDesc gradDesc = TensorDesc(ge::Shape(gradShape), FORMAT_ND, DT_FLOAT);
    gradDesc.SetFormat(FORMAT_ND);
    gradDesc.SetRealDimCnt(gradShape.size());

    auto dataGrad = op::Data("input_grad").set_attr_index(0);
    dataGrad.update_input_desc_x(gradDesc);
    dataGrad.update_output_desc_y(gradDesc);
    graph.AddOp(dataGrad);
    op1.set_input_input_grad(dataGrad);
    op1.update_input_desc_input_grad(gradDesc);
    inputs.push_back(dataGrad);

    // input 2: input_x (fp32, DYNAMIC shape [-2], data index 1)
    vector<int64_t> xShape = {-2};  // all dimensions dynamic
    TensorDesc xDesc = TensorDesc(ge::Shape(xShape), FORMAT_ND, DT_FLOAT);
    xDesc.SetFormat(FORMAT_ND);
    xDesc.SetRealDimCnt(xShape.size());

    auto dataX = op::Data("input_x").set_attr_index(1);
    dataX.update_input_desc_x(xDesc);
    dataX.update_output_desc_y(xDesc);
    graph.AddOp(dataX);
    op1.set_input_input_x(dataX);
    op1.update_input_desc_input_x(xDesc);
    inputs.push_back(dataX);

    // output: output_y (dynamic shape, same as input_grad)
    TensorDesc yDesc = TensorDesc(ge::Shape(gradShape), FORMAT_ND, DT_FLOAT);
    op1.update_output_desc_output_y(yDesc);

    outputs.push_back(op1);
    return SUCCESS;
}

static bool VerifyShape(const vector<int64_t>& expected, const ge::Shape& actual)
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

int main(int argc, char* argv[])
{
    (void)argc;
    (void)argv;
    const char* graph_name = "softshrink_grad_geir_dynamic";

    printf("%s - INFO - [XIR]: Start to initialize ge\n", GetTime().c_str());
    std::map<AscendString, AscendString> global_options = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(global_options);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Initialize ge failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Initialize ge success\n", GetTime().c_str());

    // Create graph with dynamic shape [-2]
    Graph graph(graph_name);
    std::vector<Operator> inputs{};
    std::vector<Operator> outputs{};
    ret = static_cast<Status>(CreateOppInGraph(inputs, outputs, graph));
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Create graph failed\n", GetTime().c_str());
        GEFinalize();
        return FAILED;
    }
    graph.SetInputs(inputs).SetOutputs(outputs);

    std::map<AscendString, AscendString> build_options = {};
    printf("%s - INFO - [XIR]: Start to create session\n", GetTime().c_str());
    ge::Session* session = new Session(build_options);
    if (session == nullptr) {
        printf("%s - ERROR - [XIR]: Create session failed\n", GetTime().c_str());
        GEFinalize();
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Create session success\n", GetTime().c_str());

    std::map<AscendString, AscendString> graph_options = {};
    uint32_t graph_id = 0;
    ret = session->AddGraph(graph_id, graph, graph_options);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Add graph failed\n", GetTime().c_str());
        ge::AscendString error_msg = ge::GEGetErrorMsgV2();
        std::cout << "Error message: " << error_msg.GetString() << std::endl;
        delete session;
        GEFinalize();
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Add graph success (dynamic shape [-2])\n", GetTime().c_str());

    // Test multiple shapes
    vector<vector<int64_t>> test_shapes = {
        {16},
        {256},
        {1024},
        {8192},
        {32768}
    };

    int pass_count = 0;
    int fail_count = 0;

    for (size_t t = 0; t < test_shapes.size(); ++t) {
        const auto& shape = test_shapes[t];
        printf("\n%s - INFO - [XIR]: Testing shape [%ld]\n",
               GetTime().c_str(), shape[0]);

        // Prepare feeds for this shape
        std::vector<ge::Tensor> feeds{};
        TensorDesc gradDesc;
        Tensor gradTensor = MakeGradTensor(shape, gradDesc);
        feeds.push_back(gradTensor);

        TensorDesc xDesc;
        Tensor xTensor = MakeXTensor(shape, xDesc);
        feeds.push_back(xTensor);

        // Run graph
        std::vector<ge::Tensor> output;
        ret = session->RunGraph(graph_id, feeds, output);
        if (ret != SUCCESS) {
            printf("%s - ERROR - [XIR]: Run graph failed for shape [%ld]\n",
                   GetTime().c_str(), shape[0]);
            ge::AscendString error_msg = ge::GEGetErrorMsgV2();
            std::cout << "Error message: " << error_msg.GetString() << std::endl;
            fail_count++;
            continue;
        }

        // Verify output shape
        if (output.size() != 1) {
            printf("%s - ERROR - [XIR]: Expected 1 output, got %d\n",
                   GetTime().c_str(), static_cast<int>(output.size()));
            fail_count++;
            continue;
        }

        auto out_shape = output[0].GetTensorDesc().GetShape();
        std::cout << "  Output shape = [";
        for (size_t k = 0; k < out_shape.GetDimNum(); ++k) {
            std::cout << out_shape.GetDim(k) << (k + 1 < out_shape.GetDimNum() ? "," : "");
        }
        std::cout << "], dtype = " << output[0].GetTensorDesc().GetDataType() << std::endl;

        if (VerifyShape(shape, out_shape)) {
            printf("%s - INFO - [XIR]: Shape [%ld] verification PASSED\n",
                   GetTime().c_str(), shape[0]);
            pass_count++;
        } else {
            printf("%s - ERROR - [XIR]: Shape [%ld] verification FAILED (mismatch)\n",
                   GetTime().c_str(), shape[0]);
            fail_count++;
        }
    }

    printf("\n%s - INFO - [XIR]: Dynamic shape test summary: %d/%d passed\n",
           GetTime().c_str(), pass_count, static_cast<int>(test_shapes.size()));

    delete session;
    ret = ge::GEFinalize();
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Finalize failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Finalize success\n", GetTime().c_str());

    if (fail_count > 0) {
        printf("\n%s - ERROR - [XIR]: Dynamic shape verification FAILED (%d failures)\n",
               GetTime().c_str(), fail_count);
        return FAILED;
    }

    printf("\n%s - INFO - [XIR]: Dynamic shape verification PASSED (all %d shapes)\n",
           GetTime().c_str(), pass_count);
    return SUCCESS;
}
