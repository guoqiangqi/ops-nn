/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_geir_l2_loss.cpp
 * \brief GEIR graph call example for L2Loss operator.
 */

#include <iostream>
#include <fstream>
#include <string.h>
#include <stdint.h>
#include <vector>
#include <string>
#include <map>
#include <cmath>
#include "assert.h"

#include "graph.h"
#include "types.h"
#include "tensor.h"
#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "array_ops.h"
#include "ge_ir_build.h"

#include "../op_graph/l2_loss_proto.h"

#define FAILED -1
#define SUCCESS 0

using namespace ge;
using std::map;
using std::string;
using std::vector;

string GetTime()
{
    time_t timep;
    time(&timep);
    char tmp[64];
    strftime(tmp, sizeof(tmp), "%Y-%m-%d %H:%M:%S,000", localtime(&timep));
    return tmp;
}

uint32_t GetDataTypeSize(DataType dt)
{
    if (dt == ge::DT_FLOAT)
        return 4;
    if (dt == ge::DT_FLOAT16 || dt == ge::DT_BF16)
        return 2;
    if (dt == ge::DT_INT32 || dt == ge::DT_UINT32)
        return 4;
    if (dt == ge::DT_INT64 || dt == ge::DT_UINT64)
        return 8;
    if (dt == ge::DT_INT8 || dt == ge::DT_UINT8)
        return 1;
    return 4;
}

static int32_t GenInputDataFp32(vector<int64_t> shapes, Tensor& input_tensor, TensorDesc& input_tensor_desc,
                                const vector<float>& values)
{
    input_tensor_desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (uint32_t i = 0; i < shapes.size(); i++)
        size *= shapes[i];
    uint32_t data_len = size * 4;
    float* pData = new (std::nothrow) float[size];
    for (size_t i = 0; i < size; ++i)
        *(pData + i) = values[i % values.size()];
    input_tensor = Tensor(input_tensor_desc, (uint8_t*)pData, data_len);
    return SUCCESS;
}

int CreateOppInGraph(DataType inDtype, std::vector<ge::Tensor>& input, std::vector<Operator>& inputs,
                     std::vector<Operator>& outputs, Graph& graph)
{
    Status ret = SUCCESS;
    auto l2LossOp = op::L2Loss("l2Loss1");
    std::vector<int64_t> shape = {4, 4};

    // Define input x as Data (placeholder) node
    auto dataX = op::Data("input0");
    TensorDesc descX(ge::Shape(shape), FORMAT_ND, inDtype);
    descX.SetPlacement(ge::kPlacementHost);
    descX.SetFormat(FORMAT_ND);
    Tensor tensorX;
    // Use known values for CPU verification: 1.0, 2.0, 3.0, 4.0 repeating
    vector<float> xValues = {1.0f, 2.0f, 3.0f, 4.0f};
    ret = GenInputDataFp32(shape, tensorX, descX, xValues);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [GEIR]: Generate input data failed\n", GetTime().c_str());
        return FAILED;
    }
    dataX.update_input_desc_x(descX);
    dataX.update_output_desc_y(descX);
    input.push_back(tensorX);
    graph.AddOp(dataX);
    l2LossOp.set_input_x(dataX);
    inputs.push_back(dataX);

    // Define output y: scalar (0-dim) shape
    vector<int64_t> scalarShape;
    TensorDesc descY(ge::Shape(scalarShape), FORMAT_ND, inDtype);
    l2LossOp.update_output_desc_y(descY);

    outputs.push_back(l2LossOp);
    return SUCCESS;
}

int main(int argc, char* argv[])
{
    const char* graph_name = "tc_ge_l2_loss";
    Graph graph(graph_name);
    std::vector<ge::Tensor> input;

    printf("%s - INFO - [GEIR]: Start GEInitialize\n", GetTime().c_str());
    std::map<AscendString, AscendString> global_options = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(global_options);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [GEIR]: GEInitialize failed\n", GetTime().c_str());
        return FAILED;
    }

    std::vector<Operator> inputs{};
    std::vector<Operator> outputs{};
    DataType inDtype = DT_FLOAT;

    ret = CreateOppInGraph(inDtype, input, inputs, outputs, graph);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [GEIR]: CreateOppInGraph failed\n", GetTime().c_str());
        return FAILED;
    }

    if (!inputs.empty() && !outputs.empty()) {
        graph.SetInputs(inputs).SetOutputs(outputs);
    }

    std::map<AscendString, AscendString> build_options = {};
    printf("%s - INFO - [GEIR]: Creating session\n", GetTime().c_str());
    ge::Session* session = new Session(build_options);
    if (session == nullptr) {
        printf("%s - ERROR - [GEIR]: Create session failed\n", GetTime().c_str());
        return FAILED;
    }

    std::map<AscendString, AscendString> graph_options = {};
    uint32_t graph_id = 0;
    ret = session->AddGraph(graph_id, graph, graph_options);
    printf("%s - INFO - [GEIR]: AddGraph done, running...\n", GetTime().c_str());

    std::vector<ge::Tensor> output;
    ret = session->RunGraph(graph_id, input, output);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [GEIR]: RunGraph failed\n", GetTime().c_str());
        ge::AscendString err = ge::GEGetErrorMsgV2();
        printf("GE Error: %s\n", err.GetString());
        ge::AscendString warn = ge::GEGetWarningMsgV2();
        printf("GE Warning: %s\n", warn.GetString());
        delete session;
        GEFinalize();
        return FAILED;
    }
    printf("%s - INFO - [GEIR]: RunGraph success\n", GetTime().c_str());

    // Print results
    for (int i = 0; i < (int)output.size(); i++) {
        auto& t = output[i];
        int64_t sz = t.GetTensorDesc().GetShape().GetShapeSize();
        float* data = static_cast<float*>(t.GetData());
        printf("output[%d] (size=%ld): ", i, sz);
        for (int64_t j = 0; j < sz && j < 8; j++)
            printf("%f ", data[j]);
        printf("\n");
    }

    // CPU verification: L2Loss = 0.5 * sum(x_i^2)
    // Input: 4x4 tensor with repeating values [1.0, 2.0, 3.0, 4.0]
    // sum(x^2) = 4 * (1^2 + 2^2 + 3^2 + 4^2) = 4 * (1+4+9+16) = 4*30 = 120
    // L2Loss = 0.5 * 120 = 60.0
    float cpuExpected = 0.0f;
    vector<float> xValues = {1.0f, 2.0f, 3.0f, 4.0f};
    for (int i = 0; i < 16; i++) {
        float v = xValues[i % 4];
        cpuExpected += v * v;
    }
    cpuExpected *= 0.5f;
    printf("CPU expected (L2Loss): %f\n", cpuExpected);

    bool pass = true;
    if (output.size() >= 1) {
        float* d0 = static_cast<float*>(output[0].GetData());
        if (std::abs(d0[0] - cpuExpected) > 1e-4f) {
            printf("output mismatch: NPU=%f CPU=%f\n", d0[0], cpuExpected);
            pass = false;
        }
    }

    ge::GEFinalize();
    if (pass) {
        printf("\n=== GEIR RESULT: PASS ===\n");
        return SUCCESS;
    } else {
        printf("\n=== GEIR RESULT: FAIL ===\n");
        return FAILED;
    }
}
