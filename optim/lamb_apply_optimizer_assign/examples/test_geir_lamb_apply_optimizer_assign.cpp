/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <fstream>
#include <string.h>
#include <stdint.h>
#include <vector>
#include <string>
#include <map>
#include "assert.h"

#include "graph.h"
#include "types.h"
#include "tensor.h"
#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "array_ops.h"
#include "ge_ir_build.h"

#include "nn_other.h"
#include "../op_graph/lamb_apply_optimizer_assign_proto.h"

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
    if (dt == ge::DT_FLOAT) {
        return 4;
    } else if (dt == ge::DT_FLOAT16) {
        return 2;
    }
    return 4;
}

int32_t GenConstData(vector<int64_t> shapes, Tensor& input_tensor, TensorDesc& input_tensor_desc, float value)
{
    input_tensor_desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (uint32_t i = 0; i < shapes.size(); i++) {
        size *= shapes[i];
    }
    uint32_t data_len = size * 4;
    float* pData = new (std::nothrow) float[size];
    for (size_t i = 0; i < size; ++i) {
        *(pData + i) = value;
    }
    input_tensor = Tensor(input_tensor_desc, reinterpret_cast<uint8_t*>(pData), data_len);
    delete[] pData;
    return SUCCESS;
}

#define ADD_INPUT(idx, name, dtype, shape, value)                                                   \
    vector<int64_t> placeholder##idx##_shape = shape;                                               \
    auto placeholder##idx = op::Data("placeholder" #idx).set_attr_index(idx);                       \
    TensorDesc placeholder##idx##_desc = TensorDesc(ge::Shape(placeholder##idx##_shape), FORMAT_ND, dtype); \
    placeholder##idx##_desc.SetPlacement(ge::kPlacementHost);                                       \
    placeholder##idx##_desc.SetFormat(FORMAT_ND);                                                   \
    Tensor tensor_placeholder##idx;                                                                 \
    ret = GenConstData(placeholder##idx##_shape, tensor_placeholder##idx, placeholder##idx##_desc, value); \
    if (ret != SUCCESS) {                                                                           \
        printf("%s - ERROR - [XIR]: Generate input data failed\n", GetTime().c_str());              \
        return FAILED;                                                                              \
    }                                                                                               \
    placeholder##idx.update_input_desc_x(placeholder##idx##_desc);                                  \
    input.push_back(tensor_placeholder##idx);                                                       \
    graph.AddOp(placeholder##idx);                                                                  \
    op1.set_input_##name(placeholder##idx);                                                         \
    inputs.push_back(placeholder##idx);

#define ADD_OUTPUT(name, dtype, shape)                                                              \
    TensorDesc name##_out_desc = TensorDesc(ge::Shape(shape), FORMAT_ND, dtype);                    \
    op1.update_output_desc_##name(name##_out_desc);

int CreateOppInGraph(
    DataType inDtype, std::vector<ge::Tensor>& input, std::vector<Operator>& inputs, std::vector<Operator>& outputs,
    Graph& graph)
{
    Status ret = SUCCESS;
    auto op1 = op::LambApplyOptimizerAssign("lamb_optimizer1");
    std::vector<int64_t> mainShape = {4, 2};
    std::vector<int64_t> scalarShape = {1};

    // 4 路主张量
    ADD_INPUT(0, grad, inDtype, mainShape, 0.1f);
    ADD_INPUT(1, inputv, inDtype, mainShape, 0.02f);
    ADD_INPUT(2, inputm, inDtype, mainShape, 0.05f);
    ADD_INPUT(3, input3, inDtype, mainShape, 1.0f);
    // 8 路标量
    ADD_INPUT(4, mul0_x, inDtype, scalarShape, 0.9f);
    ADD_INPUT(5, mul1_x, inDtype, scalarShape, 0.1f);
    ADD_INPUT(6, mul2_x, inDtype, scalarShape, 0.999f);
    ADD_INPUT(7, mul3_x, inDtype, scalarShape, 0.001f);
    ADD_INPUT(8, add2_y, inDtype, scalarShape, 1e-6f);
    ADD_INPUT(9, steps, inDtype, scalarShape, 10.0f);
    ADD_INPUT(10, do_use_weight, inDtype, scalarShape, 1.0f);
    ADD_INPUT(11, weight_decay_rate, inDtype, scalarShape, 0.01f);

    // 3 路输出
    ADD_OUTPUT(output0, inDtype, mainShape);
    ADD_OUTPUT(inputv, inDtype, mainShape);
    ADD_OUTPUT(inputm, inDtype, mainShape);

    outputs.push_back(op1);
    return SUCCESS;
}

int main(int argc, char* argv[])
{
    const char* graph_name = "tc_ge_irrun_lamb_optimizer";
    Graph graph(graph_name);
    std::vector<ge::Tensor> input;

    printf("%s - INFO - [XIR]: Start to initialize ge using ge global options\n", GetTime().c_str());
    std::map<AscendString, AscendString> global_options = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(global_options);
    if (ret != SUCCESS) {
        printf("%s - INFO - [XIR]: Initialize ge using ge global options failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Initialize ge using ge global options success\n", GetTime().c_str());

    std::vector<Operator> inputs{};
    std::vector<Operator> outputs{};

    DataType inDtype = DT_FLOAT;

    ret = CreateOppInGraph(inDtype, input, inputs, outputs, graph);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Create graph failed\n", GetTime().c_str());
        return FAILED;
    }

    if (!inputs.empty() && !outputs.empty()) {
        graph.SetInputs(inputs).SetOutputs(outputs);
    }

    std::map<AscendString, AscendString> build_options = {};
    printf("%s - INFO - [XIR]: Start to create ir session using build options\n", GetTime().c_str());
    ge::Session* session = new Session(build_options);
    if (session == nullptr) {
        printf("%s - ERROR - [XIR]: Create ir session using build options failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Create ir session using build options success\n", GetTime().c_str());

    std::map<AscendString, AscendString> graph_options = {};
    uint32_t graph_id = 0;
    ret = session->AddGraph(graph_id, graph, graph_options);
    printf("%s - INFO - [XIR]: Session add ir compute graph success\n", GetTime().c_str());

    std::string file_path = "./dump";
    aclgrphDumpGraph(graph, file_path.c_str(), file_path.length());

    printf("%s - INFO - [XIR]: Start to run ir compute graph\n", GetTime().c_str());
    std::vector<ge::Tensor> output;
    ret = session->RunGraph(graph_id, input, output);
    if (ret != SUCCESS) {
        printf("%s - INFO - [XIR]: Run graph failed\n", GetTime().c_str());
        delete session;
        GEFinalize();
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Session run ir compute graph success\n", GetTime().c_str());

    int output_num = output.size();
    for (int i = 0; i < output_num; i++) {
        std::cout << "output " << i << " dtype : " << output[i].GetTensorDesc().GetDataType() << std::endl;
        int64_t output_shape = output[i].GetTensorDesc().GetShape().GetShapeSize();
        std::cout << "output " << i << " shape size = " << output_shape << std::endl;
    }

    delete session;
    printf("%s - INFO - [XIR]: Start to finalize ir graph session\n", GetTime().c_str());
    ret = ge::GEFinalize();
    if (ret != SUCCESS) {
        printf("%s - INFO - [XIR]: Finalize ir graph session failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Finalize ir graph session success\n", GetTime().c_str());
    return SUCCESS;
}
