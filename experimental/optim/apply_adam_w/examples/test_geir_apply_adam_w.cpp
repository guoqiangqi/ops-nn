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
 * \file test_geir_apply_adam_w.cpp
 * \brief GE IR runner example for ApplyAdamW (experimental/optim).
 *
 * Runs a simple shape={4,4} test with DT_FLOAT to verify the operator end-to-end.
 *
 * Inputs:
 *   var=1.0, m=0.0, v=0.0  (shape {4,4})
 *   beta1_power=0.9, beta2_power=0.999, lr=0.001, weight_decay=0.01,
 *   beta1=0.9, beta2=0.999, epsilon=1e-8  (shape {1})
 *   grad=0.5  (shape {4,4})
 *   amsgrad=false, maximize=false
 *
 * Expected results (float32):
 *   m_out   ≈ 0.050000
 *   v_out   ≈ 0.000250
 *   var_out ≈ 0.999246
 *
 * Usage:
 *   ./test_geir_apply_adam_w          # float32 (default)
 *   ./test_geir_apply_adam_w fp16     # float16
 *   ./test_geir_apply_adam_w bf16     # bfloat16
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

#include "experiment_ops.h"
#include "nn_other.h"
#include "../op_graph/apply_adam_w_proto.h"

#define FAILED  -1
#define SUCCESS  0

using namespace ge;
using std::map;
using std::string;
using std::vector;

#define LOG_PRINT(message, ...)     \
  do {                              \
    printf(message, ##__VA_ARGS__); \
  } while (0)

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
    if (dt == ge::DT_FLOAT)   return 4;
    if (dt == ge::DT_FLOAT16) return 2;
    if (dt == ge::DT_BF16)    return 2;
    if (dt == ge::DT_INT32)   return 4;
    if (dt == ge::DT_INT64)   return 8;
    return 1;
}

int32_t GenFloatData(const vector<int64_t>& shapes, Tensor& tensor, TensorDesc& desc, float value)
{
    desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (uint32_t i = 0; i < shapes.size(); i++) size *= static_cast<size_t>(shapes[i]);
    uint32_t data_len = static_cast<uint32_t>(size) * 4;
    float* pData = new (std::nothrow) float[size];
    if (pData == nullptr) return FAILED;
    for (size_t i = 0; i < size; ++i) pData[i] = value;
    tensor = Tensor(desc, (uint8_t*)pData, data_len);
    delete[] pData;
    return SUCCESS;
}

int32_t WriteDataToFile(const string& bin_file, uint64_t data_size, uint8_t* inputData)
{
    FILE* fp = fopen(bin_file.c_str(), "wb");
    if (fp == nullptr) return FAILED;
    fwrite(inputData, sizeof(uint8_t), data_size, fp);
    fclose(fp);
    return SUCCESS;
}

// Helper: create a Data placeholder op, fill it with a constant float value,
// and connect it to the specified input of applyAdamW1.
// inputIndex: unique integer suffix for naming (avoids name collisions)
// setInputFn: lambda that wires the placeholder to the op input
template <typename SetInputFn>
int32_t AddInput(int inputIndex, DataType inDtype, const vector<int64_t>& shape, float fillVal,
                 vector<ge::Tensor>& inputData, vector<Operator>& inputOps,
                 Graph& graph, SetInputFn setInputFn)
{
    string name = "placeholder" + std::to_string(inputIndex);
    auto placeholder = op::Data(name.c_str()).set_attr_index(inputIndex);
    TensorDesc desc(ge::Shape(shape), FORMAT_ND, inDtype);
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetFormat(FORMAT_ND);
    Tensor tensor;
    if (GenFloatData(shape, tensor, desc, fillVal) != SUCCESS) {
        printf("%s - ERROR: GenFloatData failed for input %d\n", GetTime().c_str(), inputIndex);
        return FAILED;
    }
    placeholder.update_input_desc_x(desc);
    placeholder.update_output_desc_y(desc);
    inputData.push_back(tensor);
    graph.AddOp(placeholder);
    inputOps.push_back(placeholder);
    setInputFn(placeholder);
    return SUCCESS;
}

int CreateOppInGraph(DataType inDtype, vector<ge::Tensor>& inputData,
                     vector<Operator>& inputOps, vector<Operator>& outputOps, Graph& graph)
{
    auto applyAdamW1 = op::ApplyAdamW("applyAdamW1");
    applyAdamW1.SetAttr("amsgrad",  false);
    applyAdamW1.SetAttr("maximize", false);

    vector<int64_t> varShape    = {4, 4};
    vector<int64_t> scalarShape = {1};

    // Index assignments match OpDef order:
    //  0=var, 1=m, 2=v, 3=beta1_power, 4=beta2_power, 5=lr, 6=weight_decay,
    //  7=beta1, 8=beta2, 9=epsilon, 10=grad
    if (AddInput(0, inDtype, varShape,    1.0f, inputData, inputOps, graph,
                 [&](auto& p){ applyAdamW1.set_input_var(p); })          != SUCCESS) return FAILED;
    if (AddInput(1, inDtype, varShape,    0.0f, inputData, inputOps, graph,
                 [&](auto& p){ applyAdamW1.set_input_m(p); })            != SUCCESS) return FAILED;
    if (AddInput(2, inDtype, varShape,    0.0f, inputData, inputOps, graph,
                 [&](auto& p){ applyAdamW1.set_input_v(p); })            != SUCCESS) return FAILED;
    if (AddInput(3, inDtype, scalarShape, 0.9f, inputData, inputOps, graph,
                 [&](auto& p){ applyAdamW1.set_input_beta1_power(p); })  != SUCCESS) return FAILED;
    if (AddInput(4, inDtype, scalarShape, 0.999f, inputData, inputOps, graph,
                 [&](auto& p){ applyAdamW1.set_input_beta2_power(p); })  != SUCCESS) return FAILED;
    if (AddInput(5, inDtype, scalarShape, 0.001f, inputData, inputOps, graph,
                 [&](auto& p){ applyAdamW1.set_input_lr(p); })           != SUCCESS) return FAILED;
    if (AddInput(6, inDtype, scalarShape, 0.01f, inputData, inputOps, graph,
                 [&](auto& p){ applyAdamW1.set_input_weight_decay(p); }) != SUCCESS) return FAILED;
    if (AddInput(7, inDtype, scalarShape, 0.9f, inputData, inputOps, graph,
                 [&](auto& p){ applyAdamW1.set_input_beta1(p); })        != SUCCESS) return FAILED;
    if (AddInput(8, inDtype, scalarShape, 0.999f, inputData, inputOps, graph,
                 [&](auto& p){ applyAdamW1.set_input_beta2(p); })        != SUCCESS) return FAILED;
    if (AddInput(9, inDtype, scalarShape, 1e-8f, inputData, inputOps, graph,
                 [&](auto& p){ applyAdamW1.set_input_epsilon(p); })      != SUCCESS) return FAILED;
    if (AddInput(10, inDtype, varShape,   0.5f, inputData, inputOps, graph,
                 [&](auto& p){ applyAdamW1.set_input_grad(p); })         != SUCCESS) return FAILED;

    outputOps.push_back(applyAdamW1);
    return SUCCESS;
}

int main(int argc, char* argv[])
{
    const char* graph_name = "tc_ge_apply_adam_w";
    Graph graph(graph_name);
    vector<ge::Tensor> inputData;

    printf("%s - INFO - [XIR]: Start to initialize GE\n", GetTime().c_str());
    map<AscendString, AscendString> global_options = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(global_options);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: GEInitialize failed\n", GetTime().c_str());
        return FAILED;
    }

    vector<Operator> inputOps{};
    vector<Operator> outputOps{};

    // Default dtype: DT_FLOAT; pass "fp16" or "bf16" as argv[1]
    DataType inDtype = DT_FLOAT;
    if (argc > 1 && std::string(argv[1]) == "fp16") {
        inDtype = DT_FLOAT16;
    } else if (argc > 1 && std::string(argv[1]) == "bf16") {
        inDtype = DT_BF16;
    }
    printf("Using dtype: %d\n", static_cast<int>(inDtype));

    ret = CreateOppInGraph(inDtype, inputData, inputOps, outputOps, graph);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: CreateOppInGraph failed\n", GetTime().c_str());
        return FAILED;
    }

    if (!inputOps.empty() && !outputOps.empty()) {
        graph.SetInputs(inputOps).SetOutputs(outputOps);
    }

    map<AscendString, AscendString> build_options{};
    ge::Session* session = new Session(build_options);
    if (session == nullptr) {
        printf("%s - ERROR - [XIR]: Create session failed\n", GetTime().c_str());
        return FAILED;
    }

    map<AscendString, AscendString> graph_options{};
    uint32_t graph_id = 0;
    ret = session->AddGraph(graph_id, graph, graph_options);

    std::string dump_path = "./dump";
    aclgrphDumpGraph(graph, dump_path.c_str(), dump_path.length());

    printf("%s - INFO - [XIR]: Running graph\n", GetTime().c_str());
    vector<ge::Tensor> output;
    ret = session->RunGraph(graph_id, inputData, output);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: RunGraph failed\n", GetTime().c_str());
        delete session;
        GEFinalize();
        return FAILED;
    }

    // Outputs: var_out (idx=0), m_out (idx=1), v_out (idx=2)
    const char* output_names[] = {"var_out", "m_out", "v_out"};
    const float expected[]     = {0.999246f, 0.050000f, 0.000250f};
    int output_num = static_cast<int>(output.size());
    for (int i = 0; i < output_num && i < 3; i++) {
        string output_file = string("./apply_adam_w_output_") + output_names[i] + ".bin";
        uint8_t* output_data_i = output[i].GetData();
        int64_t output_shape = output[i].GetTensorDesc().GetShape().GetShapeSize();
        uint32_t data_size = static_cast<uint32_t>(output_shape) *
                             GetDataTypeSize(output[i].GetTensorDesc().GetDataType());
        WriteDataToFile(output_file, data_size, output_data_i);
        printf("\n[Output %d: %s] shape_size=%ld (expect ≈ %f)\n",
               i, output_names[i], output_shape, expected[i]);
        float* resultData = reinterpret_cast<float*>(output_data_i);
        for (int64_t j = 0; j < output_shape && j < 8; j++) {
            LOG_PRINT("  result[%ld] = %f\n", j, resultData[j]);
        }
    }

    ge::AscendString error_msg = ge::GEGetErrorMsgV2();
    std::string error_str(error_msg.GetString());
    if (!error_str.empty()) std::cout << "Error: " << error_str << std::endl;

    delete session;
    ret = ge::GEFinalize();
    return (ret == SUCCESS) ? SUCCESS : FAILED;
}
