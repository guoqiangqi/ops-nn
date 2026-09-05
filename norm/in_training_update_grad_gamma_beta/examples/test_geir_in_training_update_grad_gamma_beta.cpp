/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_geir_in_training_update_grad_gamma_beta.cpp
 * \brief GE graph construction sample for INTrainingUpdateGradGammaBeta (the only call path is
 *        the GE graph). Feeds two constant tensors and checks the dim-0 reduction result.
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

#include "../op_graph/in_training_update_grad_gamma_beta_proto.h"

#define FAILED -1
#define SUCCESS 0
using namespace ge;
using std::map;
using std::string;
using std::vector;

#define LOG_PRINT(message, ...)         \
    do {                                \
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
    if (dt == ge::DT_FLOAT) {
        return 4;
    } else if (dt == ge::DT_FLOAT16) {
        return 2;
    }
    return 4;
}

// Fill a host tensor with a constant float value.
int32_t GenConstData(const vector<int64_t>& shapes, float value, Tensor& input_tensor, TensorDesc& input_tensor_desc,
                     DataType data_type)
{
    input_tensor_desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (uint32_t i = 0; i < shapes.size(); i++) {
        size *= shapes[i];
    }
    uint32_t data_len = size * GetDataTypeSize(data_type);
    float* pData = new (std::nothrow) float[data_len == 0 ? 1 : data_len];
    for (uint32_t i = 0; i < size; ++i) {
        *(pData + i) = value;
    }
    input_tensor = Tensor(input_tensor_desc, reinterpret_cast<uint8_t*>(pData), data_len);
    return SUCCESS;
}

// Add one Data placeholder in NDC1HWC0 format and wire it to the given op input.
// origin 与 storage 同为 NDC1HWC0(6D)直通:若 origin 写 4D NCHW/NHWC,GE 会插 TransData,
// 而 Ascend950 的 opp 没有 NCHW/NHWC<->NDC1HWC0 的 TransData 内核 -> 选引擎失败。
#define ADD_INPUT(idx, opInputName, inShape, inOriShape)                                           \
    vector<int64_t> ph##idx##_shape = inShape;                                                     \
    vector<int64_t> ph##idx##_ori_shape = inOriShape;                                              \
    auto ph##idx = op::Data("ph" + std::string(#idx)).set_attr_index(0);                           \
    TensorDesc ph##idx##_desc = TensorDesc(ge::Shape(ph##idx##_shape), FORMAT_NDC1HWC0, DT_FLOAT); \
    ph##idx##_desc.SetPlacement(ge::kPlacementHost);                                               \
    ph##idx##_desc.SetFormat(FORMAT_NDC1HWC0);                                                     \
    ph##idx##_desc.SetOriginFormat(FORMAT_NCHW);                                                   \
    ph##idx##_desc.SetOriginShape(ge::Shape(ph##idx##_ori_shape));                                 \
    Tensor tensor_ph##idx;                                                                         \
    ret = GenConstData(ph##idx##_shape, INPUT_VALUE, tensor_ph##idx, ph##idx##_desc, DT_FLOAT);    \
    if (ret != SUCCESS) {                                                                          \
        printf("%s - ERROR - [XIR]: Generate input data failed\n", GetTime().c_str());             \
        return FAILED;                                                                             \
    }                                                                                              \
    ph##idx.update_input_desc_x(ph##idx##_desc);                                                   \
    ph##idx.update_output_desc_y(ph##idx##_desc);                                                  \
    input.push_back(tensor_ph##idx);                                                               \
    graph.AddOp(ph##idx);                                                                          \
    op_node.set_input_##opInputName(ph##idx);                                                      \
    inputs.push_back(ph##idx)

#define ADD_OUTPUT(opOutputName, outShape, outOriShape)                                          \
    TensorDesc opOutputName##_desc = TensorDesc(ge::Shape(outShape), FORMAT_NDC1HWC0, DT_FLOAT); \
    opOutputName##_desc.SetOriginFormat(FORMAT_NCHW);                                            \
    opOutputName##_desc.SetOriginShape(ge::Shape(outOriShape));                                  \
    op_node.update_output_desc_##opOutputName(opOutputName##_desc);

// NDC1HWC0 sample shape: N = 4, D = 1, C1 = 2, H = 1, W = 1, C0 = 16 (i.e. 32 channels, C = C1 * C0).
static constexpr int64_t SAMPLE_N = 4; // perf probe: enlarge C1 2->16
static constexpr float INPUT_VALUE = 2.0f;

int CreateOppInGraph(std::vector<ge::Tensor>& input, std::vector<Operator>& inputs, std::vector<Operator>& outputs,
                     Graph& graph)
{
    Status ret = SUCCESS;
    auto op_node = op::INTrainingUpdateGradGammaBeta("in_training_update_grad_gamma_beta_op");

    // res_gamma / res_beta: [N, D, C1, H, W, C0]; outputs: same shape with dim0 (N) reduced to 1.
    // storage: NDC1HWC0 [N,1,C1,1,1,16]; origin: NCHW [N,C,1,1] (public contract; GE inserts TransData)
    std::vector<int64_t> inputShape = {SAMPLE_N, 1, 2, 1, 1, 16};
    std::vector<int64_t> inputOriShape = {SAMPLE_N, 32, 1, 1};
    std::vector<int64_t> outputShape = {1, 1, 2, 1, 1, 16};
    std::vector<int64_t> outputOriShape = {1, 32, 1, 1};

    ADD_INPUT(1, res_gamma, inputShape, inputOriShape);
    ADD_INPUT(2, res_beta, inputShape, inputOriShape);

    ADD_OUTPUT(pd_gamma, outputShape, outputOriShape);
    ADD_OUTPUT(pd_beta, outputShape, outputOriShape);

    outputs.push_back(op_node);
    return SUCCESS;
}

// Both inputs are constant INPUT_VALUE, so every output element must equal N * INPUT_VALUE
// (exact in fp32: equal-value Kahan accumulation keeps the compensation at 0).
int32_t CheckOutput(const std::vector<ge::Tensor>& output)
{
    const float expected = static_cast<float>(SAMPLE_N) * INPUT_VALUE;
    for (size_t idx = 0; idx < output.size(); ++idx) {
        const float* data = reinterpret_cast<const float*>(output[idx].GetData());
        const size_t elemNum = output[idx].GetSize() / sizeof(float);
        if (data == nullptr || elemNum == 0) {
            printf("%s - ERROR - [XIR]: output %zu has no data\n", GetTime().c_str(), idx);
            return FAILED;
        }
        for (size_t i = 0; i < elemNum; ++i) {
            if (data[i] != expected) {
                printf("%s - ERROR - [XIR]: output %zu elem %zu is %f, expected %f\n", GetTime().c_str(), idx, i,
                       data[i], expected);
                return FAILED;
            }
        }
    }
    printf("%s - INFO - [XIR]: output check PASS (all elements equal %f)\n", GetTime().c_str(), expected);
    return SUCCESS;
}

int main(int argc, char* argv[])
{
    const char* graph_name = "tc_ge_irrun_test";
    Graph graph(graph_name);
    std::vector<ge::Tensor> input;

    std::map<AscendString, AscendString> global_options = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(global_options);
    if (ret != SUCCESS) {
        printf("%s - INFO - [XIR]: Initialize ge failed\n", GetTime().c_str());
        return FAILED;
    }

    std::vector<Operator> inputs{};
    std::vector<Operator> outputs{};

    ret = CreateOppInGraph(input, inputs, outputs, graph);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Create graph failed\n", GetTime().c_str());
        return FAILED;
    }

    if (!inputs.empty() && !outputs.empty()) {
        graph.SetInputs(inputs).SetOutputs(outputs);
    }

    std::map<AscendString, AscendString> build_options = {};
    ge::Session* session = new Session(build_options);
    if (session == nullptr) {
        printf("%s - ERROR - [XIR]: Create session failed\n", GetTime().c_str());
        return FAILED;
    }

    std::map<AscendString, AscendString> graph_options = {};
    uint32_t graph_id = 0;
    ret = session->AddGraph(graph_id, graph, graph_options);

    std::string file_path = "./dump";
    aclgrphDumpGraph(graph, file_path.c_str(), file_path.length());

    std::vector<ge::Tensor> output;
    ret = session->RunGraph(graph_id, input, output);
    if (ret != SUCCESS) {
        AscendString err_msg = GEGetErrorMsgV2();
        AscendString warn_msg = GEGetWarningMsgV2();
        printf("%s - INFO - [XIR]: Run graph failed: %s | warn: %s\n", GetTime().c_str(), err_msg.GetString(),
               warn_msg.GetString());
        delete session;
        GEFinalize();
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Session run graph success\n", GetTime().c_str());

    if (CheckOutput(output) != SUCCESS) {
        delete session;
        GEFinalize();
        return FAILED;
    }

    delete session;
    ret = ge::GEFinalize();
    if (ret != SUCCESS) {
        printf("%s - INFO - [XIR]: Finalize failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("PASS\n");
    return SUCCESS;
}
