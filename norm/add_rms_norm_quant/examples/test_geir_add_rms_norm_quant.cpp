/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_geir_add_rms_norm_quant.cpp
 * \brief GEIR smoke test for AddRmsNormQuant operator.
 */

#include <iostream>
#include <fstream>
#include <string.h>
#include <stdint.h>
#include <vector>
#include <string>
#include <map>
#include <cmath>
#include <ctime>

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
#include "../op_graph/add_rms_norm_quant_proto.h"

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
    if (dt == ge::DT_FLOAT) return 4;
    if (dt == ge::DT_FLOAT16) return 2;
    if (dt == ge::DT_BF16) return 2;
    if (dt == ge::DT_INT32) return 4;
    if (dt == ge::DT_INT8) return 1;
    return 1;
}

template <typename T>
int32_t GenRandomData(vector<int64_t> shapes, Tensor& input_tensor, TensorDesc& input_tensor_desc,
                      T min_val, T max_val, unsigned int seed)
{
    input_tensor_desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (uint32_t i = 0; i < shapes.size(); i++) {
        size *= shapes[i];
    }
    uint32_t data_len = size * sizeof(T);
    T* pData = new (std::nothrow) T[size];
    srand(seed);
    for (size_t i = 0; i < size; ++i) {
        float r = static_cast<float>(rand()) / RAND_MAX;
        if constexpr (std::is_integral_v<T>) {
            pData[i] = static_cast<T>(min_val + r * (max_val - min_val));
        } else {
            pData[i] = static_cast<T>(min_val + r * (max_val - min_val));
        }
    }
    input_tensor = Tensor(input_tensor_desc, reinterpret_cast<uint8_t*>(pData), data_len);
    return SUCCESS;
}

int32_t GenFloat16Data(vector<int64_t> shapes, Tensor& input_tensor, TensorDesc& input_tensor_desc,
                       float min_val, float max_val, unsigned int seed)
{
    input_tensor_desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (uint32_t i = 0; i < shapes.size(); i++) {
        size *= shapes[i];
    }
    uint32_t data_len = size * 2;
    uint16_t* pData = new (std::nothrow) uint16_t[size];
    srand(seed);
    for (size_t i = 0; i < size; ++i) {
        float r = static_cast<float>(rand()) / RAND_MAX;
        float val = min_val + r * (max_val - min_val);
        pData[i] = *reinterpret_cast<uint16_t*>(&val);
    }
    input_tensor = Tensor(input_tensor_desc, reinterpret_cast<uint8_t*>(pData), data_len);
    return SUCCESS;
}

int32_t WriteDataToFile(string bin_file, uint64_t data_size, uint8_t* inputData)
{
    FILE* fp = fopen(bin_file.c_str(), "w");
    if (fp == nullptr) return FAILED;
    fwrite(inputData, sizeof(uint8_t), data_size, fp);
    fclose(fp);
    return SUCCESS;
}

Status ret;

#define ADD_RMS_NORM_QUANT_INPUT(intputIndex, intputName, intputDtype, inputShape, genFunc)       \
    do {                                                                                          \
        vector<int64_t> placeholder##intputIndex##_shape = inputShape;                            \
        auto placeholder##intputIndex = op::Data("placeholder" #intputIndex).set_attr_index(0);   \
        TensorDesc placeholder##intputIndex##_desc =                                              \
            TensorDesc(ge::Shape(placeholder##intputIndex##_shape), FORMAT_ND, intputDtype);      \
        placeholder##intputIndex##_desc.SetPlacement(ge::kPlacementHost);                         \
        placeholder##intputIndex##_desc.SetFormat(FORMAT_ND);                                     \
        Tensor tensor_placeholder##intputIndex;                                                   \
        genFunc;                                                                                  \
        if (ret != SUCCESS) {                                                                     \
            printf("%s - ERROR: Generate input data failed\n", GetTime().c_str());               \
            return FAILED;                                                                        \
        }                                                                                         \
        placeholder##intputIndex.update_input_desc_x(placeholder##intputIndex##_desc);            \
        placeholder##intputIndex.update_output_desc_y(placeholder##intputIndex##_desc);           \
        input.push_back(tensor_placeholder##intputIndex);                                         \
        graph.AddOp(placeholder##intputIndex);                                                    \
        opNode.set_input_##intputName(placeholder##intputIndex);                                  \
        inputs.push_back(placeholder##intputIndex);                                               \
    } while (0)

int CreateOppInGraph(DataType xDtype, std::vector<ge::Tensor>& input,
                     std::vector<Operator>& inputs, std::vector<Operator>& outputs,
                     Graph& graph)
{
    ret = SUCCESS;
    auto opNode = op::AddRmsNormQuant("AddRmsNormQuant");

    int64_t M = 4;
    int64_t N = 128;
    std::vector<int64_t> xShape = {M, N};
    std::vector<int64_t> gammaShape = {N};
    std::vector<int64_t> scales1Shape = {N};

    DataType quantDtype = DT_FLOAT16;
    DataType yDtype = DT_INT8;

    ADD_RMS_NORM_QUANT_INPUT(1, x1, xDtype, xShape,
        ret = GenFloat16Data(placeholder1_shape, tensor_placeholder1, placeholder1_desc, -1.0f, 1.0f, 42));
    ADD_RMS_NORM_QUANT_INPUT(2, x2, xDtype, xShape,
        ret = GenFloat16Data(placeholder2_shape, tensor_placeholder2, placeholder2_desc, -1.0f, 1.0f, 43));
    ADD_RMS_NORM_QUANT_INPUT(3, gamma, quantDtype, gammaShape,
        ret = GenFloat16Data(placeholder3_shape, tensor_placeholder3, placeholder3_desc, 0.5f, 1.5f, 44));
    ADD_RMS_NORM_QUANT_INPUT(4, scales1, quantDtype, scales1Shape,
        ret = GenFloat16Data(placeholder4_shape, tensor_placeholder4, placeholder4_desc, 0.1f, 0.5f, 45));

    opNode.set_attr_axis(static_cast<int64_t>(-1));
    opNode.set_attr_epsilon(static_cast<float>(1e-6));
    opNode.set_attr_div_mode(true);
    opNode.set_attr_dst_type(static_cast<int64_t>(DT_INT8));

    TensorDesc y1Desc(ge::Shape(xShape), FORMAT_ND, yDtype);
    opNode.update_output_desc_y1(y1Desc);
    TensorDesc y2Desc(ge::Shape(xShape), FORMAT_ND, yDtype);
    opNode.update_output_desc_y2(y2Desc);
    TensorDesc xDesc(ge::Shape(xShape), FORMAT_ND, xDtype);
    opNode.update_output_desc_x(xDesc);

    outputs.push_back(opNode);
    return SUCCESS;
}

void SaveInputOutput(std::vector<ge::Tensor>& input, std::vector<ge::Tensor>& output)
{
    for (size_t i = 0; i < input.size(); i++) {
        std::cout << "input " << i << " dtype: " << input[i].GetTensorDesc().GetDataType() << std::endl;
        string input_file = "./add_rms_norm_quant_input_" + std::to_string(i) + ".bin";
        uint8_t* data = input[i].GetData();
        int64_t shape_size = input[i].GetTensorDesc().GetShape().GetShapeSize();
        uint32_t data_size = shape_size * GetDataTypeSize(input[i].GetTensorDesc().GetDataType());
        WriteDataToFile(input_file, data_size, data);
    }

    for (size_t i = 0; i < output.size(); i++) {
        std::cout << "output " << i << " dtype: " << output[i].GetTensorDesc().GetDataType() << std::endl;
        string output_file = "./add_rms_norm_quant_output_" + std::to_string(i) + ".bin";
        uint8_t* data = output[i].GetData();
        int64_t shape_size = output[i].GetTensorDesc().GetShape().GetShapeSize();
        std::cout << "output " << i << " shape size = " << shape_size << std::endl;
        uint32_t data_size = shape_size * GetDataTypeSize(output[i].GetTensorDesc().GetDataType());
        WriteDataToFile(output_file, data_size, data);

        if (output[i].GetTensorDesc().GetDataType() == DT_INT8) {
            int8_t* resultData = reinterpret_cast<int8_t*>(data);
            for (int64_t j = 0; j < std::min(shape_size, static_cast<int64_t>(10)); j++) {
                printf("y[%ld] = %d\n", j, resultData[j]);
            }
        } else if (output[i].GetTensorDesc().GetDataType() == DT_FLOAT16) {
            uint16_t* resultData = reinterpret_cast<uint16_t*>(data);
            for (int64_t j = 0; j < std::min(shape_size, static_cast<int64_t>(10)); j++) {
                float val;
                uint16_t raw = resultData[j];
                memcpy(&val, &raw, sizeof(uint16_t));
                printf("y[%ld] = %f\n", j, val);
            }
        }
    }
}

int main(int argc, char* argv[])
{
    const char* graph_name = "add_rms_norm_quant_geir_test";
    Graph graph(graph_name);
    std::vector<ge::Tensor> input;

    printf("%s - INFO: Start GEIR test for AddRmsNormQuant\n", GetTime().c_str());
    std::map<AscendString, AscendString> global_options = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(global_options);
    if (ret != SUCCESS) {
        printf("%s - ERROR: GEInitialize failed, ret=%d\n", GetTime().c_str(), ret);
        return FAILED;
    }
    printf("%s - INFO: GEInitialize success\n", GetTime().c_str());

    std::vector<Operator> inputs{};
    std::vector<Operator> outputs{};

    DataType xDtype = DT_FLOAT16;

    int rc = CreateOppInGraph(xDtype, input, inputs, outputs, graph);
    if (rc != SUCCESS) {
        printf("%s - ERROR: CreateOppInGraph failed\n", GetTime().c_str());
        ge::GEFinalize();
        return FAILED;
    }

    if (!inputs.empty() && !outputs.empty()) {
        graph.SetInputs(inputs).SetOutputs(outputs);
    }

    std::map<AscendString, AscendString> build_options;
    ge::Session* session = new Session(build_options);
    if (session == nullptr) {
        printf("%s - ERROR: Create session failed\n", GetTime().c_str());
        ge::GEFinalize();
        return FAILED;
    }
    printf("%s - INFO: Session created\n", GetTime().c_str());

    std::map<AscendString, AscendString> graph_options;
    uint32_t graph_id = 0;
    ret = session->AddGraph(graph_id, graph, graph_options);
    if (ret != SUCCESS) {
        printf("%s - ERROR: AddGraph failed, ret=%d\n", GetTime().c_str(), ret);
        delete session;
        ge::GEFinalize();
        return FAILED;
    }
    printf("%s - INFO: AddGraph success\n", GetTime().c_str());

    std::string dump_path = "./dump";
    aclgrphDumpGraph(graph, dump_path.c_str(), dump_path.length());

    printf("%s - INFO: Start RunGraph\n", GetTime().c_str());
    std::vector<ge::Tensor> output;
    ret = session->RunGraph(graph_id, input, output);
    if (ret != SUCCESS) {
        printf("%s - ERROR: RunGraph failed, ret=%d\n", GetTime().c_str(), ret);
        delete session;
        ge::GEFinalize();
        return FAILED;
    }
    printf("%s - INFO: RunGraph success, output_count=%zu\n", GetTime().c_str(), output.size());

    SaveInputOutput(input, output);

    ge::AscendString error_msg = ge::GEGetErrorMsgV2();
    std::cout << "Error message: " << error_msg.GetString() << std::endl;

    delete session;
    ge::GEFinalize();
    printf("%s - INFO: GEIR test finished\n", GetTime().c_str());
    return SUCCESS;
}
