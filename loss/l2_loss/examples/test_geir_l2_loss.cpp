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
 * \file test_geir_l2_loss.cpp
 * \brief L2Loss 算子 GEIR 入图调用示例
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

#include "../op_graph/l2_loss_proto.h"

#define FAILED -1
#define SUCCESS 0

using namespace ge;
using std::map;
using std::string;
using std::vector;

#define ADD_INPUT(intputIndex, intputName, intputDtype, inputShape)                                                 \
    vector<int64_t> placeholder##intputIndex##_shape = inputShape;                                                  \
    auto placeholder##intputIndex = op::Data("placeholder" + intputIndex).set_attr_index(0);                        \
    TensorDesc placeholder##intputIndex##_desc = TensorDesc(ge::Shape(placeholder##intputIndex##_shape), FORMAT_ND, \
                                                            intputDtype);                                           \
    placeholder##intputIndex##_desc.SetPlacement(ge::kPlacementHost);                                               \
    placeholder##intputIndex##_desc.SetFormat(FORMAT_ND);                                                           \
    Tensor tensor_placeholder##intputIndex;                                                                         \
    ret = GenConstData(placeholder##intputIndex##_shape, tensor_placeholder##intputIndex,                           \
                       placeholder##intputIndex##_desc, intputDtype, 2);                                            \
    if (ret != SUCCESS) {                                                                                           \
        printf("%s - ERROR - [XIR]: Generate input data failed\n", GetTime().c_str());                              \
        return FAILED;                                                                                              \
    }                                                                                                               \
    placeholder##intputIndex.update_input_desc_x(placeholder##intputIndex##_desc);                                  \
    placeholder##intputIndex.update_output_desc_y(placeholder##intputIndex##_desc);                                 \
    input.push_back(tensor_placeholder##intputIndex);                                                               \
    graph.AddOp(placeholder##intputIndex);                                                                          \
    l2Loss1.set_input_##intputName(placeholder##intputIndex);                                                       \
    inputs.push_back(placeholder##intputIndex)

#define ADD_OUTPUT(outputIndex, outputName, outputDtype, outputShape)                                        \
    TensorDesc outputName##outputIndex##_desc_ = TensorDesc(ge::Shape(outputShape), FORMAT_ND, outputDtype); \
    l2Loss1.update_output_desc_##outputName(outputName##outputIndex##_desc_)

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
    uint32_t dilation = 1;
    uint32_t oneByte = 1;
    uint32_t twoByte = 2;
    uint32_t fourByte = 4;
    uint32_t eightByte = 8;

    if (dt == ge::DT_FLOAT) {
        dilation = fourByte;
    } else if (dt == ge::DT_FLOAT16) {
        dilation = twoByte;
    } else if (dt == ge::DT_BF16) {
        dilation = twoByte;
    } else if (dt == ge::DT_INT16) {
        dilation = twoByte;
    } else if (dt == ge::DT_UINT16) {
        dilation = twoByte;
    } else if (dt == ge::DT_INT32) {
        dilation = fourByte;
    } else if (dt == ge::DT_UINT32) {
        dilation = fourByte;
    } else if (dt == ge::DT_INT64) {
        dilation = eightByte;
    } else if (dt == ge::DT_UINT64) {
        dilation = eightByte;
    } else if (dt == ge::DT_INT8) {
        dilation = oneByte;
    }
    return dilation;
}

// 将 float 转换为 FLOAT16 的位模式（round-to-nearest-even）
uint16_t FloatToFloat16Bits(float value)
{
    uint32_t bits = 0;
    memcpy(&bits, &value, sizeof(bits));
    uint32_t sign = (bits >> 31) & 0x1U;
    int32_t exponent = static_cast<int32_t>((bits >> 23) & 0xFFU) - 127 + 15;
    uint32_t mantissa = bits & 0x7FFFFFU;

    if (exponent >= 0x1F) { // 上溢为 inf
        return static_cast<uint16_t>((sign << 15) | 0x7C00U);
    }
    if (exponent <= 0) { // 下溢为 0（示例数据不涉及非规格化数）
        return static_cast<uint16_t>(sign << 15);
    }
    uint32_t result = (sign << 15) | (static_cast<uint32_t>(exponent) << 10) | (mantissa >> 13);
    if ((mantissa & 0x1FFFU) > 0x1000U) { // 尾数截断位进位
        result += 1;
    }
    return static_cast<uint16_t>(result);
}

// 将 FLOAT16 的位模式转换回 float，用于打印输出
float Float16BitsToFloat(uint16_t value)
{
    uint32_t sign = (value >> 15) & 0x1U;
    uint32_t exponent = (value >> 10) & 0x1FU;
    uint32_t mantissa = value & 0x3FFU;
    uint32_t bits = 0;
    if (exponent == 0) {
        bits = sign << 31; // 0 或非规格化数，示例按 0 处理
    } else if (exponent == 0x1FU) {
        bits = (sign << 31) | 0x7F800000U | (mantissa << 13);
    } else {
        bits = (sign << 31) | ((exponent - 15 + 127) << 23) | (mantissa << 13);
    }
    float result = 0.0f;
    memcpy(&result, &bits, sizeof(result));
    return result;
}

// 将 float 转换为 BFLOAT16 的位模式（截断高 16 位）
uint16_t FloatToBfloat16Bits(float value)
{
    uint32_t bits = 0;
    memcpy(&bits, &value, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16);
}

// 将 BFLOAT16 的位模式转换回 float，用于打印输出
float Bfloat16BitsToFloat(uint16_t value)
{
    uint32_t bits = static_cast<uint32_t>(value) << 16;
    float result = 0.0f;
    memcpy(&result, &bits, sizeof(result));
    return result;
}

// 按 dtype 生成全为 value 的输入载荷，确保载荷字节布局与声明的 dtype 一致
int32_t GenConstData(vector<int64_t> shapes, Tensor& input_tensor, TensorDesc& input_tensor_desc, DataType dtype,
                     float value)
{
    if (dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16 && dtype != ge::DT_BF16) {
        printf("%s - ERROR - [XIR]: Unsupported input dtype %d, only FLOAT/FLOAT16/BFLOAT16 are supported\n",
               GetTime().c_str(), static_cast<int32_t>(dtype));
        return FAILED;
    }

    input_tensor_desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (uint32_t i = 0; i < shapes.size(); i++) {
        size *= shapes[i];
    }
    uint32_t elemSize = GetDataTypeSize(dtype);
    uint64_t data_len = static_cast<uint64_t>(size) * elemSize;

    uint8_t* pData = new (std::nothrow) uint8_t[data_len];
    if (pData == nullptr) {
        printf("%s - ERROR - [XIR]: Allocate %lu bytes for input data failed\n", GetTime().c_str(), data_len);
        return FAILED;
    }

    if (dtype == ge::DT_FLOAT) {
        float* pFloat = reinterpret_cast<float*>(pData);
        for (size_t i = 0; i < size; ++i) {
            pFloat[i] = value;
        }
    } else {
        uint16_t bits = (dtype == ge::DT_FLOAT16) ? FloatToFloat16Bits(value) : FloatToBfloat16Bits(value);
        uint16_t* pHalf = reinterpret_cast<uint16_t*>(pData);
        for (size_t i = 0; i < size; ++i) {
            pHalf[i] = bits;
        }
    }

    input_tensor = Tensor(input_tensor_desc, pData, data_len);
    delete[] pData;
    return SUCCESS;
}

int32_t WriteDataToFile(string bin_file, uint64_t data_size, uint8_t* inputData)
{
    FILE* fp = fopen(bin_file.c_str(), "w");
    if (fp == nullptr) {
        printf("%s - ERROR - [XIR]: Open file %s failed\n", GetTime().c_str(), bin_file.c_str());
        return FAILED;
    }
    fwrite(inputData, sizeof(uint8_t), data_size, fp);
    fclose(fp);
    return SUCCESS;
}

int CreateOppInGraph(DataType inDtype, std::vector<ge::Tensor>& input, std::vector<Operator>& inputs,
                     std::vector<Operator>& outputs, Graph& graph)
{
    Status ret = SUCCESS;
    // 自定义代码：添加单算子定义到图中
    auto l2Loss1 = op::L2Loss("l2Loss1");
    std::vector<int64_t> xShape = {2, 30};
    ADD_INPUT(1, x, inDtype, xShape);
    // L2Loss 输出 y 为标量
    ADD_OUTPUT(1, y, inDtype, std::vector<int64_t>{});

    outputs.push_back(l2Loss1);
    // 添加完毕
    return SUCCESS;
}

int main(int argc, char* argv[])
{
    const char* graph_name = "tc_ge_irrun_test";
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

    std::cout << argv[1] << std::endl;

    DataType inDtype = DT_FLOAT16;

    std::cout << inDtype << std::endl;

    ret = CreateOppInGraph(inDtype, input, inputs, outputs, graph);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Create ir session using build options failed\n", GetTime().c_str());
        return FAILED;
    }

    if (!inputs.empty() && !outputs.empty()) {
        graph.SetInputs(inputs).SetOutputs(outputs);
    }

    std::map<AscendString, AscendString> build_options = {

    };
    printf("%s - INFO - [XIR]: Start to create ir session using build options\n", GetTime().c_str());
    ge::Session* session = new Session(build_options);

    if (session == nullptr) {
        printf("%s - ERROR - [XIR]: Create ir session using build options failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Create ir session using build options success\n", GetTime().c_str());
    printf("%s - INFO - [XIR]: Start to add compute graph to ir session\n", GetTime().c_str());

    std::map<AscendString, AscendString> graph_options = {

    };
    uint32_t graph_id = 0;
    ret = session->AddGraph(graph_id, graph, graph_options);

    printf("%s - INFO - [XIR]: Session add ir compute graph to ir session success\n", GetTime().c_str());
    printf("%s - INFO - [XIR]: dump graph to txt\n", GetTime().c_str());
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

    int input_num = input.size();
    for (int i = 0; i < input_num; i++) {
        std::cout << "input " << i << " dtype :  " << input[i].GetTensorDesc().GetDataType() << std::endl;
        string input_file = "./tc_ge_irrun_test_0008_npu_input_" + std::to_string(i) + ".bin";
        uint8_t* input_data_i = input[i].GetData();
        int64_t input_shape = input[i].GetTensorDesc().GetShape().GetShapeSize();
        std::cout << "this is " << i << "th input, input shape size =" << input_shape << std::endl;
        uint32_t data_size = input_shape * GetDataTypeSize(input[i].GetTensorDesc().GetDataType());
        WriteDataToFile((const char*)input_file.c_str(), data_size, input_data_i);
    }

    int output_num = output.size();
    for (int i = 0; i < output_num; i++) {
        std::cout << "output " << i << " dtype :  " << output[i].GetTensorDesc().GetDataType() << std::endl;
        string output_file = "./tc_ge_irrun_test_0008_npu_output_" + std::to_string(i) + ".bin";
        uint8_t* output_data_i = output[i].GetData();
        int64_t output_shape = output[i].GetTensorDesc().GetShape().GetShapeSize();
        std::cout << "this is " << i << "th output, output shape size =" << output_shape << std::endl;
        DataType outDtype = output[i].GetTensorDesc().GetDataType();
        // y 为 0 维标量，GetShapeSize() 对 0 维 shape 返回 1，此处统一按至少 1 个元素读取
        int64_t elem_count = (output_shape > 0) ? output_shape : 1;
        uint32_t data_size = elem_count * GetDataTypeSize(outDtype);
        WriteDataToFile((const char*)output_file.c_str(), data_size, output_data_i);
        // 按输出 dtype 解读位模式，避免把 FLOAT16/BFLOAT16 输出误当作 float 打印
        for (int64_t j = 0; j < elem_count; j++) {
            float resultValue = 0.0f;
            if (outDtype == ge::DT_FLOAT) {
                resultValue = reinterpret_cast<float*>(output_data_i)[j];
            } else if (outDtype == ge::DT_FLOAT16) {
                resultValue = Float16BitsToFloat(reinterpret_cast<uint16_t*>(output_data_i)[j]);
            } else if (outDtype == ge::DT_BF16) {
                resultValue = Bfloat16BitsToFloat(reinterpret_cast<uint16_t*>(output_data_i)[j]);
            } else {
                printf("%s - ERROR - [XIR]: Unexpected output dtype %d\n", GetTime().c_str(),
                       static_cast<int32_t>(outDtype));
                break;
            }
            LOG_PRINT("result[%ld] is: %f\n", j, resultValue);
        }
    }

    ge::AscendString error_msg = ge::GEGetErrorMsgV2();
    std::string error_str(error_msg.GetString());
    std::cout << "Error message: " << error_str << std::endl;
    ge::AscendString warning_msg = ge::GEGetWarningMsgV2();
    std::string warning_str(warning_msg.GetString());
    std::cout << "Warning message: " << warning_str << std::endl;
    printf("%s - INFO - [XIR]: Start to finalize ir graph session\n", GetTime().c_str());
    ret = ge::GEFinalize();
    delete session;
    if (ret != SUCCESS) {
        printf("%s - INFO - [XIR]: Finalize ir graph session failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Finalize ir graph session success\n", GetTime().c_str());
    return SUCCESS;
}
