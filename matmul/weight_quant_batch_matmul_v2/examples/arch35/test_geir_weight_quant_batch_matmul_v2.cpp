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
 * \file test_geir_weight_quant_batch_matmul_v2.cpp
 * \brief
 */

#include <iostream>
#include <fstream>
#include <string.h>
#include <stdint.h>
#include <vector>
#include <string>
#include <map>
#include <cmath>
#include <random>
#include "assert.h"

#include "graph.h"
#include "types.h"
#include "tensor.h"
#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "array_ops.h"
#include "ge_ir_build.h"

#include "../../op_graph/weight_quant_batch_matmul_v2_proto.h"

#define FAILED -1
#define SUCCESS 0

using namespace ge;
using std::map;
using std::string;
using std::vector;

// perchannel量化场景的shape常量，golden计算复用
static const int64_t M_DIM = 16;
static const int64_t K_DIM = 32;
static const int64_t N_DIM = 64;

static std::mt19937 g_rng(20260923); // 固定种子，保证用例可复现

#define ADD_INPUT(inputIndex, inputName, inputDtype, inputShape)                                                  \
    vector<int64_t> placeholder##inputIndex##_shape = inputShape;                                                 \
    auto placeholder##inputIndex = op::Data("placeholder" + inputIndex).set_attr_index(0);                        \
    TensorDesc placeholder##inputIndex##_desc = TensorDesc(ge::Shape(placeholder##inputIndex##_shape), FORMAT_ND, \
                                                           inputDtype);                                           \
    placeholder##inputIndex##_desc.SetPlacement(ge::kPlacementHost);                                              \
    placeholder##inputIndex##_desc.SetFormat(FORMAT_ND);                                                          \
    Tensor tensor_placeholder##inputIndex;                                                                        \
    ret = GenRandomData(placeholder##inputIndex##_shape, tensor_placeholder##inputIndex,                          \
                        placeholder##inputIndex##_desc, inputDtype);                                              \
    if (ret != SUCCESS) {                                                                                         \
        printf("%s - ERROR - [XIR]: Generate input data failed\n", GetTime().c_str());                            \
        return FAILED;                                                                                            \
    }                                                                                                             \
    placeholder##inputIndex.update_input_desc_x(placeholder##inputIndex##_desc);                                  \
    placeholder##inputIndex.update_output_desc_y(placeholder##inputIndex##_desc);                                 \
    input.push_back(tensor_placeholder##inputIndex);                                                              \
    graph.AddOp(placeholder##inputIndex);                                                                         \
    weight_quant_matmul.set_input_##inputName(placeholder##inputIndex);                                           \
    inputs.push_back(placeholder##inputIndex);

#define ADD_INPUT_ATTR(attrName, attrValue) weight_quant_matmul.set_attr_##attrName(attrValue);

#define ADD_OUTPUT(outputIndex, outputName, outputDtype, outputShape)                                       \
    TensorDesc outputName##outputIndex##_desc = TensorDesc(ge::Shape(outputShape), FORMAT_ND, outputDtype); \
    weight_quant_matmul.update_output_desc_##outputName(outputName##outputIndex##_desc);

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

// [lo, hi]均匀分布随机浮点
float RandFloat(float lo, float hi)
{
    std::uniform_real_distribution<float> dist(lo, hi);
    return dist(g_rng);
}

// float转FLOAT16比特（截断舍入；golden解码使用相同比特，无需四舍五入）
uint16_t FloatToFp16Bits(float f)
{
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000);
    int exp = static_cast<int>((u >> 23) & 0xFF) - 127 + 15;
    uint32_t man = u & 0x7FFFFF;
    if (exp <= 0) {
        return sign; // 小于FP16最小正规格化数的值按0处理
    }
    if (exp >= 31) {
        return sign | 0x7BFF; // 不会触发，钳位到FP16最大值
    }
    return sign | static_cast<uint16_t>((exp << 10) | (man >> 13));
}

// FLOAT16解码：1位符号、5位指数（偏置15）、10位尾数
float Fp16ToFloat(uint16_t h)
{
    int sign = (h >> 15) & 1;
    int exp = (h >> 10) & 0x1F;
    int man = h & 0x3FF;
    float v = (exp == 0) ? ldexpf(man / 1024.0f, -14) : ldexpf(1.0f + man / 1024.0f, exp - 15);
    return sign ? -v : v;
}

int32_t GenRandomData(vector<int64_t> shapes, Tensor& input_tensor, TensorDesc& input_tensor_desc, DataType data_type)
{
    input_tensor_desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (uint32_t i = 0; i < shapes.size(); i++) {
        size *= shapes[i];
    }
    uint32_t data_len = size * GetDataTypeSize(data_type);
    uint8_t* pData = new (std::nothrow) uint8_t[data_len];
    if (data_type == ge::DT_FLOAT16) {
        uint16_t* pFp16 = reinterpret_cast<uint16_t*>(pData);
        for (size_t i = 0; i < size; ++i) {
            pFp16[i] = FloatToFp16Bits(RandFloat(-1.0f, 1.0f));
        }
    } else if (data_type == ge::DT_INT8) {
        for (size_t i = 0; i < size; ++i) {
            pData[i] = static_cast<uint8_t>(static_cast<int8_t>(g_rng() % 16 - 8)); // [-8, 7]
        }
    } else {
        for (uint32_t i = 0; i < data_len; ++i) {
            pData[i] = static_cast<uint8_t>(g_rng() & 0xFF);
        }
    }
    input_tensor = Tensor(input_tensor_desc, pData, data_len);
    return SUCCESS;
}

int32_t WriteDataToFile(string bin_file, uint64_t data_size, uint8_t* inputData)
{
    FILE* fp;
    fp = fopen(bin_file.c_str(), "w");
    fwrite(inputData, sizeof(uint8_t), data_size, fp);
    fclose(fp);
    return SUCCESS;
}

// golden计算：perchannel量化公式 y[m,n] = sum_k(x[m,k] * weight[n,k] * antiquantScale[n])
// antiquant_offset未传入，按0处理
void ComputeGolden(const uint8_t* xData, const uint8_t* weightData, const uint8_t* scaleData, vector<float>& golden)
{
    golden.resize(M_DIM * N_DIM);
    for (int64_t m = 0; m < M_DIM; ++m) {
        for (int64_t n = 0; n < N_DIM; ++n) {
            float acc = 0.0f;
            for (int64_t k = 0; k < K_DIM; ++k) {
                float xv = Fp16ToFloat(reinterpret_cast<const uint16_t*>(xData)[m * K_DIM + k]);
                float wv = static_cast<float>(reinterpret_cast<const int8_t*>(weightData)[n * K_DIM + k]);
                acc += xv * wv;
            }
            golden[m * N_DIM + n] = acc * Fp16ToFloat(reinterpret_cast<const uint16_t*>(scaleData)[n]);
        }
    }
}

int32_t CompareWithGolden(const uint8_t* outData, const vector<float>& golden)
{
    float relTol = 0.02f; // FLOAT16输出相对精度2^-11，叠加累加顺序差异，取2%
    float absTol = 1e-2f;
    double maxDiff = 0.0;
    double maxRel = 0.0;
    int64_t badCount = 0;
    for (uint64_t i = 0; i < golden.size(); ++i) {
        float actual = Fp16ToFloat(reinterpret_cast<const uint16_t*>(outData)[i]);
        double diff = fabs(actual - golden[i]);
        double rel = diff / (fabs(golden[i]) + 1e-6);
        maxDiff = std::max(maxDiff, diff);
        maxRel = std::max(maxRel, rel);
        if (diff > absTol + relTol * fabs(golden[i])) {
            ++badCount;
        }
    }
    printf("%s - INFO - [XIR]: golden compare: max abs diff = %g, max rel diff = %g, mismatch = %ld / %lu -> %s\n",
           GetTime().c_str(), maxDiff, maxRel, badCount, golden.size(), badCount == 0 ? "PASS" : "FAIL");
    return badCount == 0 ? SUCCESS : FAILED;
}

int CreateOppInGraph(std::vector<ge::Tensor>& input, std::vector<Operator>& inputs, std::vector<Operator>& outputs,
                     Graph& graph)
{
    Status ret = SUCCESS;
    // 自定义代码：添加单算子定义到图中，以perchannel量化场景为例
    auto weight_quant_matmul = op::WeightQuantBatchMatmulV2("weight_quant_batch_matmul_v2");
    std::vector<int64_t> xShape = {M_DIM, K_DIM};       // (M, K)
    std::vector<int64_t> weightShape = {N_DIM, K_DIM};  // (N, K)，transpose_weight=true
    std::vector<int64_t> antiquantScaleShape = {N_DIM}; // (N,)
    std::vector<int64_t> yShape = {M_DIM, N_DIM};       // (M, N)

    ADD_INPUT(1, x, DT_FLOAT16, xShape);
    ADD_INPUT(2, weight, DT_INT8, weightShape);
    ADD_INPUT(3, antiquant_scale, DT_FLOAT16, antiquantScaleShape);

    ADD_OUTPUT(1, y, DT_FLOAT16, yShape);

    ADD_INPUT_ATTR(transpose_x, false);
    ADD_INPUT_ATTR(transpose_weight, true);
    ADD_INPUT_ATTR(antiquant_group_size, 0);
    ADD_INPUT_ATTR(dtype, -1);
    ADD_INPUT_ATTR(inner_precise, 0);

    outputs.push_back(weight_quant_matmul);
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

    ret = CreateOppInGraph(input, inputs, outputs, graph);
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
        ge::AscendString error_msg = ge::GEGetErrorMsgV2();
        std::string error_str(error_msg.GetString());
        std::cout << "Error message: " << error_str << std::endl;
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
        uint32_t data_size = output_shape * GetDataTypeSize(output[i].GetTensorDesc().GetDataType());
        WriteDataToFile((const char*)output_file.c_str(), data_size, output_data_i);
    }

    // golden校验：host侧按perchannel量化公式计算期望值并与NPU输出比较
    vector<float> golden;
    ComputeGolden(input[0].GetData(), input[1].GetData(), input[2].GetData(), golden);
    ret = CompareWithGolden(output[0].GetData(), golden);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: golden compare failed\n", GetTime().c_str());
        delete session;
        GEFinalize();
        return FAILED;
    }

    ge::AscendString error_msg = ge::GEGetErrorMsgV2();
    std::string error_str(error_msg.GetString());
    std::cout << "Error message: " << error_str << std::endl;
    ge::AscendString warning_msg = ge::GEGetWarningMsgV2();
    std::string warning_str(warning_msg.GetString());
    std::cout << "Warning message: " << warning_str << std::endl;
    printf("%s - INFO - [XIR]: Start to finalize ir graph session\n", GetTime().c_str());
    delete session;
    ret = ge::GEFinalize();
    if (ret != SUCCESS) {
        printf("%s - INFO - [XIR]: Finalize ir graph session failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Finalize ir graph session success\n", GetTime().c_str());
    return SUCCESS;
}
