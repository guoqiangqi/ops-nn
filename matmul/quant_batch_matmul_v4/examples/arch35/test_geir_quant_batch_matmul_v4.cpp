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
 * \file test_geir_quant_batch_matmul_v4.cpp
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

#include "../../op_graph/quant_batch_matmul_v4_proto.h"

#define FAILED -1
#define SUCCESS 0

using namespace ge;
using std::map;
using std::string;
using std::vector;

// MxA8W4量化场景的shape常量，golden计算复用
static const int64_t M_DIM = 16;
static const int64_t K_DIM = 64;
static const int64_t N_DIM = 32;
static const int64_t GROUP_SIZE = 32;                  // MX量化模式的groupSizeK
static const int64_t K_GROUP_NUM = K_DIM / GROUP_SIZE; // K轴分组数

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
    quant_matmul.set_input_##inputName(placeholder##inputIndex);                                                  \
    inputs.push_back(placeholder##inputIndex);

#define ADD_INPUT_ATTR(attrName, attrValue) quant_matmul.set_attr_##attrName(attrValue);

#define ADD_OUTPUT(outputIndex, outputName, outputDtype, outputShape)                                       \
    TensorDesc outputName##outputIndex##_desc = TensorDesc(ge::Shape(outputShape), FORMAT_ND, outputDtype); \
    quant_matmul.update_output_desc_##outputName(outputName##outputIndex##_desc);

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

uint64_t GetDataByteSize(const vector<int64_t>& shapes, DataType data_type)
{
    uint64_t size = 1;
    for (auto dim : shapes) {
        size *= dim;
    }
    if (data_type == ge::DT_FLOAT4_E2M1) {
        return size / 2; // 每个字节存放2个4-bit数据
    }
    return size * GetDataTypeSize(data_type);
}

// 随机生成FLOAT8_E4M3FN比特：符号随机，指数域[5, 9]（对应2^-2 ~ 2^2），尾数随机，避开NaN编码
uint8_t GenFp8E4m3Bits()
{
    uint8_t sign = static_cast<uint8_t>((g_rng() & 1) << 7);
    uint8_t exp = static_cast<uint8_t>(5 + g_rng() % 5);
    uint8_t man = static_cast<uint8_t>(g_rng() & 0x7);
    return sign | (exp << 3) | man;
}

// 随机生成一个存放2个FLOAT4_E2M1的字节，E2M1的全部16个编码均为有效值
uint8_t GenFp4E2m1Pair() { return static_cast<uint8_t>(((g_rng() & 0xF) << 4) | (g_rng() & 0xF)); }

// 随机生成FLOAT8_E8M0比特：指数域[124, 130]，对应scale取值2^-3 ~ 2^3
uint8_t GenE8m0Bits() { return static_cast<uint8_t>(124 + g_rng() % 7); }

int32_t GenRandomData(vector<int64_t> shapes, Tensor& input_tensor, TensorDesc& input_tensor_desc, DataType data_type)
{
    input_tensor_desc.SetRealDimCnt(shapes.size());
    uint64_t data_len = GetDataByteSize(shapes, data_type);
    uint8_t* pData = new (std::nothrow) uint8_t[data_len];
    for (uint64_t i = 0; i < data_len; ++i) {
        if (data_type == ge::DT_FLOAT8_E4M3FN) {
            pData[i] = GenFp8E4m3Bits();
        } else if (data_type == ge::DT_FLOAT4_E2M1) {
            pData[i] = GenFp4E2m1Pair();
        } else if (data_type == ge::DT_FLOAT8_E8M0) {
            pData[i] = GenE8m0Bits();
        } else {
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

// FLOAT8_E4M3FN解码：1位符号、4位指数（偏置7）、3位尾数
float Fp8E4m3ToFloat(uint8_t b)
{
    int sign = (b >> 7) & 1;
    int exp = (b >> 3) & 0xF;
    int man = b & 0x7;
    float v = (exp == 0) ? ldexpf(man / 8.0f, -6) : ldexpf(1.0f + man / 8.0f, exp - 7);
    return sign ? -v : v;
}

// FLOAT4_E2M1解码：1位符号、2位指数（偏置1）、1位尾数
float Fp4E2m1ToFloat(uint8_t nibble)
{
    int sign = (nibble >> 3) & 1;
    int exp = (nibble >> 1) & 0x3;
    int man = nibble & 1;
    float v = (exp == 0) ? 0.5f * man : ldexpf(1.0f + 0.5f * man, exp - 1);
    return sign ? -v : v;
}

// FLOAT8_E8M0解码：8位指数（偏置127），无符号尾数，值为2^(e-127)
float E8m0ToFloat(uint8_t e) { return ldexpf(1.0f, static_cast<int>(e) - 127); }

float Bf16ToFloat(uint16_t b)
{
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

// 取x2第(n, k)个FLOAT4_E2M1元素。
// 本场景（transpose_x2=true、x2为FLOAT4_E2M1）下，x2传入数据按32个元素一组沿K轴分块排布，
// 即(k1, n, k0)顺序，k0=32：第k组的块内偏移为k % 32，块索引为k / 32，低半字节为偶数偏移
float GetFp4Element(const uint8_t* packed, int64_t n, int64_t k)
{
    int64_t blockIdx = k / GROUP_SIZE;
    int64_t inner = k % GROUP_SIZE;
    uint8_t byte = packed[blockIdx * (N_DIM * GROUP_SIZE / 2) + n * (GROUP_SIZE / 2) + inner / 2];
    return Fp4E2m1ToFloat((inner % 2 == 0) ? (byte & 0xF) : (byte >> 4));
}

// golden计算：MX量化模式公式 out[m,n] = sum_j((sum_k(x1[m,k] * x2[n,k])) * x1Scale[m,j] * x2Scale[n,j])
// scale的shape为(dim, ceil(K_GROUP_NUM / 2), 2)，j组的scale存放在扁平索引j处
void ComputeGolden(const uint8_t* x1Data, const uint8_t* x2Data, const uint8_t* x1ScaleData, const uint8_t* x2ScaleData,
                   vector<float>& golden)
{
    golden.resize(M_DIM * N_DIM);
    for (int64_t m = 0; m < M_DIM; ++m) {
        for (int64_t n = 0; n < N_DIM; ++n) {
            float acc = 0.0f;
            for (int64_t j = 0; j < K_GROUP_NUM; ++j) {
                float groupSum = 0.0f;
                for (int64_t k = j * GROUP_SIZE; k < (j + 1) * GROUP_SIZE; ++k) {
                    groupSum += Fp8E4m3ToFloat(x1Data[m * K_DIM + k]) * GetFp4Element(x2Data, n, k);
                }
                acc += groupSum * E8m0ToFloat(x1ScaleData[m * K_GROUP_NUM + j]) *
                       E8m0ToFloat(x2ScaleData[n * K_GROUP_NUM + j]);
            }
            golden[m * N_DIM + n] = acc;
        }
    }
}

int32_t CompareWithGolden(const uint8_t* outData, const vector<float>& golden)
{
    float relTol = 0.02f; // BF16输出相对精度2^-8，叠加累加顺序差异，取2%
    float absTol = 1e-3f;
    double maxDiff = 0.0;
    double maxRel = 0.0;
    int64_t badCount = 0;
    for (uint64_t i = 0; i < golden.size(); ++i) {
        float actual = Bf16ToFloat(reinterpret_cast<const uint16_t*>(outData)[i]);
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
    // 自定义代码：添加单算子定义到图中，以MxA8W4量化场景为例
    auto quant_matmul = op::QuantBatchMatmulV4("quant_batch_matmul_v4");
    std::vector<int64_t> x1Shape = {M_DIM, K_DIM};                   // (M, K)
    std::vector<int64_t> x2Shape = {N_DIM, K_DIM};                   // (N, K)，transpose_x2=true
    std::vector<int64_t> x1ScaleShape = {M_DIM, K_GROUP_NUM / 2, 2}; // (M, ceil(K / 64), 2)
    std::vector<int64_t> x2ScaleShape = {N_DIM, K_GROUP_NUM / 2, 2}; // (N, ceil(K / 64), 2)
    std::vector<int64_t> yShape = {M_DIM, N_DIM};                    // (M, N)

    ADD_INPUT(1, x1, DT_FLOAT8_E4M3FN, x1Shape);
    ADD_INPUT(2, x2, DT_FLOAT4_E2M1, x2Shape);
    ADD_INPUT(3, x1_scale, DT_FLOAT8_E8M0, x1ScaleShape);
    ADD_INPUT(4, x2_scale, DT_FLOAT8_E8M0, x2ScaleShape);

    ADD_OUTPUT(1, y, DT_BF16, yShape);

    ADD_INPUT_ATTR(dtype, 27); // 输出数据类型为BFLOAT16
    ADD_INPUT_ATTR(transpose_x1, false);
    ADD_INPUT_ATTR(transpose_x2, true);
    ADD_INPUT_ATTR(group_size, GROUP_SIZE); // MX量化模式的groupSizeK为32

    outputs.push_back(quant_matmul);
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
        uint32_t data_size = input[i].GetSize();
        WriteDataToFile((const char*)input_file.c_str(), data_size, input_data_i);
    }

    int output_num = output.size();
    for (int i = 0; i < output_num; i++) {
        std::cout << "output " << i << " dtype :  " << output[i].GetTensorDesc().GetDataType() << std::endl;
        string output_file = "./tc_ge_irrun_test_0008_npu_output_" + std::to_string(i) + ".bin";
        uint8_t* output_data_i = output[i].GetData();
        int64_t output_shape = output[i].GetTensorDesc().GetShape().GetShapeSize();
        std::cout << "this is " << i << "th output, output shape size =" << output_shape << std::endl;
        uint32_t data_size = output[i].GetSize();
        WriteDataToFile((const char*)output_file.c_str(), data_size, output_data_i);
    }

    // golden校验：host侧按MX量化公式计算期望值并与NPU输出比较
    vector<float> golden;
    ComputeGolden(input[0].GetData(), input[1].GetData(), input[2].GetData(), input[3].GetData(), golden);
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
