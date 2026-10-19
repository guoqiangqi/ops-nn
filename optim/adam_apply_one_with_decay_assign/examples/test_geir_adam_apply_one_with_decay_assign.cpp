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
 * \file test_geir_adam_apply_one_with_decay_assign.cpp
 * \brief AdamApplyOneWithDecayAssign 算子 GE IR 图模式调用示例
 *
 * 构图并运行单算子子图。AdamApplyOneWithDecayAssign 有 11 个输入 / 3 个输出：
 *   - 输入：input0(梯度), input1(二阶矩), input2(一阶矩), input3(待更新参数),
 *           input4(学习率), mul0_x(beta1), mul1_x(1-beta1), mul2_x(beta2),
 *           mul3_x(1-beta2), mul4_x(权重衰减系数), add2_y(平滑项)
 *   - 输出：input1(更新后二阶矩), input2(更新后一阶矩), input3(更新后参数)
 *     注：输出端口名与被更新的同名输入一致，表示原地更新语义。
 *
 * 计算公式（与 op_kernel/arch35/..._dag.h 实现一致）：
 *   output0 = input0^2 * mul3_x + input1 * mul2_x
 *   output1 = input2 * mul0_x + input0 * mul1_x
 *   output2 = input3 - (output1 / (sqrt(output0) + add2_y) + input3 * mul4_x) * input4
 *
 * 目标平台：Ascend950（arch35）
 *
 * 用法：test_geir_adam_apply_one_with_decay_assign [fp32|fp16|bf16] [elem_num]
 *       默认 fp32，默认元素个数 640。
 */

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <new>
#include <string>
#include <vector>

#include "graph.h"
#include "types.h"
#include "tensor.h"
#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "array_ops.h"
#include "ge_ir_build.h"

#include "../op_graph/adam_apply_one_with_decay_assign_proto.h"

#define FAILED -1
#define SUCCESS 0

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

using namespace ge;
using std::map;
using std::string;
using std::vector;

namespace {
// 输入数据缓冲由全局容器托管，保证 Tensor 构造后数据生命周期覆盖整个 RunGraph
std::vector<std::vector<float>> gInputFloatBuffers;
std::vector<std::vector<uint16_t>> gInputHalfBuffers;

// 张量输入（input0~input3）的形状，可由命令行覆盖
std::vector<int64_t> gTensorShape = {640};
// 7 个超参输入要求为标量或 shape size 为 1
const std::vector<int64_t> kScalarShape = {1};

// Adam 典型超参取值。保证 output0 = input0^2*mul3_x + input1*mul2_x > 0，
// 从而 sqrt(output0) + add2_y > 0，示例不会退化为 0/0 = nan。
constexpr float kLearningRate = 0.001f;  // input4
constexpr float kBeta1 = 0.9f;           // mul0_x
constexpr float kOneMinusBeta1 = 0.1f;   // mul1_x
constexpr float kBeta2 = 0.999f;         // mul2_x
constexpr float kOneMinusBeta2 = 0.001f; // mul3_x
constexpr float kWeightDecay = 0.01f;    // mul4_x
// 平滑项：fp32 用 1e-8；fp16 可表示的最小正规数约 6.1e-5，故 fp16/bf16 用 1e-4
// 避免下溢为 0 导致分母失去稳定作用
constexpr float kEpsilonFp32 = 1e-8f;
constexpr float kEpsilonHalf = 1e-4f;

// float -> fp16 bits (round to nearest even)
uint16_t FloatToFp16Bits(float f)
{
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xff) - 127 + 15;
    uint32_t mant = x & 0x7fffff;
    if (exp <= 0) {
        return static_cast<uint16_t>(sign); // 下溢为 0，示例数据已做量级规避
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7c00); // 上溢为 inf
    }
    uint32_t half = sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    if ((mant & 0x1fff) > 0x1000 || ((mant & 0x1fff) == 0x1000 && (half & 1))) {
        half += 1;
    }
    return static_cast<uint16_t>(half);
}

// float -> bf16 bits (round to nearest even)
uint16_t FloatToBf16Bits(float f)
{
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t lsb = (x >> 16) & 1;
    x += 0x7fff + lsb;
    return static_cast<uint16_t>(x >> 16);
}

float Fp16BitsToFloat(uint16_t h)
{
    uint32_t sign = static_cast<uint32_t>(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // 次正规数：规格化处理
            exp = 127 - 15 + 1;
            while ((mant & 0x400) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3ff;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 0x1f) {
        bits = sign | 0x7f800000 | (mant << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

float Bf16BitsToFloat(uint16_t b)
{
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

string GetTime()
{
    time_t timep;
    time(&timep);
    char tmp[64];
    strftime(tmp, sizeof(tmp), "%Y-%m-%d %H:%M:%S,000", localtime(&timep));
    return tmp;
}

size_t GetDataTypeSize(DataType dt)
{
    if (dt == ge::DT_FLOAT || dt == ge::DT_INT32 || dt == ge::DT_UINT32) {
        return 4;
    }
    if (dt == ge::DT_INT64 || dt == ge::DT_UINT64) {
        return 8;
    }
    if (dt == ge::DT_FLOAT16 || dt == ge::DT_BF16 || dt == ge::DT_INT16 || dt == ge::DT_UINT16) {
        return 2;
    }
    return 1;
}

int64_t ShapeSize(const vector<int64_t>& shapes)
{
    int64_t size = 1;
    for (int64_t dim : shapes) {
        size *= dim;
    }
    return size;
}

// 按声明的 dtype 生成数据：value_i = base + i * step，确定性且便于与 golden 比对
int32_t GenData(const vector<int64_t>& shapes, Tensor& inputTensor, TensorDesc& inputTensorDesc, DataType dtype,
                float base, float step)
{
    inputTensorDesc.SetRealDimCnt(shapes.size());
    int64_t size = ShapeSize(shapes);
    if (size <= 0) {
        printf("%s - ERROR - [XIR]: Invalid shape size %ld\n", GetTime().c_str(), size);
        return FAILED;
    }
    if (dtype == DT_FLOAT) {
        gInputFloatBuffers.emplace_back(static_cast<size_t>(size));
        auto& data = gInputFloatBuffers.back();
        for (int64_t i = 0; i < size; ++i) {
            data[static_cast<size_t>(i)] = base + static_cast<float>(i) * step;
        }
        inputTensor = Tensor(inputTensorDesc, reinterpret_cast<uint8_t*>(data.data()), data.size() * sizeof(float));
        return SUCCESS;
    }
    if (dtype == DT_FLOAT16 || dtype == DT_BF16) {
        gInputHalfBuffers.emplace_back(static_cast<size_t>(size));
        auto& data = gInputHalfBuffers.back();
        for (int64_t i = 0; i < size; ++i) {
            float v = base + static_cast<float>(i) * step;
            data[static_cast<size_t>(i)] = (dtype == DT_BF16) ? FloatToBf16Bits(v) : FloatToFp16Bits(v);
        }
        inputTensor = Tensor(inputTensorDesc, reinterpret_cast<uint8_t*>(data.data()), data.size() * sizeof(uint16_t));
        return SUCCESS;
    }
    printf("%s - ERROR - [XIR]: Unsupported dtype %d\n", GetTime().c_str(), static_cast<int>(dtype));
    return FAILED;
}

int32_t WriteDataToFile(const string& binFile, uint64_t dataSize, const uint8_t* inputData)
{
    if (inputData == nullptr) {
        printf("%s - ERROR - [XIR]: Null data for %s\n", GetTime().c_str(), binFile.c_str());
        return FAILED;
    }
    FILE* fp = fopen(binFile.c_str(), "wb");
    if (fp == nullptr) {
        printf("%s - ERROR - [XIR]: fopen failed for %s\n", GetTime().c_str(), binFile.c_str());
        return FAILED;
    }
    size_t written = fwrite(inputData, sizeof(uint8_t), dataSize, fp);
    fclose(fp);
    if (written != dataSize) {
        printf("%s - ERROR - [XIR]: short write %zu/%lu for %s\n", GetTime().c_str(), written, dataSize,
               binFile.c_str());
        return FAILED;
    }
    return SUCCESS;
}

// 添加一个 Data 输入并接到算子对应端口
template <typename SetterFn>
int32_t AddInput(int placeholderIndex, SetterFn portSetter, DataType dtype, const vector<int64_t>& shape, float base,
                 float step, Graph& graph, std::vector<ge::Tensor>& input, std::vector<Operator>& inputs)
{
    std::string name = "placeholder" + std::to_string(placeholderIndex);
    auto data = op::Data(name.c_str()).set_attr_index(placeholderIndex);
    TensorDesc desc = TensorDesc(ge::Shape(shape), FORMAT_ND, dtype);
    desc.SetFormat(FORMAT_ND);
    desc.SetOriginFormat(FORMAT_ND);
    desc.SetOriginShape(ge::Shape(shape));
    Tensor tensor;
    if (GenData(shape, tensor, desc, dtype, base, step) != SUCCESS) {
        printf("%s - ERROR - [XIR]: Generate input data failed for %s\n", GetTime().c_str(), name.c_str());
        return FAILED;
    }
    data.update_input_desc_x(desc);
    data.update_output_desc_y(desc);
    input.push_back(tensor);
    graph.AddOp(data);
    portSetter(data);
    inputs.push_back(data);
    return SUCCESS;
}

int CreateOppInGraph(DataType inDtype, std::vector<ge::Tensor>& input, std::vector<Operator>& inputs,
                     std::vector<Operator>& outputs, Graph& graph)
{
    auto op1 = op::AdamApplyOneWithDecayAssign("adamApplyOneWithDecayAssign1");
    const float epsilon = (inDtype == DT_FLOAT) ? kEpsilonFp32 : kEpsilonHalf;

    int idx = 0;
    // input0：梯度，取 0.1 起步的小量，避免 fp16 下 input0^2 下溢
    if (AddInput(
            idx++, [&](Operator& d) { op1.set_input_input0(d); }, inDtype, gTensorShape, 0.1f, 0.001f, graph, input,
            inputs) != SUCCESS) {
        return FAILED;
    }
    // input1：更新前二阶矩，须为非负，保证 output0 > 0
    if (AddInput(
            idx++, [&](Operator& d) { op1.set_input_input1(d); }, inDtype, gTensorShape, 0.01f, 0.0001f, graph, input,
            inputs) != SUCCESS) {
        return FAILED;
    }
    // input2：更新前一阶矩
    if (AddInput(
            idx++, [&](Operator& d) { op1.set_input_input2(d); }, inDtype, gTensorShape, 0.05f, 0.0005f, graph, input,
            inputs) != SUCCESS) {
        return FAILED;
    }
    // input3：待更新参数
    if (AddInput(
            idx++, [&](Operator& d) { op1.set_input_input3(d); }, inDtype, gTensorShape, 0.5f, 0.001f, graph, input,
            inputs) != SUCCESS) {
        return FAILED;
    }
    // 以下 7 个为超参，均为 shape size 为 1 的标量
    if (AddInput(
            idx++, [&](Operator& d) { op1.set_input_input4(d); }, inDtype, kScalarShape, kLearningRate, 0.0f, graph,
            input, inputs) != SUCCESS) {
        return FAILED;
    }
    if (AddInput(
            idx++, [&](Operator& d) { op1.set_input_mul0_x(d); }, inDtype, kScalarShape, kBeta1, 0.0f, graph, input,
            inputs) != SUCCESS) {
        return FAILED;
    }
    if (AddInput(
            idx++, [&](Operator& d) { op1.set_input_mul1_x(d); }, inDtype, kScalarShape, kOneMinusBeta1, 0.0f, graph,
            input, inputs) != SUCCESS) {
        return FAILED;
    }
    if (AddInput(
            idx++, [&](Operator& d) { op1.set_input_mul2_x(d); }, inDtype, kScalarShape, kBeta2, 0.0f, graph, input,
            inputs) != SUCCESS) {
        return FAILED;
    }
    if (AddInput(
            idx++, [&](Operator& d) { op1.set_input_mul3_x(d); }, inDtype, kScalarShape, kOneMinusBeta2, 0.0f, graph,
            input, inputs) != SUCCESS) {
        return FAILED;
    }
    if (AddInput(
            idx++, [&](Operator& d) { op1.set_input_mul4_x(d); }, inDtype, kScalarShape, kWeightDecay, 0.0f, graph,
            input, inputs) != SUCCESS) {
        return FAILED;
    }
    if (AddInput(
            idx++, [&](Operator& d) { op1.set_input_add2_y(d); }, inDtype, kScalarShape, epsilon, 0.0f, graph, input,
            inputs) != SUCCESS) {
        return FAILED;
    }

    // 显式设置三个输出的 TensorDesc。输出端口名与被更新的同名输入一致（原地更新语义）
    TensorDesc outDesc = TensorDesc(ge::Shape(gTensorShape), FORMAT_ND, inDtype);
    outDesc.SetFormat(FORMAT_ND);
    outDesc.SetOriginFormat(FORMAT_ND);
    outDesc.SetOriginShape(ge::Shape(gTensorShape));
    op1.update_output_desc_input1(outDesc);
    op1.update_output_desc_input2(outDesc);
    op1.update_output_desc_input3(outDesc);

    outputs.push_back(op1);
    return SUCCESS;
}

// 按实际 dtype 解释并打印输出
void PrintOutput(size_t outputIndex, const ge::Tensor& tensor, int64_t printLimit)
{
    const DataType dtype = tensor.GetTensorDesc().GetDataType();
    const int64_t shapeSize = tensor.GetTensorDesc().GetShape().GetShapeSize();
    const uint8_t* raw = tensor.GetData();
    if (raw == nullptr) {
        LOG_PRINT("output %zu: no data\n", outputIndex);
        return;
    }
    const int64_t count = (printLimit > 0 && printLimit < shapeSize) ? printLimit : shapeSize;
    LOG_PRINT("output %zu dtype=%d shape_size=%ld (printing first %ld)\n", outputIndex, static_cast<int>(dtype),
              shapeSize, count);
    for (int64_t j = 0; j < count; ++j) {
        float v = 0.0f;
        if (dtype == DT_FLOAT) {
            v = reinterpret_cast<const float*>(raw)[j];
        } else if (dtype == DT_FLOAT16) {
            v = Fp16BitsToFloat(reinterpret_cast<const uint16_t*>(raw)[j]);
        } else if (dtype == DT_BF16) {
            v = Bf16BitsToFloat(reinterpret_cast<const uint16_t*>(raw)[j]);
        } else {
            LOG_PRINT("output[%zu][%ld]: unsupported dtype %d\n", outputIndex, j, static_cast<int>(dtype));
            return;
        }
        LOG_PRINT("output[%zu][%ld] is: %f\n", outputIndex, j, v);
    }
}
} // namespace

int main(int argc, char* argv[])
{
    // 用法: test_geir_adam_apply_one_with_decay_assign [fp32|fp16|bf16] [elem_num]
    std::string dtypeStr = (argc > 1) ? argv[1] : "fp32";
    DataType inDtype = DT_FLOAT;
    if (dtypeStr == "fp16") {
        inDtype = DT_FLOAT16;
    } else if (dtypeStr == "bf16") {
        inDtype = DT_BF16;
    } else if (dtypeStr != "fp32") {
        printf("Usage: %s [fp32|fp16|bf16] [elem_num]\n", argv[0]);
        return FAILED;
    }
    if (argc > 2) {
        int64_t elemNum = std::stoll(argv[2]);
        if (elemNum <= 0) {
            printf("Usage: %s [fp32|fp16|bf16] [elem_num], elem_num must be positive\n", argv[0]);
            return FAILED;
        }
        gTensorShape = {elemNum};
    }

    const std::string graphNameStr = "tc_adam_apply_one_with_decay_assign_" + dtypeStr;
    Graph graph(graphNameStr.c_str());
    std::vector<ge::Tensor> input;

    printf("%s - INFO - [XIR]: Start to initialize ge using ge global options\n", GetTime().c_str());
    std::map<AscendString, AscendString> global_options = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(global_options);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Initialize ge using ge global options failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Initialize ge using ge global options success\n", GetTime().c_str());

    std::vector<Operator> inputs{};
    std::vector<Operator> outputs{};

    ret = CreateOppInGraph(inDtype, input, inputs, outputs, graph);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Create compute graph failed\n", GetTime().c_str());
        GEFinalize();
        return FAILED;
    }

    if (!inputs.empty() && !outputs.empty()) {
        graph.SetInputs(inputs).SetOutputs(outputs);
    }

    printf("%s - INFO - [XIR]: Start to create ir session using build options\n", GetTime().c_str());
    std::map<AscendString, AscendString> build_options = {};
    std::unique_ptr<ge::Session> session(new (std::nothrow) Session(build_options));
    if (session == nullptr) {
        printf("%s - ERROR - [XIR]: Create ir session using build options failed\n", GetTime().c_str());
        GEFinalize();
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Create ir session using build options success\n", GetTime().c_str());

    printf("%s - INFO - [XIR]: Start to add compute graph to ir session\n", GetTime().c_str());
    std::map<AscendString, AscendString> graph_options = {};
    uint32_t graph_id = 0;
    ret = session->AddGraph(graph_id, graph, graph_options);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Session add ir compute graph failed\n", GetTime().c_str());
        session.reset();
        GEFinalize();
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Session add ir compute graph to ir session success\n", GetTime().c_str());

    printf("%s - INFO - [XIR]: dump graph to txt\n", GetTime().c_str());
    std::string file_path = "./dump";
    aclgrphDumpGraph(graph, file_path.c_str(), file_path.length());

    printf("%s - INFO - [XIR]: Start to run ir compute graph\n", GetTime().c_str());
    std::vector<ge::Tensor> output;
    ret = session->RunGraph(graph_id, input, output);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Run graph failed\n", GetTime().c_str());
        session.reset();
        GEFinalize();
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Session run ir compute graph success\n", GetTime().c_str());

    const string prefix = "./" + graphNameStr;
    for (size_t i = 0; i < input.size(); ++i) {
        const string input_file = prefix + "_npu_input_" + std::to_string(i) + ".bin";
        const int64_t shapeSize = input[i].GetTensorDesc().GetShape().GetShapeSize();
        const uint64_t data_size = static_cast<uint64_t>(shapeSize) *
                                   GetDataTypeSize(input[i].GetTensorDesc().GetDataType());
        if (WriteDataToFile(input_file, data_size, input[i].GetData()) != SUCCESS) {
            session.reset();
            GEFinalize();
            return FAILED;
        }
    }

    const size_t expectedOutputNum = 3;
    if (output.size() != expectedOutputNum) {
        printf("%s - ERROR - [XIR]: Expected %zu outputs, got %zu\n", GetTime().c_str(), expectedOutputNum,
               output.size());
        session.reset();
        GEFinalize();
        return FAILED;
    }
    const int64_t kPrintLimit = 8;
    for (size_t i = 0; i < output.size(); ++i) {
        const string output_file = prefix + "_npu_output_" + std::to_string(i) + ".bin";
        const int64_t shapeSize = output[i].GetTensorDesc().GetShape().GetShapeSize();
        const uint64_t data_size = static_cast<uint64_t>(shapeSize) *
                                   GetDataTypeSize(output[i].GetTensorDesc().GetDataType());
        if (WriteDataToFile(output_file, data_size, output[i].GetData()) != SUCCESS) {
            session.reset();
            GEFinalize();
            return FAILED;
        }
        PrintOutput(i, output[i], kPrintLimit);
    }
    printf("%s - INFO - [XIR]: Generated all graph outputs\n", GetTime().c_str());

    session.reset();
    printf("%s - INFO - [XIR]: Start to finalize ir graph session\n", GetTime().c_str());
    ret = ge::GEFinalize();
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Finalize ir graph session failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Finalize ir graph session success\n", GetTime().c_str());
    return SUCCESS;
}
