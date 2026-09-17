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
 * @file test_geir_fused_bias_leaky_relu_dynamic.cpp
 * @brief FusedBiasLeakyRelu GE IR 动态 shape 调用示例
 *
 * 覆盖两种动态 shape 场景：
 *   场景一 (-1)：维度已知、每维大小未知，ND tensor shape = {-1, -1}
 *   场景二 (-2)：维度和大小均未知，ND tensor shape = {-2}
 *
 * 每个场景构图后用多组实际 shape 喂图验证 RunGraph 是否成功 + 输出 shape 是否正确。
 *
 * 算子接口（REG_OP FusedBiasLeakyRelu）：
 *   2 输入: x (ND), bias (ND, same shape as x)
 *   2 属性: negative_slope (Float, 默认 0.2), scale (Float, 默认 1.414213562373)
 *   1 输出: y (ND, same shape as x)
 *
 * Formula:
 *   t = x + bias
 *   y = (t >= 0) ? t * scale : t * negative_slope * scale
 */

#include <iostream>
#include <fstream>
#include <string.h>
#include <stdint.h>
#include <vector>
#include <string>
#include <map>
#include <ctime>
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

#include "../op_graph/fused_bias_leaky_relu_proto.h"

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

static uint32_t GetDataTypeSize(DataType dt)
{
    if (dt == ge::DT_FLOAT) {
        return 4;
    } else if (dt == ge::DT_FLOAT16 || dt == ge::DT_BF16) {
        return 2;
    } else if (dt == ge::DT_INT8 || dt == ge::DT_UINT8) {
        return 1;
    } else if (dt == ge::DT_INT32 || dt == ge::DT_UINT32) {
        return 4;
    } else if (dt == ge::DT_INT64 || dt == ge::DT_UINT64) {
        return 8;
    }
    return 4;
}

static string ShapeToStr(const vector<int64_t>& shape)
{
    string s = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        s += std::to_string(shape[i]);
        if (i + 1 < shape.size())
            s += ",";
    }
    s += "]";
    return s;
}

static int64_t ShapeSize(const vector<int64_t>& shape)
{
    int64_t n = 1;
    for (auto d : shape) {
        n *= d;
    }
    return n;
}

static Tensor MakeNdTensor(const vector<int64_t>& shape, DataType dtype, float fillValue, TensorDesc& desc)
{
    desc = TensorDesc(ge::Shape(shape), FORMAT_ND, dtype);
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetFormat(FORMAT_ND);
    desc.SetRealDimCnt(shape.size());
    int64_t n = ShapeSize(shape);
    uint32_t elemSize = GetDataTypeSize(dtype);
    std::vector<uint8_t> buf(n * elemSize, 0);
    if (dtype == DT_FLOAT) {
        float* p = reinterpret_cast<float*>(buf.data());
        for (int64_t i = 0; i < n; ++i) {
            p[i] = fillValue + static_cast<float>(i) * 0.01f;
        }
    } else if (dtype == DT_FLOAT16) {
        for (int64_t i = 0; i < n; ++i) {
            float v = fillValue + static_cast<float>(i) * 0.01f;
            uint16_t fp16;
            uint32_t fp32;
            std::memcpy(&fp32, &v, sizeof(fp32));
            uint16_t sign = (fp32 >> 31) & 0x1;
            uint16_t exp = (fp32 >> 23) & 0xFF;
            uint16_t mant = (fp32 >> 13) & 0x3FF;
            if (exp >= 113 && exp <= 142) {
                fp16 = (sign << 15) | ((exp - 112) << 10) | mant;
            } else if (exp < 113) {
                fp16 = static_cast<uint16_t>(sign << 15);
            } else {
                fp16 = (sign << 15) | 0x7C00;
            }
            std::memcpy(buf.data() + i * 2, &fp16, 2);
        }
    }
    return Tensor(desc, buf.data(), buf.size());
}

static void ComputeGolden(const float* x, const float* bias, float* output, int64_t size, float negativeSlope,
                          float scale)
{
    for (int64_t i = 0; i < size; ++i) {
        float t = x[i] + bias[i];
        if (t >= 0.0f) {
            output[i] = t * scale;
        } else {
            output[i] = t * negativeSlope * scale;
        }
    }
}

static int AddDataInput(int index, const string& name, const vector<int64_t>& shape, DataType dtype, Graph& graph,
                        vector<Operator>& inputs, std::function<void(Operator&)> portSetter,
                        std::function<void(const TensorDesc&)> descSetter)
{
    auto data = op::Data(name.c_str()).set_attr_index(index);
    TensorDesc desc = TensorDesc(ge::Shape(shape), FORMAT_ND, dtype);
    desc.SetFormat(FORMAT_ND);
    desc.SetRealDimCnt(shape.size());
    data.update_input_desc_x(desc);
    data.update_output_desc_y(desc);
    graph.AddOp(data);
    portSetter(data);
    descSetter(desc);
    inputs.push_back(data);
    return SUCCESS;
}

static int CreateOppInGraph(const vector<int64_t>& tensorShape, DataType dtype, vector<Operator>& inputs,
                            vector<Operator>& outputs, Graph& graph)
{
    auto op1 = op::FusedBiasLeakyRelu("fused_bias_leaky_relu_dyn");
    op1.set_attr_negative_slope(0.2f);
    op1.set_attr_scale(1.414213562373f);

    AddDataInput(
        0, "x", tensorShape, dtype, graph, inputs, [&](Operator& d) { op1.set_input_x(d); },
        [&](const TensorDesc& d) { op1.update_input_desc_x(d); });

    AddDataInput(
        1, "bias", tensorShape, dtype, graph, inputs, [&](Operator& d) { op1.set_input_bias(d); },
        [&](const TensorDesc& d) { op1.update_input_desc_bias(d); });

    TensorDesc outDesc = TensorDesc(ge::Shape(tensorShape), FORMAT_ND, dtype);
    outDesc.SetFormat(FORMAT_ND);
    outDesc.SetRealDimCnt(tensorShape.size());
    op1.update_output_desc_y(outDesc);

    outputs.push_back(op1);
    return SUCCESS;
}

static vector<ge::Tensor> MakeFeeds(const vector<int64_t>& actualShape, DataType dtype)
{
    vector<ge::Tensor> feeds;
    TensorDesc desc;
    feeds.push_back(MakeNdTensor(actualShape, dtype, 1.0f, desc));
    feeds.push_back(MakeNdTensor(actualShape, dtype, 0.5f, desc));
    return feeds;
}

static bool VerifyOutputShape(const vector<int64_t>& expected, const ge::Shape& actual)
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

static int RunDynamicScenario(const string& scenarioName, const vector<int64_t>& graphShape,
                              const vector<vector<int64_t>>& testShapes, DataType dtype)
{
    printf("\n%s\n", "============================================================");
    printf("%s - INFO - [XIR]: Scenario: %s, graph shape = %s, dtype = %d\n", GetTime().c_str(), scenarioName.c_str(),
           ShapeToStr(graphShape).c_str(), static_cast<int>(dtype));
    printf("%s\n", "============================================================");

    const char* graph_name = "fused_bias_leaky_relu_geir_dynamic";
    Graph graph(graph_name);
    vector<Operator> inputs{};
    vector<Operator> outputs{};

    if (CreateOppInGraph(graphShape, dtype, inputs, outputs, graph) != SUCCESS) {
        printf("%s - ERROR - [XIR]: Create graph failed for %s\n", GetTime().c_str(), scenarioName.c_str());
        return FAILED;
    }
    graph.SetInputs(inputs).SetOutputs(outputs);

    std::map<AscendString, AscendString> build_options = {};
    ge::Session* session = new Session(build_options);
    if (session == nullptr) {
        printf("%s - ERROR - [XIR]: Create session failed\n", GetTime().c_str());
        return FAILED;
    }

    std::map<AscendString, AscendString> graph_options = {};
    uint32_t graph_id = 0;
    Status ret = session->AddGraph(graph_id, graph, graph_options);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: AddGraph failed for %s\n", GetTime().c_str(), scenarioName.c_str());
        ge::AscendString error_msg = ge::GEGetErrorMsgV2();
        std::cout << "Error message: " << error_msg.GetString() << std::endl;
        delete session;
        return FAILED;
    }
    printf("%s - INFO - [XIR]: AddGraph success (%s, shape=%s)\n", GetTime().c_str(), scenarioName.c_str(),
           ShapeToStr(graphShape).c_str());

    int passCount = 0;
    int failCount = 0;

    for (size_t t = 0; t < testShapes.size(); ++t) {
        const auto& shape = testShapes[t];
        printf("\n%s - INFO - [XIR]: [%s] Testing actual shape %s\n", GetTime().c_str(), scenarioName.c_str(),
               ShapeToStr(shape).c_str());

        vector<ge::Tensor> feeds = MakeFeeds(shape, dtype);
        vector<ge::Tensor> output;
        ret = session->RunGraph(graph_id, feeds, output);
        if (ret != SUCCESS) {
            printf("%s - ERROR - [XIR]: [%s] RunGraph failed for shape %s\n", GetTime().c_str(), scenarioName.c_str(),
                   ShapeToStr(shape).c_str());
            ge::AscendString error_msg = ge::GEGetErrorMsgV2();
            std::cout << "Error message: " << error_msg.GetString() << std::endl;
            failCount++;
            continue;
        }

        if (output.size() != 1) {
            printf("%s - ERROR - [XIR]: [%s] Expected 1 output, got %d\n", GetTime().c_str(), scenarioName.c_str(),
                   static_cast<int>(output.size()));
            failCount++;
            continue;
        }

        auto outShape = output[0].GetTensorDesc().GetShape();
        bool shapeMatch = VerifyOutputShape(shape, outShape);
        std::cout << "  output[0] (y) shape = [";
        for (size_t k = 0; k < outShape.GetDimNum(); ++k) {
            std::cout << outShape.GetDim(k) << (k + 1 < outShape.GetDimNum() ? "," : "");
        }
        std::cout << "], dtype = " << output[0].GetTensorDesc().GetDataType() << (shapeMatch ? " ✓" : " ✗")
                  << std::endl;

        if (shapeMatch) {
            printf("%s - INFO - [XIR]: [%s] shape %s PASSED\n", GetTime().c_str(), scenarioName.c_str(),
                   ShapeToStr(shape).c_str());
            passCount++;
        } else {
            printf("%s - ERROR - [XIR]: [%s] shape %s FAILED (shape mismatch)\n", GetTime().c_str(),
                   scenarioName.c_str(), ShapeToStr(shape).c_str());
            failCount++;
        }
    }

    printf("\n%s - INFO - [XIR]: [%s] summary: %d/%d passed\n", GetTime().c_str(), scenarioName.c_str(), passCount,
           static_cast<int>(testShapes.size()));

    delete session;
    return (failCount > 0) ? FAILED : SUCCESS;
}

int main(int argc, char* argv[])
{
    (void)argc;
    (void)argv;

    printf("%s - INFO - [XIR]: FusedBiasLeakyRelu GE IR Dynamic Shape Example\n", GetTime().c_str());
    printf("%s - INFO - [XIR]: Start to initialize ge\n", GetTime().c_str());
    std::map<AscendString, AscendString> global_options = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(global_options);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Initialize ge failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Initialize ge success\n", GetTime().c_str());

    int totalFail = 0;
    DataType dtype = DT_FLOAT;

    // ====================================================================
    // 场景一：-1（动态 shape，维度已知、每维大小未知）
    // graph 声明 shape = {-1, -1}，表示 2D 但每维大小未知
    // ====================================================================
    {
        vector<int64_t> graphShape = {-1, -1};
        vector<vector<int64_t>> testShapes = {{2, 4}, {8, 16}, {1, 128}, {4, 4}, {16, 32}};
        if (RunDynamicScenario("DynamicShape(-1)", graphShape, testShapes, dtype) != SUCCESS) {
            totalFail++;
        }
    }

    // ====================================================================
    // 场景二：-2（动态 rank，维度和大小均未知）
    // graph 声明 shape = {-2}，表示 rank 和每维大小均未知
    // ====================================================================
    {
        vector<int64_t> graphShape = {-2};
        vector<vector<int64_t>> testShapes = {{128}, {2, 64}, {4, 4, 8}, {2, 4, 4, 4}, {1, 1}};
        if (RunDynamicScenario("DynamicRank(-2)", graphShape, testShapes, dtype) != SUCCESS) {
            totalFail++;
        }
    }

    ret = ge::GEFinalize();
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Finalize failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Finalize success\n", GetTime().c_str());

    if (totalFail > 0) {
        printf("\n%s - ERROR - [XIR]: Dynamic shape verification FAILED (%d scenario(s) failed)\n", GetTime().c_str(),
               totalFail);
        return FAILED;
    }

    printf("\n%s - INFO - [XIR]: Dynamic shape verification PASSED (all scenarios)\n", GetTime().c_str());
    return SUCCESS;
}
