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
 * \file test_geir_lp_norm_reduce_v2.cpp
 * \brief LpNormReduceV2 算子 GE IR 图模式调用样例。
 *
 * 样例配置：
 *   x       : DT_FLOAT, shape = [32, 1024]，每元素填充 2.0f
 *   p       : 2.0
 *   axes    : {1}
 *   keepdim : false
 *   epsilon : 1e-12（Reduce 段不参与计算）
 *   y       : DT_FLOAT, shape = [32]
 *
 * 期望结果：y[i] = sum_{j=0..1023} |2.0f|^2 = 1024 * 4 = 4096.0f
 */

#include <iostream>
#include <stdint.h>
#include <string.h>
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
#include "../../op_graph/lp_norm_reduce_v2_proto.h"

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

int32_t GenDataFloat32(const vector<int64_t>& shapes, Tensor& inputTensor, TensorDesc& inputTensorDesc, float value)
{
    inputTensorDesc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (size_t i = 0; i < shapes.size(); i++) {
        size *= shapes[i];
    }
    const uint32_t byteSizeFloat32 = 4;
    uint32_t dataLen = size * byteSizeFloat32;
    float* pData = new (std::nothrow) float[size];
    for (size_t i = 0; i < size; ++i) {
        *(pData + i) = value;
    }
    inputTensor = Tensor(inputTensorDesc, (uint8_t*)pData, dataLen);
    return SUCCESS;
}

int CreateOppInGraph(DataType inDtype, vector<Tensor>& input, vector<Operator>& inputs, vector<Operator>& outputs,
                     Graph& graph)
{
    // 添加单算子定义到图中
    auto lpNormReduceV2_1 = op::LpNormReduceV2("lpNormReduceV2_1");

    // shape 定义：x = [32, 1024]，axes = {1}（属性），输出 y = [32]（keepdim=false 时 axis=1 被删除）
    vector<int64_t> xShape = {32, 1024};
    vector<int64_t> yShape = {32};

    // 输入 x：以 op::Data placeholder 注入，dtype = DT_FLOAT，每元素填 2.0f
    auto placeholderX = op::Data("placeholderX");
    TensorDesc xDesc = TensorDesc(ge::Shape(xShape), FORMAT_ND, inDtype);
    xDesc.SetPlacement(ge::kPlacementHost);
    xDesc.SetFormat(FORMAT_ND);
    Tensor tensorX;
    if (GenDataFloat32(xShape, tensorX, xDesc, 2.0f) != SUCCESS) {
        printf("%s - ERROR - [XIR]: Generate input data failed\n", GetTime().c_str());
        return FAILED;
    }
    placeholderX.update_input_desc_x(xDesc);
    placeholderX.update_output_desc_y(xDesc);
    input.push_back(tensorX);
    graph.AddOp(placeholderX);
    lpNormReduceV2_1.set_input_x(placeholderX);
    inputs.push_back(placeholderX);

    // 输出 y：dtype 与 x 一致，shape = [32]
    TensorDesc yDesc = TensorDesc(ge::Shape(yShape), FORMAT_ND, inDtype);
    lpNormReduceV2_1.update_output_desc_y(yDesc);

    // 属性：p = 2.0（平方和），axes = {1}，keepdim = false，epsilon = 1e-12
    lpNormReduceV2_1.set_attr_p(2.0f);
    lpNormReduceV2_1.set_attr_axes({1});
    lpNormReduceV2_1.set_attr_keepdim(false);
    lpNormReduceV2_1.set_attr_epsilon(1e-12f);

    outputs.push_back(lpNormReduceV2_1);
    return SUCCESS;
}

int main()
{
    const char* graphName = "tc_ge_irrun_test";
    Graph graph(graphName);
    vector<Tensor> input;

    printf("%s - INFO - [XIR]: Start to initialize ge using ge global options\n", GetTime().c_str());
    map<AscendString, AscendString> globalOptions = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    if (ge::GEInitialize(globalOptions) != SUCCESS) {
        printf("%s - ERROR - [XIR]: Initialize ge using ge global options failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Initialize ge using ge global options success\n", GetTime().c_str());

    vector<Operator> inputs{};
    vector<Operator> outputs{};
    DataType inDtype = DT_FLOAT;

    if (CreateOppInGraph(inDtype, input, inputs, outputs, graph) != SUCCESS) {
        printf("%s - ERROR - [XIR]: Create graph failed\n", GetTime().c_str());
        return FAILED;
    }

    if (!inputs.empty() && !outputs.empty()) {
        graph.SetInputs(inputs).SetOutputs(outputs);
    }

    map<AscendString, AscendString> buildOptions = {};
    printf("%s - INFO - [XIR]: Start to create ir session using build options\n", GetTime().c_str());
    ge::Session* session = new Session(buildOptions);
    if (session == nullptr) {
        printf("%s - ERROR - [XIR]: Create ir session using build options failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Create ir session using build options success\n", GetTime().c_str());

    uint32_t graphId = 0;
    map<AscendString, AscendString> graphOptions = {};
    if (session->AddGraph(graphId, graph, graphOptions) != SUCCESS) {
        printf("%s - ERROR - [XIR]: Add ir compute graph to ir session failed\n", GetTime().c_str());
        delete session;
        GEFinalize();
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Session add ir compute graph to ir session success\n", GetTime().c_str());

    printf("%s - INFO - [XIR]: Start to run ir compute graph\n", GetTime().c_str());
    vector<Tensor> output;
    if (session->RunGraph(graphId, input, output) != SUCCESS) {
        printf("%s - ERROR - [XIR]: Run graph failed\n", GetTime().c_str());
        delete session;
        GEFinalize();
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Session run ir compute graph success\n", GetTime().c_str());

    // 结果校验：y[i] = sum_j |2.0f|^2 = 1024 * 4 = 4096.0f
    const float expected = 4096.0f;
    bool checkPass = true;
    for (size_t i = 0; i < output.size(); i++) {
        int64_t outputNum = output[i].GetTensorDesc().GetShape().GetShapeSize();
        float* resultData = (float*)output[i].GetData();
        for (int64_t j = 0; j < outputNum; j++) {
            float diff = resultData[j] - expected;
            if (diff < 0) {
                diff = -diff;
            }
            if (diff > 1e-3f) {
                checkPass = false;
            }
            LOG_PRINT("result[%ld] is: %f\n", j, resultData[j]);
        }
    }

    printf("%s - INFO - [XIR]: Start to finalize ir graph session\n", GetTime().c_str());
    if (ge::GEFinalize() != SUCCESS) {
        printf("%s - ERROR - [XIR]: Finalize ir graph session failed\n", GetTime().c_str());
        return FAILED;
    }
    delete session;
    printf("%s - INFO - [XIR]: Finalize ir graph session success\n", GetTime().c_str());

    if (!checkPass) {
        printf("%s - ERROR - [XIR]: Check result failed, expect %f\n", GetTime().c_str(), expected);
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Check result success, all values equal %f\n", GetTime().c_str(), expected);
    return SUCCESS;
}
