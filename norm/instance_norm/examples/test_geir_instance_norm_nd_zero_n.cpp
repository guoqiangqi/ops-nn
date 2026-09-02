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
 * \file test_geir_instance_norm_nd_zero_n.cpp
 * \brief 复现 InstanceNorm ND 格式 N=0 除零 UB（issue #5010）
 *
 * 修复前：tiling 阶段 GetShapeAttrsInfo 第138行 r = GetShapeSize() / 0 / C
 *        → 整数除零 UB → 宿主机 SIGFPE 崩溃或静默错误
 * 修复后：OP_CHECK_IF 前置拦截 → GRAPH_FAILED → 图编译失败（可预期）
 *
 * 编译（在 950 环境）：
 *   source /usr/local/Ascend/ascend-toolkit/set_env.sh
 *   g++ -std=c++17 test_geir_instance_norm_nd_zero_n.cpp -o test_instancenorm_zero_n \
 *       -lge_runner -lacl -lascendcl -lstdc++ -lpthread \
 *       -I/usr/local/Ascend/ascend-toolkit/latest/include \
 *       -I/usr/local/Ascend/ascend-toolkit/latest/include/graph \
 *       -L/usr/local/Ascend/ascend-toolkit/latest/lib64
 *
 * 运行：
 *   ./test_instancenorm_zero_n
 *
 * 预期（修复前）：进程崩溃 / 段错误 / 无输出
 * 预期（修复后）：Run graph failed，进程正常退出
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

#include "../op_graph/instance_norm_proto.h"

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
    } else if (dt == ge::DT_FLOAT16 || dt == ge::DT_BF16) {
        return 2;
    }
    return 4;
}

int32_t GenDataFloat32(vector<int64_t> shapes, Tensor& input_tensor, TensorDesc& input_tensor_desc, float value)
{
    input_tensor_desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (uint32_t i = 0; i < shapes.size(); i++) {
        size *= shapes[i];
    }
    uint32_t data_len = size * 4;
    float* pData = new (std::nothrow) float[size > 0 ? size : 1];
    for (size_t i = 0; i < (size > 0 ? size : 1); ++i) {
        *(pData + i) = value;
    }
    input_tensor = Tensor(input_tensor_desc, (uint8_t*)pData, data_len);
    return SUCCESS;
}

int CreateOppInGraph(DataType inDtype, std::vector<ge::Tensor>& input, std::vector<Operator>& inputs,
                     std::vector<Operator>& outputs, Graph& graph)
{
    Status ret = SUCCESS;
    auto instance_norm_op = op::InstanceNorm("instance_norm_op");

    // shape 定义：N=0 触发除零 UB（ND 格式第138行 r = GetShapeSize() / a1 / a0, a1=0）
    std::vector<int64_t> xShape = {0, 3, 2, 2};    // N=0, C=3, H=2, W=2
    std::vector<int64_t> gammaShape = {3};         // C=3
    std::vector<int64_t> meanShape = {0, 3, 1, 1}; // N=0, C=3, reduction=1

    // 输入 x
    vector<int64_t> x_placeholder_shape = xShape;
    auto x_placeholder = op::Data("placeholder_x").set_attr_index(0);
    TensorDesc x_desc = TensorDesc(ge::Shape(x_placeholder_shape), FORMAT_ND, inDtype);
    x_desc.SetPlacement(ge::kPlacementHost);
    x_desc.SetFormat(FORMAT_ND);
    Tensor x_tensor;
    ret = GenDataFloat32(x_placeholder_shape, x_tensor, x_desc, 0.77f);
    if (ret != SUCCESS) {
        printf("%s - ERROR - Generate x data failed\n", GetTime().c_str());
        return FAILED;
    }
    x_placeholder.update_input_desc_x(x_desc);
    input.push_back(x_tensor);
    graph.AddOp(x_placeholder);
    instance_norm_op.set_input_x(x_placeholder);

    // 输入 gamma
    vector<int64_t> gamma_placeholder_shape = gammaShape;
    auto gamma_placeholder = op::Data("placeholder_gamma").set_attr_index(1);
    TensorDesc gamma_desc = TensorDesc(ge::Shape(gamma_placeholder_shape), FORMAT_ND, inDtype);
    gamma_desc.SetPlacement(ge::kPlacementHost);
    gamma_desc.SetFormat(FORMAT_ND);
    Tensor gamma_tensor;
    ret = GenDataFloat32(gamma_placeholder_shape, gamma_tensor, gamma_desc, 1.5f);
    if (ret != SUCCESS) {
        printf("%s - ERROR - Generate gamma data failed\n", GetTime().c_str());
        return FAILED;
    }
    gamma_placeholder.update_input_desc_x(gamma_desc);
    input.push_back(gamma_tensor);
    graph.AddOp(gamma_placeholder);
    instance_norm_op.set_input_gamma(gamma_placeholder);

    // 输入 beta
    vector<int64_t> beta_placeholder_shape = gammaShape;
    auto beta_placeholder = op::Data("placeholder_beta").set_attr_index(2);
    TensorDesc beta_desc = TensorDesc(ge::Shape(beta_placeholder_shape), FORMAT_ND, inDtype);
    beta_desc.SetPlacement(ge::kPlacementHost);
    beta_desc.SetFormat(FORMAT_ND);
    Tensor beta_tensor;
    ret = GenDataFloat32(beta_placeholder_shape, beta_tensor, beta_desc, 0.5f);
    if (ret != SUCCESS) {
        printf("%s - ERROR - Generate beta data failed\n", GetTime().c_str());
        return FAILED;
    }
    beta_placeholder.update_input_desc_x(beta_desc);
    input.push_back(beta_tensor);
    graph.AddOp(beta_placeholder);
    instance_norm_op.set_input_beta(beta_placeholder);

    inputs.push_back(x_placeholder);
    inputs.push_back(gamma_placeholder);
    inputs.push_back(beta_placeholder);

    // 输出 y
    TensorDesc y_desc = TensorDesc(ge::Shape(xShape), FORMAT_ND, inDtype);
    instance_norm_op.update_output_desc_y(y_desc);

    // 输出 mean
    TensorDesc mean_desc = TensorDesc(ge::Shape(meanShape), FORMAT_ND, inDtype);
    instance_norm_op.update_output_desc_mean(mean_desc);

    // 输出 variance
    TensorDesc variance_desc = TensorDesc(ge::Shape(meanShape), FORMAT_ND, inDtype);
    instance_norm_op.update_output_desc_variance(variance_desc);

    // 属性
    instance_norm_op.set_attr_data_format("ND");
    instance_norm_op.set_attr_epsilon(1e-5f);

    outputs.push_back(instance_norm_op);
    return SUCCESS;
}

int main(int argc, char* argv[])
{
    const char* graph_name = "instance_norm_nd_zero_n";
    Graph graph(graph_name);
    std::vector<ge::Tensor> input;

    printf("%s - INFO - Start GE initialize\n", GetTime().c_str());
    std::map<AscendString, AscendString> global_options = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(global_options);
    if (ret != SUCCESS) {
        printf("%s - ERROR - GEInitialize failed, ret=%d\n", GetTime().c_str(), ret);
        return FAILED;
    }
    printf("%s - INFO - GEInitialize success\n", GetTime().c_str());

    std::vector<Operator> inputs{};
    std::vector<Operator> outputs{};

    DataType inDtype = DT_FLOAT;

    ret = CreateOppInGraph(inDtype, input, inputs, outputs, graph);
    if (ret != SUCCESS) {
        printf("%s - ERROR - Create graph failed\n", GetTime().c_str());
        ge::GEFinalize();
        return FAILED;
    }
    printf("%s - INFO - Graph created with xShape={0,3,2,2}, format=ND\n", GetTime().c_str());

    if (!inputs.empty() && !outputs.empty()) {
        graph.SetInputs(inputs).SetOutputs(outputs);
    }

    std::map<AscendString, AscendString> build_options = {};
    printf("%s - INFO - Creating session\n", GetTime().c_str());
    ge::Session* session = new Session(build_options);
    if (session == nullptr) {
        printf("%s - ERROR - Create session failed\n", GetTime().c_str());
        ge::GEFinalize();
        return FAILED;
    }

    std::map<AscendString, AscendString> graph_options = {};
    uint32_t graph_id = 0;
    ret = session->AddGraph(graph_id, graph, graph_options);
    if (ret != SUCCESS) {
        printf("%s - ERROR - AddGraph failed, ret=%d\n", GetTime().c_str(), ret);
        delete session;
        ge::GEFinalize();
        return FAILED;
    }
    printf("%s - INFO - AddGraph success, starting RunGraph\n", GetTime().c_str());

    // === 关键：修复前此处会崩溃（tiling 除零 UB → SIGFPE） ===
    // === 修复后此处会返回失败（tiling 前置校验 → GRAPH_FAILED） ===
    std::vector<ge::Tensor> output;
    ret = session->RunGraph(graph_id, input, output);
    if (ret != SUCCESS) {
        printf("%s - INFO - RunGraph failed (expected after fix, ret=%d)\n", GetTime().c_str(), ret);
        delete session;
        ge::GEFinalize();
        printf("%s - INFO - Test PASSED: N=0 with ND format correctly rejected\n", GetTime().c_str());
        return SUCCESS;
    }

    printf("%s - INFO - RunGraph succeeded (unexpected for N=0)\n", GetTime().c_str());
    int output_num = output.size();
    for (int i = 0; i < output_num; i++) {
        int64_t output_shape_size = output[i].GetTensorDesc().GetShape().GetShapeSize();
        printf("output[%d] shape size = %ld\n", i, output_shape_size);
    }

    delete session;
    ge::GEFinalize();
    printf("%s - INFO - Test DONE\n", GetTime().c_str());
    return SUCCESS;
}
