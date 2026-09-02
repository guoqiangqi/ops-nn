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
 * @file test_geir_rms_norm_grad.cpp
 * @brief RmsNormGrad 图模式（GE IR）构图调用示例
 *
 * 算子公式（rstd = 1/Rms(x) 为正向中间结果，直接作为输入）：
 *   Mean(y) = 1/n * Σ (dy_i * g_i * x_i * rstd)
 *   dx_i = (dy_i * g_i - rstd * x_i * Mean(y)) * rstd
 *   dg_i = Σ_m (rstd * x_i * dy_i)（沿行求和）
 *
 * 本示例构造一张仅含 op::RmsNormGrad 节点的计算图并执行：
 *   dy{2,16} 全 1.0；x{2,16} 全 1.0；rstd{2} 全 0.5；gamma{16} 全 2.0
 *   => Mean(y) = 1*2*1*0.5 = 1.0
 *      dx = (1*2 - 0.5*1*1.0) * 0.5 = 0.75
 *      dgamma = 2 行 * (1*1*0.5) = 1.0
 * 校验图模式全链路：proto 注册 / infershape+inferDataType / tiling / kernel。
 */

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <functional>
#include <iostream>
#include <map>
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

#include "../op_graph/rms_norm_grad_proto.h"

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

static string GetTime()
{
    time_t timep;
    time(&timep);
    char tmp[64];
    strftime(tmp, sizeof(tmp), "%Y-%m-%d %H:%M:%S,000", localtime(&timep));
    return tmp;
}

// 生成全 value 的 fp32 常量输入 Tensor，缓冲登记到 allocBufs，RunGraph 完成后统一释放
static int32_t GenConstDataFloat32(const vector<int64_t>& shape, Tensor& tensor, TensorDesc& desc, float value,
                                   vector<float*>& allocBufs)
{
    desc.SetRealDimCnt(shape.size());
    size_t size = 1;
    for (auto d : shape) {
        size *= d;
    }
    uint32_t dataLen = size * sizeof(float);
    float* data = new (std::nothrow) float[size];
    if (data == nullptr) {
        LOG_PRINT("%s - ERROR - [XIR]: alloc input data (%zu floats) failed\n", GetTime().c_str(), size);
        return FAILED;
    }
    for (size_t i = 0; i < size; ++i) {
        data[i] = value;
    }
    tensor = Tensor(desc, (uint8_t*)data, dataLen);
    allocBufs.push_back(data);
    return SUCCESS;
}

// 构造 Data 占位节点并接到 target 的指定输入上
static int32_t AddDataInput(Graph& graph, const string& name, const vector<int64_t>& shape, float value,
                            const std::function<void(Operator&)>& setInput, vector<ge::Tensor>& input,
                            vector<Operator>& inputs, vector<float*>& allocBufs)
{
    auto data = op::Data(name.c_str()).set_attr_index(0);
    TensorDesc desc = TensorDesc(ge::Shape(shape), FORMAT_ND, DT_FLOAT);
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetFormat(FORMAT_ND);
    Tensor tensor;
    int32_t ret = GenConstDataFloat32(shape, tensor, desc, value, allocBufs);
    if (ret != SUCCESS) {
        LOG_PRINT("%s - ERROR - [XIR]: Generate input data failed\n", GetTime().c_str());
        return FAILED;
    }
    data.update_input_desc_x(desc);
    data.update_output_desc_y(desc);
    input.push_back(tensor);
    graph.AddOp(data);
    setInput(data);
    inputs.push_back(data);
    return SUCCESS;
}

static bool ValidateOutputMeta(const Tensor& tensor, const vector<int64_t>& expectedShape, const char* graphName,
                               const char* outputName)
{
    const TensorDesc desc = tensor.GetTensorDesc();
    bool valid = true;
    if (desc.GetShape().GetDims() != expectedShape) {
        LOG_PRINT("[CHECK][%s] %s shape mismatch\n", graphName, outputName);
        valid = false;
    }
    if (desc.GetDataType() != DT_FLOAT) {
        LOG_PRINT("[CHECK][%s] %s dtype %d != %d\n", graphName, outputName, static_cast<int32_t>(desc.GetDataType()),
                  static_cast<int32_t>(DT_FLOAT));
        valid = false;
    }
    if (desc.GetFormat() != FORMAT_ND) {
        LOG_PRINT("[CHECK][%s] %s format %d != %d\n", graphName, outputName, static_cast<int32_t>(desc.GetFormat()),
                  static_cast<int32_t>(FORMAT_ND));
        valid = false;
    }
    size_t expectedSize = sizeof(float);
    for (int64_t dim : expectedShape) {
        expectedSize *= static_cast<size_t>(dim);
    }
    if (tensor.GetSize() != expectedSize) {
        LOG_PRINT("[CHECK][%s] %s data size %zu != %zu\n", graphName, outputName, tensor.GetSize(), expectedSize);
        valid = false;
    }
    if (expectedSize > 0 && tensor.GetData() == nullptr) {
        LOG_PRINT("[CHECK][%s] %s data is null\n", graphName, outputName);
        valid = false;
    }
    return valid;
}

static bool Close(float actual, float expected, float tolerance)
{
    return std::isfinite(actual) && std::fabs(actual - expected) <= tolerance;
}

// 构造并运行一张仅含 RmsNormGrad 节点的图，校验输出。
static int32_t RunGraphCase(const char* graphName)
{
    Graph graph(graphName);
    std::vector<ge::Tensor> input;
    std::vector<Operator> inputs{};
    std::vector<Operator> outputs{};
    vector<float*> allocBufs; // 输入常量数据缓冲，RunGraph 完成后统一释放
    auto freeBufs = [&allocBufs]() {
        for (float* p : allocBufs) {
            delete[] p;
        }
        allocBufs.clear();
    };

    // 算子节点：dy/x shape {2,16}；rstd shape {2}；gamma shape {16}
    auto rmsNormGradOp = op::RmsNormGrad("rms_norm_grad_1");
    vector<int64_t> xShape = {2, 16};
    vector<int64_t> rstdShape = {2};
    vector<int64_t> gammaShape = {16};

    // 输入 dy：全 1.0
    int32_t ret = AddDataInput(
        graph, "placeholder_dy", xShape, 1.0f, [&rmsNormGradOp](Operator& op) { rmsNormGradOp.set_input_dy(op); },
        input, inputs, allocBufs);
    if (ret != SUCCESS) {
        freeBufs();
        return FAILED;
    }
    // 输入 x：全 1.0
    ret = AddDataInput(
        graph, "placeholder_x", xShape, 1.0f, [&rmsNormGradOp](Operator& op) { rmsNormGradOp.set_input_x(op); }, input,
        inputs, allocBufs);
    if (ret != SUCCESS) {
        freeBufs();
        return FAILED;
    }
    // 输入 rstd：全 0.5
    ret = AddDataInput(
        graph, "placeholder_rstd", rstdShape, 0.5f,
        [&rmsNormGradOp](Operator& op) { rmsNormGradOp.set_input_rstd(op); }, input, inputs, allocBufs);
    if (ret != SUCCESS) {
        freeBufs();
        return FAILED;
    }
    // 输入 gamma：全 2.0
    ret = AddDataInput(
        graph, "placeholder_gamma", gammaShape, 2.0f,
        [&rmsNormGradOp](Operator& op) { rmsNormGradOp.set_input_gamma(op); }, input, inputs, allocBufs);
    if (ret != SUCCESS) {
        freeBufs();
        return FAILED;
    }

    // 输出 dx / dgamma：声明输出 desc（dgamma 恒为 fp32）
    TensorDesc dxDesc = TensorDesc(ge::Shape(xShape), FORMAT_ND, DT_FLOAT);
    rmsNormGradOp.update_output_desc_dx(dxDesc);
    TensorDesc dgammaDesc = TensorDesc(ge::Shape(gammaShape), FORMAT_ND, DT_FLOAT);
    rmsNormGradOp.update_output_desc_dgamma(dgammaDesc);
    outputs.push_back(rmsNormGradOp);

    if (!inputs.empty() && !outputs.empty()) {
        graph.SetInputs(inputs).SetOutputs(outputs);
    }

    LOG_PRINT("%s - INFO - [XIR]: AddGraph + RunGraph (%s)\n", GetTime().c_str(), graphName);
    std::map<AscendString, AscendString> buildOptions = {};
    ge::Session* session = new Session(buildOptions);
    if (session == nullptr) {
        LOG_PRINT("%s - ERROR - [XIR]: Create session failed\n", GetTime().c_str());
        freeBufs();
        return FAILED;
    }
    std::map<AscendString, AscendString> graphOptions = {};
    uint32_t graphId = 0;
    Status status = session->AddGraph(graphId, graph, graphOptions);
    if (status != SUCCESS) {
        LOG_PRINT("%s - ERROR - [XIR]: AddGraph failed\n", GetTime().c_str());
        delete session;
        freeBufs();
        return FAILED;
    }

    std::vector<ge::Tensor> output;
    status = session->RunGraph(graphId, input, output);
    delete session;
    freeBufs(); // 输入数据已被 RunGraph 消费，统一释放
    if (status != SUCCESS) {
        LOG_PRINT("%s - ERROR - [XIR]: RunGraph failed\n", GetTime().c_str());
        return FAILED;
    }
    LOG_PRINT("%s - INFO - [XIR]: RunGraph success, outputs=%zu\n", GetTime().c_str(), output.size());

    // 校验：dx = (dy*gamma - rstd*x*Mean(y)) * rstd = 0.75；dgamma = Σ(dy*x*rstd) = 1.0
    const float expectDx = 0.75f;
    const float expectDgamma = 1.0f;
    int failCnt = 0;
    if (output.size() != 2) {
        LOG_PRINT("[CHECK][%s] output num %zu != 2\n", graphName, output.size());
        failCnt++;
    } else {
        const bool dxMetaValid = ValidateOutputMeta(output[0], xShape, graphName, "dx");
        const bool dgammaMetaValid = ValidateOutputMeta(output[1], gammaShape, graphName, "dgamma");
        if (!dxMetaValid || !dgammaMetaValid) {
            failCnt++;
        } else {
            const float* dxRes = reinterpret_cast<const float*>(output[0].GetData());
            int64_t dxSize = output[0].GetTensorDesc().GetShape().GetShapeSize();
            for (int64_t i = 0; i < dxSize; i++) {
                if (!Close(dxRes[i], expectDx, 1e-4f)) {
                    LOG_PRINT("dx[%ld] = %f, expect %f\n", i, dxRes[i], expectDx);
                    failCnt++;
                }
            }
            const float* dgammaRes = reinterpret_cast<const float*>(output[1].GetData());
            int64_t dgammaSize = output[1].GetTensorDesc().GetShape().GetShapeSize();
            for (int64_t i = 0; i < dgammaSize; i++) {
                if (!Close(dgammaRes[i], expectDgamma, 1e-4f)) {
                    LOG_PRINT("dgamma[%ld] = %f, expect %f\n", i, dgammaRes[i], expectDgamma);
                    failCnt++;
                }
            }
            LOG_PRINT("[CHECK][%s] dx[0]=%f dgamma[0]=%f\n", graphName, dxRes[0], dgammaRes[0]);
        }
    }
    LOG_PRINT("[CHECK][%s] %s\n", graphName, failCnt == 0 ? "PASS" : "FAIL");
    return failCnt == 0 ? SUCCESS : FAILED;
}

int main()
{
    LOG_PRINT("%s - INFO - [XIR]: GEInitialize\n", GetTime().c_str());
    std::map<AscendString, AscendString> globalOptions = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(globalOptions);
    if (ret != SUCCESS) {
        LOG_PRINT("%s - ERROR - [XIR]: GEInitialize failed\n", GetTime().c_str());
        return FAILED;
    }

    int failCnt = (RunGraphCase("rms_norm_grad_geir") != SUCCESS);

    LOG_PRINT("[CHECK] total fail: %d, %s\n", failCnt, failCnt == 0 ? "PASS" : "FAIL");
    ge::GEFinalize();
    return failCnt == 0 ? SUCCESS : FAILED;
}
