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
 * \file test_geir_lp_norm_reduce.cpp
 * \brief LpNormReduce 算子 GEIR 入图调用示例
 *
 * 构图 Data(x) -> LpNormReduce(p, axes, keepdim, epsilon) -> y，
 * 逐个 p 分支跑一遍 RunGraph，并与 host 侧 golden 比对。
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <string>
#include <vector>

#include "ge_api.h"
#include "ge_api_types.h"
#include "ge_error_codes.h"
#include "ge_ir_build.h"
#include "graph.h"
#include "tensor.h"
#include "types.h"
#include "ops_proto_nn.h"

// LpNormReduce belongs to ops_proto_nn.h. Data remains in the legacy domain in
// this CANN release, so declare only the small construction class needed here
// instead of including array_ops.h and reintroducing duplicate REG_OP classes.
namespace ge {
REG_OP(Data).INPUT(x, TensorType::ALL()).OUTPUT(y, TensorType::ALL()).ATTR(index, Int, 0).OP_END_FACTORY_REG(Data)
} // namespace ge

namespace {
constexpr int32_t FAILED = -1;
constexpr int32_t SUCCESS = 0;

constexpr int64_t P_SENTINEL_POS_INF = 2147483647LL;
constexpr int64_t P_SENTINEL_NEG_INF = -2147483648LL;
constexpr float EPSILON = 1.0e-12f;
constexpr float PRECISION_RELATIVE_TOLERANCE = 1.0e-4f;

// 用例：{2, 8} 的输入，沿 axis 1 归约，keepdim=false，输出 {2}
const std::vector<int64_t> g_xShape = {2, 8};
const std::vector<int64_t> g_yShape = {2};
const std::vector<int64_t> g_axes = {1};

struct PCase {
    int64_t p;
    const char* desc;
};

const std::vector<PCase> g_pCases = {
    {0, "p=0 -> count(x != 0)"},
    {1, "p=1 -> sum(|x|)"},
    {2, "p=2 -> sum(x*x)"},
    {3, "p=3 -> sum(|x|^3)"},
    {4, "p=4 -> sum(|x|^4)"},
    {P_SENTINEL_POS_INF, "p=INT32_MAX -> max(|x|)"},
    {P_SENTINEL_NEG_INF, "p=INT32_MIN -> min(|x|)"},
};

// host 侧真值：与 docs/REQUIREMENTS.md 的语义表一一对应
std::vector<float> HostGolden(const std::vector<float>& x, int64_t rows, int64_t cols, int64_t p)
{
    std::vector<float> out(static_cast<size_t>(rows), 0.0f);
    for (int64_t r = 0; r < rows; r++) {
        double acc = 0.0;
        double mx = 0.0;
        double mn = std::numeric_limits<double>::infinity();
        for (int64_t c = 0; c < cols; c++) {
            const double a = std::fabs(static_cast<double>(x[static_cast<size_t>(r * cols + c)]));
            mx = (a > mx) ? a : mx;
            mn = (a < mn) ? a : mn;
            if (p == 0) {
                acc += (a != 0.0) ? 1.0 : 0.0;
            } else if (p == 1) {
                acc += a;
            } else if (p != P_SENTINEL_POS_INF && p != P_SENTINEL_NEG_INF) {
                acc += std::pow(a, static_cast<double>(p));
            }
        }
        if (p == P_SENTINEL_POS_INF) {
            out[static_cast<size_t>(r)] = static_cast<float>(mx);
        } else if (p == P_SENTINEL_NEG_INF) {
            out[static_cast<size_t>(r)] = static_cast<float>(mn);
        } else {
            out[static_cast<size_t>(r)] = static_cast<float>(acc);
        }
    }
    return out;
}

std::vector<float> MakeInput(int64_t total)
{
    std::vector<float> data(static_cast<size_t>(total));
    for (int64_t i = 0; i < total; i++) {
        // 混入 0 与负值，覆盖 p=0 的计数语义和 abs 语义
        data[static_cast<size_t>(i)] = static_cast<float>((i % 5) - 2) * 0.5f;
    }
    return data;
}

void BuildGraph(int64_t p, const std::vector<float>& xData, ge::Graph& graph, std::vector<ge::Tensor>& inputs)
{
    ge::TensorDesc xDesc(ge::Shape(g_xShape), ge::FORMAT_ND, ge::DT_FLOAT);
    xDesc.SetRealDimCnt(g_xShape.size());
    auto placeholder = ge::op::Data("x_data").set_attr_index(0);
    placeholder.update_input_desc_x(xDesc);
    placeholder.update_output_desc_y(xDesc);

    const auto* inputBytes = static_cast<const uint8_t*>(static_cast<const void*>(xData.data()));
    ge::Tensor xTensor(xDesc, inputBytes, xData.size() * sizeof(float));
    inputs.push_back(xTensor);

    auto lpNormReduce = ge::op::LpNormReduce("lp_norm_reduce_0")
                            .set_input_x(placeholder)
                            .set_attr_p(p)
                            .set_attr_axes(g_axes)
                            .set_attr_keepdim(false)
                            .set_attr_epsilon(EPSILON);
    ge::TensorDesc yDesc(ge::Shape(g_yShape), ge::FORMAT_ND, ge::DT_FLOAT);
    lpNormReduce.update_output_desc_y(yDesc);

    std::vector<ge::Operator> graphInputs{placeholder};
    std::vector<ge::Operator> graphOutputs{lpNormReduce};
    graph.SetInputs(graphInputs).SetOutputs(graphOutputs);
}

int32_t RunOneCase(const PCase& pCase, const std::vector<float>& xData)
{
    ge::Graph graph(("lp_norm_reduce_graph_" + std::to_string(pCase.p)).c_str());
    std::vector<ge::Tensor> inputs;
    BuildGraph(pCase.p, xData, graph, inputs);

    std::map<ge::AscendString, ge::AscendString> buildOptions;
    auto session = std::unique_ptr<ge::Session>(new (std::nothrow) ge::Session(buildOptions));
    if (session == nullptr) {
        printf("[LpNormReduce] create session failed\n");
        return FAILED;
    }

    std::map<ge::AscendString, ge::AscendString> graphOptions;
    const uint32_t graphId = 0;
    ge::Status ret = session->AddGraph(graphId, graph, graphOptions);
    if (ret != ge::SUCCESS) {
        printf("[LpNormReduce] AddGraph failed for %s\n", pCase.desc);
        return FAILED;
    }

    std::vector<ge::Tensor> outputs;
    ret = session->RunGraph(graphId, inputs, outputs);
    if (ret != ge::SUCCESS) {
        printf("[LpNormReduce] RunGraph failed for %s\n", pCase.desc);
        return FAILED;
    }

    const std::vector<float> golden = HostGolden(xData, g_xShape[0], g_xShape[1], pCase.p);
    const size_t expectedBytes = golden.size() * sizeof(float);
    if (outputs.size() != 1U || outputs[0].GetData() == nullptr || outputs[0].GetSize() != expectedBytes) {
        printf("[LpNormReduce] invalid output for %s: count=%zu, bytes=%zu, expected=%zu\n", pCase.desc, outputs.size(),
               outputs.empty() ? 0U : outputs[0].GetSize(), expectedBytes);
        return FAILED;
    }
    const float* result = static_cast<const float*>(static_cast<const void*>(outputs[0].GetData()));
    bool ok = true;
    for (size_t i = 0; i < golden.size(); i++) {
        const float diff = std::fabs(result[i] - golden[i]);
        const float tol = PRECISION_RELATIVE_TOLERANCE * std::max(1.0f, std::fabs(golden[i]));
        if (!std::isfinite(result[i]) || !std::isfinite(golden[i]) || diff > tol) {
            ok = false;
            printf("[LpNormReduce] %s: y[%zu] = %f, expect %f\n", pCase.desc, i, result[i], golden[i]);
        }
    }
    printf("[LpNormReduce] %-40s : %s\n", pCase.desc, ok ? "PASS" : "FAIL");

    return ok ? SUCCESS : FAILED;
}

bool ParseScenario(const char* scenarioArg, size_t& scenario)
{
    scenario = 0;
    if (scenarioArg == nullptr) {
        return true;
    }

    char* end = nullptr;
    const long value = std::strtol(scenarioArg, &end, 10);
    if (end == scenarioArg || *end != '\0' || value < 0 || value >= static_cast<long>(g_pCases.size())) {
        std::printf("[LpNormReduce] invalid scenario '%s', expected [0, %zu)\n", scenarioArg, g_pCases.size());
        return false;
    }
    scenario = static_cast<size_t>(value);
    return true;
}
} // namespace

int main(int argc, char* argv[])
{
    size_t scenario = 0;
    if (!ParseScenario(argc < 2 ? nullptr : argv[1], scenario)) {
        return FAILED;
    }

    std::map<ge::AscendString, ge::AscendString> globalOptions = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    if (ge::GEInitialize(globalOptions) != ge::SUCCESS) {
        printf("[LpNormReduce] GEInitialize failed\n");
        return FAILED;
    }

    const std::vector<float> xData = MakeInput(g_xShape[0] * g_xShape[1]);
    const int32_t status = RunOneCase(g_pCases[scenario], xData);
    printf("[LpNormReduce] scenario %zu: %s\n", scenario, status == SUCCESS ? "PASS" : "FAIL");

    if (ge::GEFinalize() != ge::SUCCESS) {
        printf("[LpNormReduce] GEFinalize failed\n");
        return FAILED;
    }
    return status;
}
