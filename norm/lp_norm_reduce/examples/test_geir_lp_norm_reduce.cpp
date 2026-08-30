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
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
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
#include "array_ops.h"

#include "../op_graph/lp_norm_reduce_proto.h"

namespace {
constexpr int32_t FAILED = -1;
constexpr int32_t SUCCESS = 0;

constexpr int64_t P_SENTINEL_POS_INF = 2147483647LL;
constexpr int64_t P_SENTINEL_NEG_INF = -2147483648LL;

// 用例：{2, 8} 的输入，沿 axis 1 归约，keepdim=false，输出 {2}
const std::vector<int64_t> X_SHAPE = {2, 8};
const std::vector<int64_t> Y_SHAPE = {2};
const std::vector<int64_t> AXES = {1};

struct PCase {
    int64_t p;
    const char* desc;
};

const std::vector<PCase> P_CASES = {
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

int32_t BuildGraph(ge::Graph& graph, int64_t p, std::vector<ge::Tensor>& inputs, const std::vector<float>& xData)
{
    ge::TensorDesc xDesc(ge::Shape(X_SHAPE), ge::FORMAT_ND, ge::DT_FLOAT);
    xDesc.SetRealDimCnt(X_SHAPE.size());
    auto placeholder = ge::op::Data("x_data").set_attr_index(0);
    placeholder.update_input_desc_x(xDesc);
    placeholder.update_output_desc_y(xDesc);

    ge::Tensor xTensor(xDesc, reinterpret_cast<const uint8_t*>(xData.data()), xData.size() * sizeof(float));
    inputs.push_back(xTensor);

    auto lpNormReduce = ge::op::LpNormReduce("lp_norm_reduce_0")
                            .set_input_x(placeholder)
                            .set_attr_p(p)
                            .set_attr_axes(AXES)
                            .set_attr_keepdim(false)
                            .set_attr_epsilon(1e-12f);
    ge::TensorDesc yDesc(ge::Shape(Y_SHAPE), ge::FORMAT_ND, ge::DT_FLOAT);
    lpNormReduce.update_output_desc_y(yDesc);

    std::vector<ge::Operator> graphInputs{placeholder};
    std::vector<ge::Operator> graphOutputs{lpNormReduce};
    graph.SetInputs(graphInputs).SetOutputs(graphOutputs);
    return SUCCESS;
}

int32_t RunOneCase(const PCase& pcase, const std::vector<float>& xData, int32_t& passed)
{
    ge::Graph graph(("lp_norm_reduce_graph_" + std::to_string(pcase.p)).c_str());
    std::vector<ge::Tensor> inputs;
    if (BuildGraph(graph, pcase.p, inputs, xData) != SUCCESS) {
        printf("[LpNormReduce] build graph failed for %s\n", pcase.desc);
        return FAILED;
    }

    std::map<ge::AscendString, ge::AscendString> buildOptions;
    ge::Session* session = new (std::nothrow) ge::Session(buildOptions);
    if (session == nullptr) {
        printf("[LpNormReduce] create session failed\n");
        return FAILED;
    }

    std::map<ge::AscendString, ge::AscendString> graphOptions;
    const uint32_t graphId = 0;
    ge::Status ret = session->AddGraph(graphId, graph, graphOptions);
    if (ret != ge::SUCCESS) {
        printf("[LpNormReduce] AddGraph failed for %s\n", pcase.desc);
        delete session;
        return FAILED;
    }

    std::vector<ge::Tensor> outputs;
    ret = session->RunGraph(graphId, inputs, outputs);
    if (ret != ge::SUCCESS) {
        printf("[LpNormReduce] RunGraph failed for %s\n", pcase.desc);
        delete session;
        return FAILED;
    }

    const std::vector<float> golden = HostGolden(xData, X_SHAPE[0], X_SHAPE[1], pcase.p);
    const float* result = reinterpret_cast<const float*>(outputs[0].GetData());
    bool ok = true;
    for (size_t i = 0; i < golden.size(); i++) {
        const float diff = std::fabs(result[i] - golden[i]);
        const float tol = 1e-4f * std::max(1.0f, std::fabs(golden[i]));
        if (diff > tol) {
            ok = false;
            printf("[LpNormReduce] %s: y[%zu] = %f, expect %f\n", pcase.desc, i, result[i], golden[i]);
        }
    }
    printf("[LpNormReduce] %-40s : %s\n", pcase.desc, ok ? "PASS" : "FAIL");
    passed += ok ? 1 : 0;

    delete session;
    return ok ? SUCCESS : FAILED;
}

bool ParseScenario(int argc, char* argv[], size_t& scenario)
{
    scenario = 0;
    if (argc < 2) {
        return true;
    }

    char* end = nullptr;
    const long value = std::strtol(argv[1], &end, 10);
    if (end == argv[1] || *end != '\0' || value < 0 || value >= static_cast<long>(P_CASES.size())) {
        std::printf("[LpNormReduce] invalid scenario '%s', expected [0, %zu)\n", argv[1], P_CASES.size());
        return false;
    }
    scenario = static_cast<size_t>(value);
    return true;
}
} // namespace

int main(int argc, char* argv[])
{
    size_t scenario = 0;
    if (!ParseScenario(argc, argv, scenario)) {
        return FAILED;
    }

    std::map<ge::AscendString, ge::AscendString> globalOptions = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    if (ge::GEInitialize(globalOptions) != ge::SUCCESS) {
        printf("[LpNormReduce] GEInitialize failed\n");
        return FAILED;
    }

    const std::vector<float> xData = MakeInput(X_SHAPE[0] * X_SHAPE[1]);
    int32_t passed = 0;
    const int32_t status = RunOneCase(P_CASES[scenario], xData, passed);
    printf("[LpNormReduce] scenario %zu: %s\n", scenario, status == SUCCESS ? "PASS" : "FAIL");

    ge::GEFinalize();
    return status;
}
