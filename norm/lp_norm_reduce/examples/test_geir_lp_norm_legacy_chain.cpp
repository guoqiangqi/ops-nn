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
 * \file test_geir_lp_norm_legacy_chain.cpp
 * \brief GEIR example for the complete LpNormReduce -> LpNormUpdate legacy chain.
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

// Keep the public NN domain header as the single source of operator classes.
// Data is still owned by the legacy domain, so provide only its construction
// class locally instead of including the duplicate-heavy compatibility header.
namespace ge {
REG_OP(Data).INPUT(x, TensorType::ALL()).OUTPUT(y, TensorType::ALL()).ATTR(index, Int, 0).OP_END_FACTORY_REG(Data)
} // namespace ge

namespace {
constexpr int32_t FAILED = -1;
constexpr int32_t SUCCESS = 0;
constexpr int64_t P_POS_INF = 2147483647LL;
constexpr int64_t P_NEG_INF = -2147483648LL;
constexpr int64_t P_TWO = 2;
constexpr float EPSILON = 1.0e-12f;
constexpr float PRECISION_RELATIVE_TOLERANCE = 1.0e-4f;

// CANN 9.0 has the legacy LpNormUpdate implementation but does not publish its
// generated C++ operator class in ops_proto_nn.h.  A bare ge::Operator only
// records the type string, so register the construction schema locally.  This
// deliberately avoids REG_OP: the canonical prototype remains the only global
// factory registration on CANN releases that do publish it.
class LegacyLpNormUpdate final : public ge::Operator {
public:
    explicit LegacyLpNormUpdate(const char* name) : ge::Operator(name, "LpNormUpdate")
    {
        InputRegister("x");
        OutputRegister("y");
        AttrRegister("p", int64_t{2});
        AttrRegister("epsilon", EPSILON);
    }
};

const std::vector<int64_t> g_xShape = {2, 8};
const std::vector<int64_t> g_yShape = {2};
const std::vector<int64_t> g_axes = {1};

struct PCase {
    int64_t p;
    const char* description;
};

const std::vector<PCase> g_pCases = {
    {0, "p=0 count then identity root"},
    {1, "p=1 absolute sum then identity root"},
    {2, "p=2 squared sum then sqrt"},
    {3, "p=3 power sum then cube root"},
    {4, "p=4 power sum then fourth root"},
    {P_POS_INF, "p=INT32_MAX max then identity root"},
    {P_NEG_INF, "p=INT32_MIN min then identity root"},
};

std::vector<float> MakeInput()
{
    std::vector<float> data(static_cast<size_t>(g_xShape[0] * g_xShape[1]));
    for (size_t i = 0; i < data.size(); i++) {
        data[i] = static_cast<float>((static_cast<int64_t>(i) % 7) - 3) * 0.5f;
    }
    return data;
}

std::vector<float> HostGolden(const std::vector<float>& input, int64_t p)
{
    const int64_t rows = g_xShape[0];
    const int64_t columns = g_xShape[1];
    std::vector<float> output(static_cast<size_t>(rows), 0.0f);
    for (int64_t row = 0; row < rows; row++) {
        double reduced = 0.0;
        double maximum = 0.0;
        double minimum = std::numeric_limits<double>::infinity();
        for (int64_t column = 0; column < columns; column++) {
            const double value = std::fabs(static_cast<double>(input[static_cast<size_t>(row * columns + column)]));
            maximum = std::max(maximum, value);
            minimum = std::min(minimum, value);
            if (p == 0) {
                reduced += (value != 0.0) ? 1.0 : 0.0;
            } else if (p == 1) {
                reduced += value;
            } else if (p != P_POS_INF && p != P_NEG_INF) {
                reduced += std::pow(value, static_cast<double>(p));
            }
        }
        if (p == P_POS_INF) {
            reduced = maximum;
        } else if (p == P_NEG_INF) {
            reduced = minimum;
        }

        double rooted = reduced;
        if (p == P_TWO) {
            rooted = std::sqrt(std::max(reduced, 0.0));
        } else if (p > P_TWO && p != P_POS_INF) {
            rooted = std::pow(std::max(reduced, 0.0), 1.0 / static_cast<double>(p));
        }
        output[static_cast<size_t>(row)] = static_cast<float>(std::max(rooted, static_cast<double>(EPSILON)));
    }
    return output;
}

bool BuildGraph(int64_t p, const std::vector<float>& inputData, ge::Graph& graph, std::vector<ge::Tensor>& inputs)
{
    ge::TensorDesc xDesc(ge::Shape(g_xShape), ge::FORMAT_ND, ge::DT_FLOAT);
    xDesc.SetRealDimCnt(g_xShape.size());
    auto data = ge::op::Data("x_data").set_attr_index(0);
    data.update_input_desc_x(xDesc);
    data.update_output_desc_y(xDesc);
    const auto* inputBytes = static_cast<const uint8_t*>(static_cast<const void*>(inputData.data()));
    inputs.emplace_back(xDesc, inputBytes, inputData.size() * sizeof(float));

    ge::TensorDesc yDesc(ge::Shape(g_yShape), ge::FORMAT_ND, ge::DT_FLOAT);
    auto reduce = ge::op::LpNormReduce("lp_norm_reduce")
                      .set_input_x(data)
                      .set_attr_p(p)
                      .set_attr_axes(g_axes)
                      .set_attr_keepdim(false)
                      .set_attr_epsilon(EPSILON);
    reduce.update_output_desc_y(yDesc);

    LegacyLpNormUpdate update("lp_norm_update");
    update.SetInput("x", reduce).SetAttr("p", p).SetAttr("epsilon", EPSILON);
    if (update.UpdateOutputDesc("y", yDesc) != ge::GRAPH_SUCCESS) {
        std::printf("[legacy-chain] failed to update LpNormUpdate output description\n");
        return false;
    }

    graph.SetInputs({data}).SetOutputs({update});
    return true;
}

bool CompareOutput(const ge::Tensor& output, const std::vector<float>& golden, const PCase& pCase)
{
    if (golden.size() > std::numeric_limits<size_t>::max() / sizeof(float)) {
        std::printf("[legacy-chain] %s: golden size overflow\n", pCase.description);
        return false;
    }
    const size_t expectedBytes = golden.size() * sizeof(float);
    if (output.GetData() == nullptr || output.GetSize() != expectedBytes) {
        std::printf("[legacy-chain] %s: invalid output bytes=%zu, expected=%zu\n", pCase.description, output.GetSize(),
                    expectedBytes);
        return false;
    }
    const auto* actual = static_cast<const float*>(static_cast<const void*>(output.GetData()));
    bool passed = true;
    for (size_t i = 0; i < golden.size(); i++) {
        const float tolerance = PRECISION_RELATIVE_TOLERANCE * std::max(1.0f, std::fabs(golden[i]));
        if (!std::isfinite(actual[i]) || !std::isfinite(golden[i]) || std::fabs(actual[i] - golden[i]) > tolerance) {
            std::printf("[legacy-chain] %s: y[%zu]=%f, expected=%f\n", pCase.description, i, actual[i], golden[i]);
            passed = false;
        }
    }
    return passed;
}

bool RunCase(const std::vector<float>& inputData, const PCase& pCase)
{
    ge::Graph graph(("lp_norm_legacy_chain_" + std::to_string(pCase.p)).c_str());
    std::vector<ge::Tensor> inputs;
    if (!BuildGraph(pCase.p, inputData, graph, inputs)) {
        return false;
    }

    std::map<ge::AscendString, ge::AscendString> options;
    auto session = std::unique_ptr<ge::Session>(new (std::nothrow) ge::Session(options));
    if (session == nullptr) {
        return false;
    }

    constexpr uint32_t GRAPH_ID = 0;
    bool passed = session->AddGraph(GRAPH_ID, graph, options) == ge::SUCCESS;
    std::vector<ge::Tensor> outputs;
    if (passed) {
        passed = session->RunGraph(GRAPH_ID, inputs, outputs) == ge::SUCCESS;
    }
    if (passed) {
        passed = outputs.size() == 1 && CompareOutput(outputs[0], HostGolden(inputData, pCase.p), pCase);
    }
    std::printf("[legacy-chain] %-46s : %s\n", pCase.description, passed ? "PASS" : "FAIL");
    return passed;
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
        std::printf("[legacy-chain] invalid scenario '%s', expected [0, %zu)\n", scenarioArg, g_pCases.size());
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
        std::printf("[legacy-chain] GEInitialize failed\n");
        return FAILED;
    }

    const std::vector<float> inputData = MakeInput();
    const bool passed = RunCase(inputData, g_pCases[scenario]);
    std::printf("[legacy-chain] scenario %zu: %s\n", scenario, passed ? "PASS" : "FAIL");
    if (ge::GEFinalize() != ge::SUCCESS) {
        std::printf("[legacy-chain] GEFinalize failed\n");
        return FAILED;
    }
    return passed ? SUCCESS : FAILED;
}
