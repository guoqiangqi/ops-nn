/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*
 * ThnnFusedGruCell 动态 GEIR 样例：
 *   - 场景 unknown_dim_minus_1：输入声明含 -1（gates/hx 全 -1，bias -1），
 *     同一张图/同一 Session 连续 RunGraph 3 组具体 Shape，逐组校验全部输出；
 *   - 场景 unknown_rank_minus_2：输入声明精确为 [-2]，同图连续 RunGraph 3 组具体
 *     Shape（算子接口限定 rank==2，3 组具体 Shape 均为合法 rank-2，无法覆盖 3 种
 *     Rank 的约束冲突由转测报告单独呈报）。
 */

#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include "ge_api.h"
#include "ge_api_types.h"

#include "thnn_fused_gru_cell_geir_test_common.h"

namespace {

struct DynamicScenario {
    const char* name;
    std::vector<std::vector<int64_t>> declaredShapes;
    std::vector<thnn_geir_test::GruCaseShape> concreteShapes;
};

bool RunScenario(ge::Session& session, uint32_t graphId, const DynamicScenario& scenario)
{
    std::printf("Scenario %s, declared shape %s,%s,%s,%s,%s\n", scenario.name,
                thnn_geir_test::ShapeToJson(scenario.declaredShapes[0]).c_str(),
                thnn_geir_test::ShapeToJson(scenario.declaredShapes[1]).c_str(),
                thnn_geir_test::ShapeToJson(scenario.declaredShapes[2]).c_str(),
                thnn_geir_test::ShapeToJson(scenario.declaredShapes[3]).c_str(),
                thnn_geir_test::ShapeToJson(scenario.declaredShapes[4]).c_str());

    const std::string graphName = std::string("thnn_fused_gru_cell_") + scenario.name;
    ge::Graph graph(graphName.c_str());
    if (!thnn_geir_test::BuildGraph(graph, scenario.declaredShapes, scenario.name)) {
        return false;
    }
    std::map<ge::AscendString, ge::AscendString> graphOptions = {
        {"ge.exec.dynamicGraphExecuteMode", "dynamic_execute"}};
    if (scenario.declaredShapes[0].size() == 2U && scenario.declaredShapes[0][0] != -2) {
        graphOptions.emplace("ge.exec.dataInputsShapeRange",
                             "[1~64,3~192],[1~64,3~192],[1~64,1~64],[3~192],[3~192]");
    }
    if (session.AddGraph(graphId, graph, graphOptions) != ge::SUCCESS) {
        std::printf("Scenario %s AddGraph failure\n", scenario.name);
        return false;
    }

    size_t passed = 0;
    for (const thnn_geir_test::GruCaseShape& shape : scenario.concreteShapes) {
        const std::vector<int64_t> gatesShape = thnn_geir_test::GateShape(shape);
        const std::vector<int64_t> hxShape = thnn_geir_test::HxShape(shape);
        const std::vector<int64_t> biasShape = thnn_geir_test::BiasShape(shape);
        std::printf("Run concrete shape %s\n", thnn_geir_test::ShapeToJson(hxShape).c_str());

        std::vector<float> inputGates;
        std::vector<float> hiddenGates;
        std::vector<float> hx;
        std::vector<float> inputBias;
        std::vector<float> hiddenBias;
        thnn_geir_test::FillGates(shape.batch, 3 * shape.hidden, inputGates, 0);
        thnn_geir_test::FillGates(shape.batch, 3 * shape.hidden, hiddenGates, 4);
        thnn_geir_test::FillHx(shape.batch, shape.hidden, hx);
        thnn_geir_test::FillBias(3 * shape.hidden, inputBias, 0);
        thnn_geir_test::FillBias(3 * shape.hidden, hiddenBias, 2);

        ge::Tensor inputGatesTensor;
        ge::Tensor hiddenGatesTensor;
        ge::Tensor hxTensor;
        ge::Tensor inputBiasTensor;
        ge::Tensor hiddenBiasTensor;
        if (!thnn_geir_test::MakeTensor(gatesShape, inputGates, inputGatesTensor) ||
            !thnn_geir_test::MakeTensor(gatesShape, hiddenGates, hiddenGatesTensor) ||
            !thnn_geir_test::MakeTensor(hxShape, hx, hxTensor) ||
            !thnn_geir_test::MakeTensor(biasShape, inputBias, inputBiasTensor) ||
            !thnn_geir_test::MakeTensor(biasShape, hiddenBias, hiddenBiasTensor)) {
            return false;
        }
        std::vector<ge::Tensor> outputs;
        if (session.RunGraph(graphId, {inputGatesTensor, hiddenGatesTensor, hxTensor, inputBiasTensor,
                                       hiddenBiasTensor},
                             outputs) != ge::SUCCESS) {
            std::printf("Scenario %s RunGraph failure for %s\n", scenario.name,
                        thnn_geir_test::ShapeToJson(hxShape).c_str());
            return false;
        }
        const thnn_geir_test::GruReference reference = thnn_geir_test::ComputeReference(
            inputGates, hiddenGates, hx, inputBias, hiddenBias, shape.batch, shape.hidden);
        if (!thnn_geir_test::ValidateGruOutputs(outputs, shape, reference)) {
            std::printf("Scenario %s output validation failure for %s\n", scenario.name,
                        thnn_geir_test::ShapeToJson(hxShape).c_str());
            return false;
        }
        ++passed;
        std::printf("Shape, dtype and values PASSED for %s\n", thnn_geir_test::ShapeToJson(hxShape).c_str());
    }

    std::printf("Scenario %s summary: %zu/%zu passed\n", scenario.name, passed, scenario.concreteShapes.size());
    return passed == scenario.concreteShapes.size();
}

} // namespace

int main()
{
    std::map<ge::AscendString, ge::AscendString> globalOptions = {
        {"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}, {"ge.exec.dynamicInput", "1"}};
    if (ge::GEInitialize(globalOptions) != ge::SUCCESS) {
        std::printf("ThnnFusedGruCell dynamic GEIR initialization failure\n");
        return -1;
    }

    const std::vector<int64_t> gatesUnknownDim = {-1, -1};
    const std::vector<int64_t> hxUnknownDim = {-1, -1};
    const std::vector<int64_t> biasUnknownDim = {-1};
    const std::vector<int64_t> unknownRank = {-2};

    const DynamicScenario unknownDimScenario = {"unknown_dim_minus_1",
                                                {gatesUnknownDim, gatesUnknownDim, hxUnknownDim, biasUnknownDim,
                                                 biasUnknownDim},
                                                {{4, 8}, {2, 16}, {7, 3}}};
    const DynamicScenario unknownRankScenario = {"unknown_rank_minus_2",
                                                 {unknownRank, unknownRank, unknownRank, unknownRank, unknownRank},
                                                 {{4, 8}, {2, 16}, {7, 3}}};

    bool dimPassed = false;
    {
        std::map<ge::AscendString, ge::AscendString> sessionOptions;
        ge::Session session(sessionOptions);
        dimPassed = RunScenario(session, 1U, unknownDimScenario);
    }
    bool rankPassed = false;
    if (dimPassed) {
        std::map<ge::AscendString, ge::AscendString> sessionOptions;
        ge::Session session(sessionOptions);
        rankPassed = RunScenario(session, 2U, unknownRankScenario);
    }
    const ge::Status finalizeStatus = ge::GEFinalize();
    if (!dimPassed || !rankPassed || finalizeStatus != ge::SUCCESS) {
        return -1;
    }
    std::printf("ThnnFusedGruCell dynamic GEIR verification PASSED (-1 and -2)\n");
    return 0;
}
