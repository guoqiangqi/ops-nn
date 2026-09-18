/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*
 * ThnnFusedGruCell 静态 GEIR 样例：fp32 单确定性用例（B=4, H=8，双 bias 在位），
 * 构图 → AddGraph → RunGraph → 校验全部输出（hy/storage）的 Shape、dtype 与逐元素数值
 * （CPU Golden，公式与 spec/aten 对齐）。
 */

#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include "ge_api.h"
#include "ge_api_types.h"

#include "thnn_fused_gru_cell_geir_test_common.h"

int main()
{
    std::map<ge::AscendString, ge::AscendString> globalOptions = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    if (ge::GEInitialize(globalOptions) != ge::SUCCESS) {
        std::printf("ThnnFusedGruCell static GEIR initialization failure\n");
        return -1;
    }

    const thnn_geir_test::GruCaseShape shape = {4, 8};
    const std::vector<int64_t> gatesShape = thnn_geir_test::GateShape(shape);
    const std::vector<int64_t> hxShape = thnn_geir_test::HxShape(shape);
    const std::vector<int64_t> biasShape = thnn_geir_test::BiasShape(shape);

    bool passed = false;
    {
        std::map<ge::AscendString, ge::AscendString> sessionOptions;
        ge::Session session(sessionOptions);

        const std::string graphName = "thnn_fused_gru_cell_static";
        ge::Graph graph(graphName.c_str());
        if (!thnn_geir_test::BuildGraph(graph, {gatesShape, gatesShape, hxShape, biasShape, biasShape}, graphName)) {
            std::printf("ThnnFusedGruCell static GEIR build graph failure\n");
        } else {
            std::map<ge::AscendString, ge::AscendString> graphOptions;
            if (session.AddGraph(1U, graph, graphOptions) != ge::SUCCESS) {
                std::printf("ThnnFusedGruCell static GEIR AddGraph failure\n");
            } else {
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
                    std::printf("ThnnFusedGruCell static GEIR make tensor failure\n");
                } else {
                    std::vector<ge::Tensor> outputs;
                    if (session.RunGraph(1U, {inputGatesTensor, hiddenGatesTensor, hxTensor, inputBiasTensor,
                                               hiddenBiasTensor},
                                         outputs) != ge::SUCCESS) {
                        std::printf("ThnnFusedGruCell static GEIR RunGraph failure\n");
                    } else {
                        const thnn_geir_test::GruReference reference = thnn_geir_test::ComputeReference(
                            inputGates, hiddenGates, hx, inputBias, hiddenBias, shape.batch, shape.hidden);
                        if (!thnn_geir_test::ValidateGruOutputs(outputs, shape, reference)) {
                            std::printf("ThnnFusedGruCell static GEIR output validation failure\n");
                        } else {
                            passed = true;
                            std::printf("Shape, dtype and values PASSED for %s\n",
                                        thnn_geir_test::ShapeToJson(hxShape).c_str());
                        }
                    }
                }
            }
        }
    }

    const ge::Status finalizeStatus = ge::GEFinalize();
    if (!passed || finalizeStatus != ge::SUCCESS) {
        return -1;
    }
    std::printf("ThnnFusedGruCell static GEIR verification PASSED\n");
    return 0;
}
