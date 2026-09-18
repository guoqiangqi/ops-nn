/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cstring>
#include <iostream>
#include <map>
#include <vector>
#include "ge/ge_api.h"
#include "graph/operator_factory.h"
#include "../../op_graph/gru_block_cell_grad_proto.h"

// Run after installing the operator package. The first argument selects the device.
int main(int argc, char** argv)
{
    const char* device = argc > 1 ? argv[1] : "0";
    std::map<ge::AscendString, ge::AscendString> options = {{"ge.exec.deviceId", device}, {"ge.graphRunMode", "1"}};
    if (ge::GEInitialize(options) != ge::SUCCESS) {
        std::cerr << "GEInitialize failed\n";
        return 1;
    }
    int result = 0;
    {
        ge::Graph graph("gru_block_cell_grad_example");
        ge::op::GRUBlockCellGrad grad("grad");
        // B=2, I=3, C=4; input order follows the operator prototype.
        const char* names[] = {"x", "h_prev", "w_ru", "w_c", "b_ru", "b_c", "r", "u", "c", "d_h"};
        const std::vector<std::vector<int64_t>> shapes = {{2, 3}, {2, 4}, {7, 8}, {7, 4}, {8},
                                                          {4},    {2, 4}, {2, 4}, {2, 4}, {2, 4}};
        const float values[] = {0.5F, 0.2F, 0.05F, 0.05F, 0.0F, 0.0F, 0.5F, 0.5F, 0.1F, 1.0F};
        std::vector<ge::Operator> inputs;
        std::vector<ge::Tensor> tensors;
        for (size_t i = 0; i < shapes.size(); ++i) {
            auto data = ge::OperatorFactory::CreateOperator(names[i], "Data");
            data.SetAttr("index", static_cast<int64_t>(i));
            ge::TensorDesc desc(ge::Shape(shapes[i]), ge::FORMAT_ND, ge::DT_FLOAT);
            desc.SetPlacement(ge::kPlacementHost);
            if (data.UpdateInputDesc("x", desc) != ge::GRAPH_SUCCESS ||
                data.UpdateOutputDesc("y", desc) != ge::GRAPH_SUCCESS ||
                grad.UpdateInputDesc(names[i], desc) != ge::GRAPH_SUCCESS) {
                result = 1;
                break;
            }
            size_t count = 1;
            for (int64_t dim : shapes[i]) {
                count *= static_cast<size_t>(dim);
            }
            std::vector<float> host(count, values[i]);
            tensors.emplace_back(desc, reinterpret_cast<const uint8_t*>(host.data()), count * sizeof(float));
            grad.SetInput(names[i], data, "y");
            inputs.push_back(data);
        }
        const char* outputNames[] = {"d_x", "d_h_prev", "d_c_bar", "d_r_bar_u_bar"};
        const std::vector<std::vector<int64_t>> outputShapes = {{2, 3}, {2, 4}, {2, 4}, {2, 8}};
        for (size_t i = 0; i < outputShapes.size(); ++i) {
            ge::TensorDesc desc(ge::Shape(outputShapes[i]), ge::FORMAT_ND, ge::DT_FLOAT);
            if (grad.UpdateOutputDesc(outputNames[i], desc) != ge::GRAPH_SUCCESS) {
                result = 1;
                break;
            }
        }
        if (result == 0) {
            graph.SetInputs(inputs).SetOutputs(std::vector<ge::Operator>{grad});
            ge::Session session(options);
            std::map<ge::AscendString, ge::AscendString> graphOptions;
            std::vector<ge::Tensor> outputs;
            if (session.AddGraph(0, graph, graphOptions) != ge::SUCCESS ||
                session.RunGraph(0, tensors, outputs) != ge::SUCCESS || outputs.size() != 4) {
                std::cerr << "GRUBlockCellGrad graph execution failed\n";
                result = 1;
            } else {
                for (size_t i = 0; i < outputs.size(); ++i) {
                    float value = 0;
                    if (outputs[i].GetSize() < sizeof(value)) {
                        result = 1;
                        break;
                    }
                    std::memcpy(&value, outputs[i].GetData(), sizeof(value));
                    std::cout << "output[" << i << "][0] = " << value << '\n';
                }
            }
        }
    }
    if (ge::GEFinalize() != ge::SUCCESS) {
        result = 1;
    }
    return result;
}
