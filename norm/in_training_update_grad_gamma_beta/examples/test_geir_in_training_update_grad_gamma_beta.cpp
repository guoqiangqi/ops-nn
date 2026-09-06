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
 * \file test_geir_in_training_update_grad_gamma_beta.cpp
 * \brief GE graph construction sample for INTrainingUpdateGradGammaBeta.
 */

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <new>
#include <string>
#include <vector>
#include "array_ops.h"
#include "ge_api.h"
#include "ge_api_types.h"
#include "graph.h"
#include "tensor.h"
#include "types.h"
#include "../op_graph/in_training_update_grad_gamma_beta_proto.h"

namespace {
size_t ShapeSize(const std::vector<int64_t>& shape)
{
    size_t elements = 1;
    for (const int64_t dim : shape) {
        elements *= static_cast<size_t>(dim);
    }
    return elements;
}

bool MakeInputTensor(const std::vector<int64_t>& shape, float value, ge::TensorDesc& desc, ge::Tensor& tensor)
{
    desc.SetRealDimCnt(shape.size());
    const size_t elements = ShapeSize(shape);
    float* data = new (std::nothrow) float[elements];
    if (data == nullptr) {
        return false;
    }
    for (size_t index = 0; index < elements; ++index) {
        data[index] = value;
    }
    tensor = ge::Tensor(desc, reinterpret_cast<uint8_t*>(data), elements * sizeof(float));
    delete[] data;
    return true;
}

bool BuildGraph(std::vector<ge::Tensor>& inputTensors, std::vector<ge::Operator>& graphInputs,
                std::vector<ge::Operator>& graphOutputs, ge::Graph& graph)
{
    const std::vector<int64_t> inputShape{4, 2, 3, 5};
    const std::vector<int64_t> outputShape{1, 2, 3, 5};
    auto reduceOp = ge::op::INTrainingUpdateGradGammaBeta("in_training_update_grad_gamma_beta");

    auto resGamma = ge::op::Data("res_gamma").set_attr_index(0);
    ge::TensorDesc resGammaDesc(ge::Shape(inputShape), ge::FORMAT_NCHW, ge::DT_FLOAT);
    resGammaDesc.SetOriginFormat(ge::FORMAT_NCHW);
    resGammaDesc.SetOriginShape(ge::Shape(inputShape));
    resGammaDesc.SetPlacement(ge::kPlacementHost);
    resGamma.update_input_desc_x(resGammaDesc);
    resGamma.update_output_desc_y(resGammaDesc);

    auto resBeta = ge::op::Data("res_beta").set_attr_index(1);
    ge::TensorDesc resBetaDesc(ge::Shape(inputShape), ge::FORMAT_NCHW, ge::DT_FLOAT);
    resBetaDesc.SetOriginFormat(ge::FORMAT_NCHW);
    resBetaDesc.SetOriginShape(ge::Shape(inputShape));
    resBetaDesc.SetPlacement(ge::kPlacementHost);
    resBeta.update_input_desc_x(resBetaDesc);
    resBeta.update_output_desc_y(resBetaDesc);

    ge::Tensor resGammaTensor;
    ge::Tensor resBetaTensor;
    if (!MakeInputTensor(inputShape, 1.0F, resGammaDesc, resGammaTensor) ||
        !MakeInputTensor(inputShape, 2.0F, resBetaDesc, resBetaTensor)) {
        return false;
    }
    inputTensors.push_back(resGammaTensor);
    inputTensors.push_back(resBetaTensor);
    graphInputs.push_back(resGamma);
    graphInputs.push_back(resBeta);
    graph.AddOp(resGamma);
    graph.AddOp(resBeta);
    reduceOp.set_input_res_gamma(resGamma);
    reduceOp.set_input_res_beta(resBeta);

    ge::TensorDesc pdGammaDesc(ge::Shape(outputShape), ge::FORMAT_NCHW, ge::DT_FLOAT);
    pdGammaDesc.SetOriginFormat(ge::FORMAT_NCHW);
    pdGammaDesc.SetOriginShape(ge::Shape(outputShape));
    ge::TensorDesc pdBetaDesc = pdGammaDesc;
    reduceOp.update_output_desc_pd_gamma(pdGammaDesc);
    reduceOp.update_output_desc_pd_beta(pdBetaDesc);
    graphOutputs.push_back(reduceOp);
    return true;
}
} // namespace

int main()
{
    std::map<ge::AscendString, ge::AscendString> globalOptions = {
        {"ge.exec.deviceId", "0"},
        {"ge.graphRunMode", "1"},
    };
    if (ge::GEInitialize(globalOptions) != ge::SUCCESS) {
        std::cerr << "GEInitialize failed" << std::endl;
        return EXIT_FAILURE;
    }

    ge::Graph graph("in_training_update_grad_gamma_beta_graph");
    std::vector<ge::Tensor> inputTensors;
    std::vector<ge::Operator> graphInputs;
    std::vector<ge::Operator> graphOutputs;
    if (!BuildGraph(inputTensors, graphInputs, graphOutputs, graph)) {
        ge::GEFinalize();
        return EXIT_FAILURE;
    }
    graph.SetInputs(graphInputs).SetOutputs(graphOutputs);

    std::map<ge::AscendString, ge::AscendString> sessionOptions;
    ge::Session session(sessionOptions);
    constexpr uint32_t graphId = 0;
    std::map<ge::AscendString, ge::AscendString> graphOptions;
    if (session.AddGraph(graphId, graph, graphOptions) != ge::SUCCESS) {
        std::cerr << "AddGraph failed: " << ge::GEGetErrorMsgV2().GetString() << std::endl;
        ge::GEFinalize();
        return EXIT_FAILURE;
    }

    std::vector<ge::Tensor> outputs;
    const ge::Status status = session.RunGraph(graphId, inputTensors, outputs);
    if (status != ge::SUCCESS) {
        std::cerr << "RunGraph failed: " << ge::GEGetErrorMsgV2().GetString() << std::endl;
        ge::GEFinalize();
        return EXIT_FAILURE;
    }
    std::cout << "RunGraph succeeded with " << outputs.size() << " outputs" << std::endl;
    return ge::GEFinalize() == ge::SUCCESS ? EXIT_SUCCESS : EXIT_FAILURE;
}
