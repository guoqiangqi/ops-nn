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
 * \file test_geir_apply_keras_momentum.cpp
 * \brief GEIR example for ApplyKerasMomentum operator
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
#include "../op_graph/apply_keras_momentum_proto.h"

#define FAILED -1
#define SUCCESS 0

using namespace ge;
using std::map;
using std::string;
using std::vector;

#define ADD_INPUT(intputIndex, intputName, intputDtype, inputShape)                                             \
    vector<int64_t> placeholder##intputIndex##_shape = inputShape;                                              \
    auto placeholder##intputIndex = op::Data("placeholder" + intputIndex).set_attr_index(0);                    \
    TensorDesc placeholder##intputIndex##_desc =                                                                \
        TensorDesc(ge::Shape(placeholder##intputIndex##_shape), FORMAT_ND, intputDtype);                        \
    placeholder##intputIndex##_desc.SetPlacement(ge::kPlacementHost);                                           \
    placeholder##intputIndex##_desc.SetFormat(FORMAT_ND);                                                       \
    Tensor tensor_placeholder##intputIndex;                                                                     \
    ret = GenOnesDataFloat32(                                                                                   \
        placeholder##intputIndex##_shape, tensor_placeholder##intputIndex, placeholder##intputIndex##_desc, intputDtype); \
    if (ret != SUCCESS) { return FAILED; }                                                                      \
    input.push_back(tensor_placeholder##intputIndex);                                                           \
    placeholder##intputIndex.update_input_desc_x(placeholder##intputIndex##_desc);                              \
    placeholder##intputIndex.update_output_desc_y(placeholder##intputIndex##_desc);                             \
    inputs.push_back(placeholder##intputIndex);

int32_t GenOnesDataFloat32(
    vector<int64_t> shapes, Tensor& input_tensor, TensorDesc& input_tensor_desc, DataType data_type)
{
    input_tensor_desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (uint32_t i = 0; i < shapes.size(); i++) {
        size *= shapes[i];
    }
    uint32_t elemSize = (data_type == DT_FLOAT) ? 4 : ((data_type == DT_FLOAT16 || data_type == DT_BF16) ? 2 : 4);
    uint32_t data_len = size * elemSize;
    uint8_t* pData = new (std::nothrow) uint8_t[data_len];
    if (pData == nullptr) {
        return FAILED;
    }
    if (data_type == DT_FLOAT) {
        auto* pFloat = reinterpret_cast<float*>(pData);
        for (size_t i = 0; i < size; ++i) { pFloat[i] = 1.0f; }
    } else if (data_type == DT_FLOAT16) {
        auto* pHalf = reinterpret_cast<uint16_t*>(pData);
        for (size_t i = 0; i < size; ++i) { pHalf[i] = 0x3C00u; }
    } else {
        auto* pBf16 = reinterpret_cast<uint16_t*>(pData);
        for (size_t i = 0; i < size; ++i) { pBf16[i] = 0x3F80u; }
    }
    input_tensor = Tensor(input_tensor_desc, pData, data_len);
    delete[] pData;
    return SUCCESS;
}

int CreateOppInGraph(
    DataType inDtype, std::vector<ge::Tensor>& input, std::vector<Operator>& inputs, std::vector<Operator>& outputs,
    Graph& graph)
{
    Status ret = SUCCESS;
    auto kerasMom = op::ApplyKerasMomentum("applyKerasMomentum1");
    std::vector<int64_t> xShape = {8};
    ADD_INPUT(1, var, inDtype, xShape);
    ADD_INPUT(2, accum, inDtype, xShape);
    ADD_INPUT(3, grad, inDtype, xShape);
    ADD_INPUT(4, lr, inDtype, std::vector<int64_t>{1});
    ADD_INPUT(5, momentum, inDtype, std::vector<int64_t>{1});
    ADD_INPUT(6, use_nesterov, inDtype, std::vector<int64_t>{1});

    outputs.push_back(kerasMom);
    return SUCCESS;
}

int main(int argc, char* argv[])
{
    Graph graph("apply_keras_momentum_graph");
    std::vector<ge::Tensor> input;

    std::map<AscendString, AscendString> global_options = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(global_options);
    if (ret != SUCCESS) {
        std::cerr << "[ERROR] GEInitialize failed" << std::endl;
        return FAILED;
    }

    std::vector<Operator> inputs{};
    std::vector<Operator> outputs{};

    DataType inDtype = DT_FLOAT;

    ret = CreateOppInGraph(inDtype, input, inputs, outputs, graph);
    if (ret != SUCCESS) {
        std::cerr << "[ERROR] CreateOppInGraph failed" << std::endl;
        return FAILED;
    }

    if (!inputs.empty() && !outputs.empty()) {
        graph.SetInputs(inputs).SetOutputs(outputs);
    }

    std::map<AscendString, AscendString> build_options;
    Session* session = new Session(build_options);
    if (session == nullptr) {
        std::cerr << "[ERROR] Create session failed" << std::endl;
        GEFinalize();
        return FAILED;
    }

    std::map<AscendString, AscendString> graph_options;
    uint32_t graph_id = 0;
    ret = session->AddGraph(graph_id, graph, graph_options);
    if (ret != SUCCESS) {
        std::cerr << "[ERROR] AddGraph failed" << std::endl;
        delete session;
        GEFinalize();
        return FAILED;
    }

    std::cout << "=== GEIR Build PASS ===" << std::endl;

    delete session;
    GEFinalize();
    return SUCCESS;
}
