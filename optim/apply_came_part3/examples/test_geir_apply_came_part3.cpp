/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "ge_api.h"
#include "ge_api_types.h"
#include "ge_ir_build.h"
#include "graph/error_codes.h"
#include "graph.h"
#include "array_ops.h"
#include "tensor.h"
#include "types.h"
#include "../op_graph/apply_came_part3_proto.h"
#include "../op_graph/apply_came_part3_graph_infer.cpp"

namespace {
constexpr int kFailed = -1;
constexpr int kSuccess = 0;
constexpr float kEps = 0.125F;
constexpr float kTolerance = 1.0e-5F;

bool SameShape(const ge::TensorDesc& desc, const std::vector<int64_t>& expected)
{
    return desc.GetShape().GetDims() == expected;
}

bool VerifyTensor(const ge::Tensor& tensor, const std::vector<int64_t>& expectedShape,
                  const std::vector<float>& expected, const char* name)
{
    const ge::TensorDesc desc = tensor.GetTensorDesc();
    if (!SameShape(desc, expectedShape)) {
        std::cerr << name << " shape mismatch" << std::endl;
        return false;
    }
    if (desc.GetDataType() != ge::DT_FLOAT || tensor.GetData() == nullptr ||
        tensor.GetSize() != expected.size() * sizeof(float)) {
        std::cerr << name << " dtype or byte-size mismatch" << std::endl;
        return false;
    }

    const float* actual = reinterpret_cast<const float*>(tensor.GetData());
    for (size_t i = 0; i < expected.size(); ++i) {
        if (std::fabs(actual[i] - expected[i]) > kTolerance) {
            std::cerr << name << " value mismatch at " << i << ": actual=" << actual[i] << ", expected=" << expected[i]
                      << std::endl;
            return false;
        }
    }
    return true;
}

int BuildGraph(ge::Graph& graph, std::vector<ge::Tensor>& input, std::vector<ge::Operator>& inputs,
               std::vector<ge::Operator>& outputs, std::vector<float>& expectedM, std::vector<float>& expectedRow,
               std::vector<float>& expectedCol, std::vector<float>& expectedAll)
{
    const std::vector<int64_t> shape = {4, 8};
    std::vector<float> u(32);
    std::vector<float> m(32, 0.25F);
    for (size_t i = 0; i < u.size(); ++i) {
        u[i] = static_cast<float>(static_cast<int>(i % 11U) - 5) * 0.25F;
    }
    const float beta1 = 0.25F;
    const float clipThreshold = 1.0F;
    const float sumSquareU = 1.0F;
    const float scale = 1.0F;
    expectedM.resize(u.size());
    expectedRow.assign(shape[0], 0.0F);
    expectedCol.assign(shape[1], 0.0F);
    expectedAll.assign(1, 0.0F);
    for (size_t i = 0; i < u.size(); ++i) {
        expectedM[i] = (1.0F - beta1) * u[i] / scale + beta1 * m[i];
        const float value = (u[i] / scale - m[i]) * (u[i] / scale - m[i]) + kEps;
        expectedRow[i / static_cast<size_t>(shape[1])] += value;
        expectedCol[i % static_cast<size_t>(shape[1])] += value;
        expectedAll[0] += value;
    }

    auto addInput = [&](const char* name, uint32_t index, const std::vector<int64_t>& inputShape,
                        std::vector<float>& values) {
        ge::TensorDesc desc(ge::Shape(inputShape), ge::FORMAT_ND, ge::DT_FLOAT);
        desc.SetPlacement(ge::kPlacementHost);
        desc.SetRealDimCnt(inputShape.size());
        ge::op::Data data(name);
        data.set_attr_index(index);
        data.update_input_desc_x(desc);
        data.update_output_desc_y(desc);
        graph.AddOp(data);
        input.emplace_back(desc, reinterpret_cast<uint8_t*>(values.data()), values.size() * sizeof(float));
        inputs.push_back(data);
        return std::pair<ge::op::Data, ge::TensorDesc>(data, desc);
    };
    auto uInput = addInput("u", 0, shape, u);
    auto mInput = addInput("m", 1, shape, m);
    std::vector<float> eps{kEps}, beta1Value{beta1}, clip{clipThreshold}, square{sumSquareU};
    auto epsInput = addInput("eps", 2, {1}, eps);
    auto beta1Input = addInput("beta1", 3, {1}, beta1Value);
    auto clipInput = addInput("clip_threshold", 4, {1}, clip);
    auto squareInput = addInput("sum_square_u", 5, {1}, square);

    ge::op::ApplyCamePart3 op("apply_came_part3");
    op.set_input_u(uInput.first);
    op.set_input_m(mInput.first);
    op.set_input_eps(epsInput.first);
    op.set_input_beta1(beta1Input.first);
    op.set_input_clip_threshold(clipInput.first);
    op.set_input_sum_square_u(squareInput.first);
    op.update_input_desc_u(uInput.second);
    op.update_input_desc_m(mInput.second);
    op.update_input_desc_eps(epsInput.second);
    op.update_input_desc_beta1(beta1Input.second);
    op.update_input_desc_clip_threshold(clipInput.second);
    op.update_input_desc_sum_square_u(squareInput.second);
    op.update_output_desc_m(ge::TensorDesc(ge::Shape(shape), ge::FORMAT_ND, ge::DT_FLOAT));
    op.update_output_desc_sum_u_r(ge::TensorDesc(ge::Shape({4}), ge::FORMAT_ND, ge::DT_FLOAT));
    op.update_output_desc_sum_u_c(ge::TensorDesc(ge::Shape({8}), ge::FORMAT_ND, ge::DT_FLOAT));
    op.update_output_desc_sum_u_rc(ge::TensorDesc(ge::Shape(std::vector<int64_t>{}), ge::FORMAT_ND, ge::DT_FLOAT));
    graph.AddOp(op);
    outputs.push_back(op);
    return kSuccess;
}

int Run()
{
    std::map<ge::AscendString, ge::AscendString> globalOptions = {
        {"ge.exec.deviceId", "0"},
        {"ge.graphRunMode", "1"},
    };
    if (ge::GEInitialize(globalOptions) != ge::SUCCESS) {
        std::cerr << "GEInitialize failed" << std::endl;
        return kFailed;
    }

    int result = kFailed;
    {
        ge::Graph graph("apply_came_part3_geir");
        std::vector<ge::Tensor> input;
        std::vector<ge::Operator> inputs;
        std::vector<ge::Operator> outputs;
        std::vector<float> expectedM;
        std::vector<float> expectedRow;
        std::vector<float> expectedCol;
        std::vector<float> expectedAll;
        if (BuildGraph(graph, input, inputs, outputs, expectedM, expectedRow, expectedCol, expectedAll) != kSuccess) {
            std::cerr << "BuildGraph failed" << std::endl;
        } else {
            graph.SetInputs(inputs).SetOutputs(outputs);
            std::map<ge::AscendString, ge::AscendString> options;
            ge::Session session(options);
            const uint32_t graphId = 0;
            if (session.AddGraph(graphId, graph, options) != ge::SUCCESS) {
                std::cerr << "Session::AddGraph failed: " << ge::GEGetErrorMsgV2().GetString() << std::endl;
            } else {
                std::vector<ge::Tensor> output;
                if (session.RunGraph(graphId, input, output) != ge::SUCCESS) {
                    std::cerr << "Session::RunGraph failed: " << ge::GEGetErrorMsgV2().GetString() << std::endl;
                } else if (output.size() != 4U) {
                    std::cerr << "Expected four outputs, got " << output.size() << std::endl;
                } else if (VerifyTensor(output[0], {4, 8}, expectedM, "m") &&
                           VerifyTensor(output[1], {4}, expectedRow, "sum_u_r") &&
                           VerifyTensor(output[2], {8}, expectedCol, "sum_u_c") &&
                           VerifyTensor(output[3], {}, expectedAll, "sum_u_rc")) {
                    result = kSuccess;
                }
            }
        }
    }

    if (ge::GEFinalize() != ge::SUCCESS) {
        std::cerr << "GEFinalize failed" << std::endl;
        result = kFailed;
    }
    return result;
}
} // namespace

int main()
{
    const int result = Run();
    std::cout << (result == kSuccess ? "ApplyCamePart3 GEIR verification PASS" :
                                       "ApplyCamePart3 GEIR verification FAIL")
              << std::endl;
    return result;
}
