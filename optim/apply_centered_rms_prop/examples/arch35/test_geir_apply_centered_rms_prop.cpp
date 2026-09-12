/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef RMSPROP_GEIR_SCAN_COMMON_H
#define RMSPROP_GEIR_SCAN_COMMON_H
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <map>
#include <vector>
#include "ge/ge_api.h"
#include "graph/graph.h"
#include "graph/tensor.h"
#include "array_ops.h"
#include "../../op_graph/apply_centered_rms_prop_proto.h"
namespace rmsprop_scan {
using Dims = std::vector<int64_t>;
static size_t Count(const Dims& shape)
{
    size_t n = 1;
    for (auto d : shape)
        n *= d;
    return n;
}
static void Print(const Dims& shape)
{
    std::cout << "[";
    for (size_t i = 0; i < shape.size(); ++i)
        std::cout << (i ? "," : "") << shape[i];
    std::cout << "]";
}
static const float kValues[9] = {1.f, 0.05f, 0.1f, 0.f, 0.01f, 0.9f, 0.f, 1e-7f, 0.2f};
// Positive variance control: the supplied spec and TF formula agree here.
static float Expected()
{
    const float ms = 0.9f * 0.1f + (1.f - 0.9f) * 0.2f * 0.2f;
    const float mg = 0.9f * 0.05f + (1.f - 0.9f) * 0.2f;
    return 1.f - 0.01f * 0.2f / std::sqrt(ms - mg * mg + 1e-7f);
}
static bool Verify(const std::vector<ge::Tensor>& output, const Dims& shape)
{
    if (output.size() != 1) {
        std::cerr << "output count mismatch\n";
        return false;
    }
    auto desc = output[0].GetTensorDesc();
    if (desc.GetDataType() != ge::DT_FLOAT || desc.GetShape().GetDims() != shape ||
        output[0].GetSize() != Count(shape) * sizeof(float)) {
        std::cerr << "output shape/dtype/size mismatch\n";
        return false;
    }
    const auto* bytes = output[0].GetData();
    for (size_t i = 0; i < Count(shape); ++i) {
        float v;
        std::memcpy(&v, bytes + i * sizeof(float), sizeof(float));
        // spec.yaml numerical_tolerance.float32: atol=rtol=1e-5.
        if (!std::isfinite(v) || std::abs(v - Expected()) > 1e-5f + 1e-5f * std::abs(Expected())) {
            std::cerr << "value mismatch at " << i << ": " << v << " expected " << Expected() << "\n";
            return false;
        }
    }
    std::cout << "Shape, dtype and values PASSED for ";
    Print(shape);
    std::cout << "\n";
    return true;
}
static bool Scenario(const char* name, const Dims& declared, const std::vector<Dims>& concrete)
{
    ge::Graph graph(name);
    std::string node_name = std::string("apply_centered_rms_prop_") + name;
    ge::op::ApplyCenteredRMSProp target(node_name.c_str());
    target.set_attr_use_locking(false);
    std::vector<ge::Operator> nodes;
    for (int i = 0; i < 9; ++i) {
        std::string n = std::string(name) + "_input_" + std::to_string(i);
        auto data = ge::op::Data(n.c_str()).set_attr_index(i);
        ge::TensorDesc desc(ge::Shape(i >= 4 && i <= 7 ? Dims{} : declared), ge::FORMAT_ND, ge::DT_FLOAT);
        desc.SetPlacement(ge::kPlacementHost);
        data.update_input_desc_x(desc);
        data.update_output_desc_y(desc);
        switch (i) {
            case 0:
                target.set_input_var(data);
                break;
            case 1:
                target.set_input_mg(data);
                break;
            case 2:
                target.set_input_ms(data);
                break;
            case 3:
                target.set_input_mom(data);
                break;
            case 4:
                target.set_input_lr(data);
                break;
            case 5:
                target.set_input_rho(data);
                break;
            case 6:
                target.set_input_momentum(data);
                break;
            case 7:
                target.set_input_epsilon(data);
                break;
            case 8:
                target.set_input_grad(data);
                break;
        }
        nodes.push_back(data);
    }
    target.update_output_desc_var(ge::TensorDesc(ge::Shape(declared), ge::FORMAT_ND, ge::DT_FLOAT));
    graph.SetInputs(nodes).SetOutputs({target});
    std::map<ge::AscendString, ge::AscendString> options;
    ge::Session session(options);
    std::map<ge::AscendString, ge::AscendString> graph_options;
    if (session.AddGraph(0, graph, graph_options) != ge::SUCCESS) {
        std::cerr << "AddGraph FAILED\n";
        return false;
    }
    std::cout << "Scenario " << name << ", declared shape ";
    Print(declared);
    std::cout << "\n";
    for (const auto& shape : concrete) {
        std::vector<ge::Tensor> input, output;
        for (int i = 0; i < 9; ++i) {
            Dims s = i >= 4 && i <= 7 ? Dims{} : shape;
            std::vector<float> values(Count(s), kValues[i]);
            ge::TensorDesc desc(ge::Shape(s), ge::FORMAT_ND, ge::DT_FLOAT);
            desc.SetPlacement(ge::kPlacementHost);
            input.emplace_back(desc, reinterpret_cast<const uint8_t*>(values.data()), values.size() * sizeof(float));
        }
        std::cout << "Run concrete shape ";
        Print(shape);
        std::cout << std::endl;
        if (session.RunGraph(0, input, output) != ge::SUCCESS) {
            std::cerr << "RunGraph FAILED\n";
            return false;
        }
        if (!Verify(output, shape))
            return false;
    }
    std::cout << "Scenario " << name << " summary: " << concrete.size() << "/" << concrete.size() << " passed\n";
    return true;
}
static int Run(bool dynamic, int argc, char** argv)
{
    const char* device = argc > 1 ? argv[1] : "2";
    std::map<ge::AscendString, ge::AscendString> options = {{"ge.exec.deviceId", device}, {"ge.graphRunMode", "1"}};
    if (ge::GEInitialize(options) != ge::SUCCESS)
        return 1;
    bool ok = dynamic ? (Scenario("unknown_dim_minus_1", {-1, -1}, {{4, 2}, {1, 8}, {3, 5}}) &&
                         Scenario("unknown_rank_minus_2", {-2}, {{8}, {4, 2}, {2, 3, 4}})) :
                        Scenario("static", {2, 4}, {{2, 4}});
    if (ge::GEFinalize() != ge::SUCCESS)
        ok = false;
    std::cout << "ApplyCenteredRMSProp " << (dynamic ? "dynamic" : "static") << " GEIR verification "
              << (ok ? "PASSED" : "FAILED") << (dynamic && ok ? " (-1 and -2)" : "") << std::endl;
    return ok ? 0 : 1;
}
} // namespace rmsprop_scan
#endif

int main(int argc, char** argv) { return rmsprop_scan::Run(false, argc, argv); }
