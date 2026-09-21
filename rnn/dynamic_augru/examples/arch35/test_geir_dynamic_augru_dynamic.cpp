/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../op_graph/dynamic_augru_proto.h"
#include "ge_api.h"
#include "graph/graph.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <iostream>
#include <map>
#include <vector>

namespace ge {
REG_OP(Data).INPUT(x, TensorType::ALL()).OUTPUT(y, TensorType::ALL()).ATTR(index, Int, 0).OP_END_FACTORY_REG(Data)
}

namespace {
using Dims = std::vector<int64_t>;
using Case = std::array<int64_t, 4>;
const std::array<const char*, 8> names = {"x",          "weight_input", "weight_hidden", "weight_att",
                                          "bias_input", "bias_hidden",  "seq_length",    "init_h"};

std::vector<Dims> Shapes(const Case& c)
{
    const auto [t, b, i, h] = c;
    return {{t, b, i}, {i, 3 * h}, {h, 3 * h}, {t, b}, {3 * h}, {3 * h}, {b}, {1, b, h}};
}

ge::DataType Type(size_t index, ge::DataType state)
{
    return index < 4 ? ge::DT_FLOAT16 : (index == 6 ? ge::DT_INT32 : state);
}

ge::Tensor Input(const Case& c, size_t index, ge::DataType state)
{
    auto dims = Shapes(c)[index];
    size_t count = 1;
    for (auto d : dims)
        count *= d;
    auto dtype = Type(index, state);
    const size_t width = dtype == ge::DT_FLOAT16 ? 2 : 4;
    std::vector<uint8_t> bytes(count * width, 0);
    for (size_t j = 0; j < count; ++j) {
        if (index == 6) {
            int32_t length = static_cast<int32_t>(std::min<int64_t>(c[0], j + 1));
            std::memcpy(bytes.data() + j * width, &length, width);
        } else if (index == 3 || index == 7) {
            if (dtype == ge::DT_FLOAT16) {
                uint16_t bits = index == 3 ? 0x3800 : 0x3000; // 0.5 or 0.125
                std::memcpy(bytes.data() + j * width, &bits, width);
            } else {
                float value = 0.125F;
                std::memcpy(bytes.data() + j * width, &value, width);
            }
        }
    }
    return ge::Tensor(ge::TensorDesc(ge::Shape(dims), ge::FORMAT_ND, dtype), bytes.data(), bytes.size());
}

float ReadHalf(const uint8_t* data)
{
    uint16_t bits;
    std::memcpy(&bits, data, sizeof(bits));
    const int exponent = (bits >> 10) & 31;
    const int fraction = bits & 1023;
    float result = exponent == 0  ? std::ldexp(static_cast<float>(fraction), -24) :
                   exponent == 31 ? (fraction ? NAN : INFINITY) :
                                    std::ldexp(static_cast<float>(1024 + fraction), exponent - 25);
    return bits & 0x8000 ? -result : result;
}

bool Check(const Case& c, ge::DataType state, const std::vector<ge::Tensor>& outputs)
{
    if (outputs.size() != 7)
        return false;
    const size_t width = state == ge::DT_FLOAT16 ? 2 : 4;
    for (size_t o = 0; o < outputs.size(); ++o) {
        const auto& value = outputs[o];
        if (value.GetTensorDesc().GetShape().GetDims() != Dims{c[0], c[1], c[3]} ||
            value.GetTensorDesc().GetDataType() != state ||
            value.GetSize() != static_cast<size_t>(c[0] * c[1] * c[3]) * width)
            return false;
        for (int64_t t = 0; t < c[0]; ++t) {
            for (int64_t b = 0; b < c[1]; ++b) {
                // Zero weights and biases give z=r=0.5, candidate=hidden_new=0.
                // Attention=0.5 gives z_att=0.25; state=0.125*(0.25)^active_steps.
                float expected = o < 2            ? std::ldexp(0.125F, -2 * static_cast<int>(std::min<int64_t>(
                                                                     t + 1, std::min<int64_t>(c[0], b + 1)))) :
                                 o == 2 || o == 4 ? 0.5F :
                                 o == 3           ? 0.25F :
                                                    0.0F;
                for (int64_t h = 0; h < c[3]; ++h) {
                    size_t index = (t * c[1] + b) * c[3] + h;
                    float actual;
                    if (width == 2)
                        actual = ReadHalf(value.GetData() + index * width);
                    else
                        std::memcpy(&actual, value.GetData() + index * width, width);
                    if (!std::isfinite(actual) ||
                        std::abs(actual - expected) >
                            (width == 2 ? 1e-3F + 1e-2F * std::abs(expected) : 5e-4F + 5e-3F * std::abs(expected))) {
                        std::cerr << "Output mismatch " << o << " index " << index << " actual=" << actual
                                  << " expected=" << expected << " dtype=" << state << "\n";
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

bool Run(const char* scenario, int declaration, ge::DataType state, const std::vector<Case>& cases)
{
    ge::Graph graph(scenario);
    ge::op::DynamicAUGRU op(scenario);
    std::vector<ge::Operator> inputs;
    auto shapes = Shapes(cases.front());
    for (size_t i = 0; i < shapes.size(); ++i) {
        auto declared = declaration == -2 ? Dims{-2} : shapes[i];
        if (declaration == -1)
            std::fill(declared.begin(), declared.end(), -1);
        ge::TensorDesc desc(ge::Shape(declared), ge::FORMAT_ND, Type(i, state));
        desc.SetOriginShape(ge::Shape(declared));
        ge::op::Data data(names[i]);
        data.set_attr_index(i);
        data.update_input_desc_x(desc);
        data.update_output_desc_y(desc);
        inputs.push_back(data);
        op.UpdateInputDesc(names[i], desc);
        op.SetInput(names[i], inputs.back());
    }
    for (size_t i = 0; i < 7; ++i) {
        Dims shape = declaration ? Dims{-1, -1, -1} : Dims{cases[0][0], cases[0][1], cases[0][3]};
        op.UpdateOutputDesc(i, ge::TensorDesc(ge::Shape(shape), ge::FORMAT_ND, state));
    }
    graph.SetInputs(inputs).SetOutputs({op});
    std::map<ge::AscendString, ge::AscendString> options = {{"ge.exec.deviceId", "0"}, {"ge.jit_compile", "0"}};
    ge::Session session(options);
    if (session.AddGraph(0, graph) != ge::SUCCESS) {
        std::cerr << "AddGraph failed: " << ge::GEGetErrorMsgV2().GetString() << "\n";
        return false;
    }
    std::cout << "Scenario " << scenario << " declaration=" << declaration << " dtype=" << state << " AddGraph=1\n";
    for (const auto& c : cases) {
        std::vector<ge::Tensor> tensors, outputs;
        for (size_t i = 0; i < 8; ++i)
            tensors.push_back(Input(c, i, state));
        if (session.RunGraph(0, tensors, outputs) != ge::SUCCESS || !Check(c, state, outputs)) {
            std::cerr << ge::GEGetErrorMsgV2().GetString() << "\n";
            return false;
        }
        std::cout << "Shape, dtype and values PASSED for [" << c[0] << "," << c[1] << "," << c[2] << "," << c[3]
                  << "]\n";
    }
    std::cout << "Scenario " << scenario << " summary: " << cases.size() << "/" << cases.size() << " passed\n";
    return true;
}
} // namespace

int main(int argc, char** argv)
{
    std::map<ge::AscendString, ge::AscendString> options = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    if (ge::GEInitialize(options) != ge::SUCCESS) {
        std::cerr << "GEInitialize failed: " << ge::GEGetErrorMsgV2().GetString() << "\n";
        return 1;
    }
    bool ok = true;
    for (auto dtype : {ge::DT_FLOAT16, ge::DT_FLOAT}) {
        if (argc > 1 && std::string(argv[1]) == "fp32" && dtype != ge::DT_FLOAT)
            continue;
        for (int mode : {-1, -2}) {
            if (argc > 2 && std::string(argv[2]) == "rank" && mode != -2)
                continue;
            ok = Run(mode == -1 ? "unknown_dim_minus_1" : "unknown_rank_minus_2", mode, dtype,
                     {{2, 1, 3, 4}, {3, 2, 5, 7}, {4, 3, 4, 8}}) &&
                 ok;
        }
    }
    ge::GEFinalize();
    if (ok)
        std::cout << "DynamicAUGRU dynamic GEIR verification PASSED\n";
    return ok ? 0 : 1;
}
