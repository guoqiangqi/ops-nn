/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "../../common/rms_norm_fusion_graph_builder.h"
#include "rms_norm_runner_device.h"
using namespace rms_norm_test;
#include "ge/ge_api.h"
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>

void Check(ge::Status status, const char* where)
{
    if (status != ge::SUCCESS)
        throw std::runtime_error(std::string(where) + ": " + std::to_string(status));
}

int main(int argc, char** argv)
{
    // mode dtype rows columns casts square mean root restore x.bin gamma.bin out.bin [runs]
    if (argc != 13 && argc != 14) {
        std::cerr
            << "Expected: mode dtype rows columns casts square mean root restore x.bin gamma.bin out.bin [runs]\n";
        return 2;
    }
    if (std::getenv("RMSNORM_TEST_SOC") == nullptr) {
        std::cerr << "RMSNORM_TEST_SOC must specify the target SoC\n";
        return 2;
    }
    try {
        const bool enabled = std::stoi(argv[1]) != 0;
        Case c;
        c.dtype = static_cast<ge::DataType>(std::stoi(argv[2]));
        c.dims = {std::stoll(argv[3]), std::stoll(argv[4])};
        c.gamma = {c.dims.back()};
        c.divisor = c.dims.back();
        c.casts = std::stoi(argv[5]);
        c.square = std::stoi(argv[6]);
        c.mean = std::stoi(argv[7]);
        c.root = std::stoi(argv[8]);
        c.restore = std::stoi(argv[9]);
        const int runs = argc > 13 ? std::stoi(argv[13]) : 1;
        const auto device = RmsNormTestDevice();
        std::map<ge::AscendString, ge::AscendString> options{{"ge.exec.deviceId", device.c_str()},
                                                             {"ge.socVersion", std::getenv("RMSNORM_TEST_SOC")},
                                                             {"ge.exec.precision_mode", "must_keep_origin_dtype"},
                                                             {"ge.rmsNormFusionEnable", enabled ? "1" : "0"}};
        Check(ge::GEInitialize(options), "initialize");
        {
            auto graph = Build(c);
            if (graph == nullptr)
                throw std::runtime_error("build fixture failed");
            ge::Session session(options);
            Check(session.AddGraph(0, *graph, options), "add graph");
            std::vector<ge::Tensor> inputs;
            for (int i = 0; i < 2; ++i) {
                std::ifstream stream(argv[10 + i], std::ios::binary);
                if (!stream)
                    throw std::runtime_error("input missing");
                std::vector<uint8_t> data((std::istreambuf_iterator<char>(stream)), {});
                auto dtype = i == 1 && c.casts == 3 ? ge::DT_FLOAT : c.dtype;
                ge::TensorDesc desc(ge::Shape(i == 0 ? c.dims : c.gamma), ge::FORMAT_ND, dtype);
                desc.SetOriginShape(desc.GetShape());
                desc.SetOriginFormat(ge::FORMAT_ND);
                inputs.emplace_back(desc, data);
            }
            Check(session.BuildGraph(0, inputs), "compile graph");
            std::vector<ge::Tensor> outputs;
            for (int i = 0; i < 5 + runs; ++i) {
                outputs.clear();
                const auto start = std::chrono::steady_clock::now();
                Check(session.RunGraph(0, inputs, outputs), "run graph");
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start)
                                      .count();
                if (i >= 5)
                    std::cout << "LATENCY_US " << us << '\n';
            }
            if (outputs.size() != 1)
                throw std::runtime_error("wrong output count");
            std::ofstream out(argv[12], std::ios::binary);
            out.write(reinterpret_cast<const char*>(outputs[0].GetData()), outputs[0].GetSize());
            std::cout << "OUTPUT_BYTES " << outputs[0].GetSize() << '\n';
        }
        Check(ge::GEFinalize(), "finalize");
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
