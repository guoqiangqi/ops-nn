/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "../../common/rms_norm_fusion_cases.h"
#include "ge/ge_api.h"
#include "rms_norm_runner_device.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <fcntl.h>
#include <unistd.h>

namespace {
using namespace rms_norm_test;
using Options = std::map<ge::AscendString, ge::AscendString>;
namespace fs = std::filesystem;

void Check(ge::Status status, const char* operation)
{
    if (status != ge::SUCCESS)
        throw std::runtime_error(std::string(operation) + ": " + std::to_string(status));
}

std::string Dimensions(const Dims& dims)
{
    std::string result = "[";
    for (size_t i = 0; i < dims.size(); ++i)
        result += (i == 0 ? "" : ",") + std::to_string(dims[i]);
    return result + "]";
}

void Catalog(const std::vector<Case>& cases)
{
    std::cout << '[';
    bool first = true;
    for (const auto& c : cases) {
        if (!first)
            std::cout << ',';
        first = false;
        std::cout << "{\"name\":\"" << c.name
                  << "\",\"shape\":" << Dimensions(c.runtimeDims.empty() ? c.dims : c.runtimeDims)
                  << ",\"graph_shape\":" << Dimensions(c.dims) << ",\"gamma_shape\":" << Dimensions(c.gamma)
                  << ",\"dtype\":" << c.dtype << ",\"gamma_dtype\":" << (c.casts == 3 ? ge::DT_FLOAT : c.dtype)
                  << ",\"square\":" << c.square << ",\"mean\":" << c.mean << ",\"epsilon_kind\":" << c.epsilon
                  << ",\"root\":" << c.root << ",\"restore\":" << c.restore << ",\"casts\":" << c.casts
                  << ",\"swaps\":" << c.swaps << ",\"gamma_mode\":" << c.gammaMode
                  << ",\"real_div\":" << (c.realDiv ? "true" : "false")
                  << ",\"keepdims\":" << (c.restore == 0 && c.keep ? "true" : "false")
                  << ",\"restore_at_root\":" << (c.restoreAtRoot ? "true" : "false")
                  << ",\"axes\":" << Dimensions(c.axes) << ",\"device\":" << (c.device ? "true" : "false")
                  << ",\"expected_fusions\":" << (c.valid ? (c.repeat == 0 ? 1 : 2) : 0) << ",\"extra\":\""
                  << (c.residual       ? "residual" :
                      c.dynamicEpsilon ? "epsilon" :
                      c.differentX     ? "other_x" :
                                         "")
                  << "\",\"residual_shape\":"
                  << Dimensions(c.residualShape.empty() ? (c.runtimeDims.empty() ? c.dims : c.runtimeDims) :
                                                          c.residualShape)
                  << ",\"residual_dtype\":" << (c.outputCasts % 2 == 1 ? ge::DT_FLOAT : c.dtype) << ",\"coverage\":\""
                  << c.coverage << "\",\"enable_option\":\"" << c.enableOption << "\",\"low_precision_option\":\""
                  << c.lowPrecisionOption << "\"}";
    }
    std::cout << "]\n";
}

void Redirect(const fs::path& path)
{
    std::cout.flush();
    std::cerr.flush();
    const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0 || dup2(fd, STDOUT_FILENO) < 0 || dup2(fd, STDERR_FILENO) < 0)
        throw std::runtime_error("cannot redirect runner log");
    close(fd);
}

ge::Tensor ReadInput(size_t index, const Dims& shape, ge::DataType dtype)
{
    std::ifstream stream("input" + std::to_string(index) + ".bin", std::ios::binary);
    if (!stream)
        throw std::runtime_error("input file missing");
    std::vector<uint8_t> data((std::istreambuf_iterator<char>(stream)), {});
    size_t bytes = dtype == ge::DT_FLOAT ? 4 : 2;
    for (auto dim : shape) {
        if (dim <= 0)
            throw std::runtime_error("runtime dimensions must be positive");
        bytes *= static_cast<size_t>(dim);
    }
    if (data.size() != bytes)
        throw std::runtime_error("input byte count does not match descriptor");
    ge::TensorDesc desc(ge::Shape(shape), ge::FORMAT_ND, dtype);
    desc.SetOriginShape(desc.GetShape());
    desc.SetOriginFormat(ge::FORMAT_ND);
    return ge::Tensor(desc, data);
}

void SaveOutputs(const std::vector<ge::Tensor>& outputs)
{
    std::ofstream metadata("outputs.json");
    metadata << '[';
    for (size_t i = 0; i < outputs.size(); ++i) {
        const auto& output = outputs[i];
        const auto desc = output.GetTensorDesc();
        const auto file = "output" + std::to_string(i) + ".bin";
        std::ofstream stream(file, std::ios::binary);
        stream.write(reinterpret_cast<const char*>(output.GetData()), output.GetSize());
        if (!stream)
            throw std::runtime_error("output write failed");
        metadata << (i == 0 ? "" : ",") << "{\"file\":\"" << file
                 << "\",\"shape\":" << Dimensions(desc.GetShape().GetDims()) << ",\"dtype\":" << desc.GetDataType()
                 << ",\"format\":" << desc.GetFormat() << ",\"bytes\":" << output.GetSize() << '}';
    }
    metadata << "]\n";
}

int Serve(const fs::path& root, const std::vector<Case>& cases)
{
    const char* soc = std::getenv("RMSNORM_TEST_SOC");
    if (soc == nullptr)
        throw std::runtime_error("RMSNORM_TEST_SOC must specify the target SoC");
    std::map<std::string, Case> catalog;
    for (const auto& c : cases)
        if (!catalog.emplace(c.name, c).second)
            throw std::runtime_error("duplicate case name");
    const int protocol = dup(STDOUT_FILENO);
    if (protocol < 0)
        throw std::runtime_error("cannot create response channel");
    Redirect(root / "initialize.log");
    const auto device = RmsNormTestDevice();
    const Options common{{"ge.exec.deviceId", device.c_str()},
                         {"ge.socVersion", soc},
                         {"ge.exec.precision_mode", "must_keep_origin_dtype"}};
    Check(ge::GEInitialize(common), "initialize");
    std::map<std::string, std::unique_ptr<ge::Session>> sessions;
    uint32_t graphId = 0;
    std::string request;
    while (std::getline(std::cin, request) && request != "QUIT") {
        std::istringstream fields(request);
        std::string name, enabled, directory;
        std::getline(fields, name, '\t');
        std::getline(fields, enabled, '\t');
        std::getline(fields, directory);
        std::string response = "FAIL\n";
        ++graphId;
        try {
            if (directory.empty() || directory.front() != '/' || (enabled != "0" && enabled != "1"))
                throw std::runtime_error("invalid request");
            fs::current_path(directory);
            Redirect(fs::path(directory) / "run.log");
            Case c = catalog.at(name);
            Options options = common;
            const auto enable = enabled == "0" ? "0" : c.enableOption;
            if (!enable.empty())
                options.emplace("ge.rmsNormFusionEnable", enable.c_str());
            if (!c.lowPrecisionOption.empty())
                options.emplace("ge.rmsNormFusionLowPrecision", c.lowPrecisionOption.c_str());
            const auto key = enable + ":" + c.lowPrecisionOption;
            auto& session = sessions[key];
            if (!session)
                session = std::make_unique<ge::Session>(options);
            const auto shape = c.runtimeDims.empty() ? c.dims : c.runtimeDims;
            std::vector<ge::Tensor> inputs{ReadInput(0, shape, c.dtype),
                                           ReadInput(1, c.gamma, c.casts == 3 ? ge::DT_FLOAT : c.dtype)};
            if (c.residual)
                inputs.push_back(ReadInput(2, c.residualShape.empty() ? shape : c.residualShape,
                                           c.outputCasts % 2 == 1 ? ge::DT_FLOAT : c.dtype));
            else if (c.dynamicEpsilon)
                inputs.push_back(ReadInput(2, {}, ge::DT_FLOAT));
            else if (c.differentX)
                inputs.push_back(ReadInput(2, shape, c.casts != 0 ? ge::DT_FLOAT : c.dtype));
            c.name += "_request_" + std::to_string(graphId);
            auto graph = Build(c);
            if (!graph)
                throw std::runtime_error("build fixture failed");
            Check(session->AddGraph(graphId, *graph, options), "add graph");
            Check(session->BuildGraph(graphId, inputs), "compile graph");
            std::vector<ge::Tensor> outputs;
            Check(session->RunGraph(graphId, inputs, outputs), "run graph");
            SaveOutputs(outputs);
            const auto sessionId = session->GetSessionId();
            Check(session->RemoveGraph(graphId), "remove graph");
            response = "OK\t" + std::to_string(sessionId) + "\t" + std::to_string(graphId) + "\n";
        } catch (const std::exception& error) {
            std::cerr << "MATRIX_RUNNER_ERROR " << error.what() << std::endl;
        }
        if (write(protocol, response.data(), response.size()) != static_cast<ssize_t>(response.size()))
            throw std::runtime_error("response channel closed");
    }
    sessions.clear();
    Check(ge::GEFinalize(), "finalize");
    if (fs::exists("fusion_result.json"))
        fs::copy_file("fusion_result.json", root / "fusion_result.json", fs::copy_options::overwrite_existing);
    std::ofstream(root / "finished") << "GEFinalize succeeded\n";
    close(protocol);
    return 0;
}
} // namespace

int main(int argc, char** argv)
{
    try {
        const auto cases = ExtendedCases();
        if (argc == 2 && std::string(argv[1]) == "--list") {
            Catalog(cases);
            return 0;
        }
        if (argc == 3 && std::string(argv[1]) == "--serve")
            return Serve(fs::absolute(argv[2]), cases);
        std::cerr << "Usage: rms_norm_matrix_runner --list | --serve /absolute/artifact/root\n";
        return 2;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
