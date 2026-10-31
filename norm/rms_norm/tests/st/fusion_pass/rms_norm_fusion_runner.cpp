/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include "acl/acl.h"
#include "es_math_ops.h"
#include "es_nn_ops.h"
#include "ge/ge_api.h"
#include "ge/ge_utils.h"
#include "../../../op_graph/fusion_pass/rms_norm_fusion_pass.h"

namespace {
using Dims = std::vector<int64_t>;
using ge::es::EsTensorHolder;
void Require(bool value, const char* message)
{
    if (!value) {
        throw std::runtime_error(message);
    }
}
Dims ParseShape(const char* text)
{
    Dims dims;
    std::stringstream stream(text);
    std::string field;
    while (std::getline(stream, field, ',')) {
        dims.push_back(std::stoll(field));
    }
    Require(!dims.empty() && dims.size() <= 8 &&
                std::all_of(dims.begin(), dims.end(), [](int64_t d) { return d > 0 && d <= 1048576; }),
            "invalid shape");
    return dims;
}
ge::Tensor Input(const std::string& path, const Dims& shape, ge::DataType dtype, bool device)
{
    std::ifstream file(path, std::ios::binary);
    Require(file.good(), "input file missing");
    const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(file)), {});
    const int64_t count = std::accumulate(shape.begin(), shape.end(), int64_t{1}, std::multiplies<int64_t>());
    Require(bytes.size() == static_cast<size_t>(count * (dtype == ge::DT_FLOAT ? 4 : 2)), "input byte count mismatch");
    ge::TensorDesc desc(ge::Shape(shape), ge::FORMAT_ND, dtype);
    desc.SetPlacement(device ? ge::kPlacementDevice : ge::kPlacementHost);
    ge::Tensor tensor(desc);
    if (device) {
        Require(aclrtSetDevice(0) == ACL_SUCCESS, "input SetDevice failed");
        void* memory = nullptr;
        Require(aclrtMalloc(&memory, bytes.size(), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS,
                "input allocation failed");
        const auto status = tensor.SetData(static_cast<uint8_t*>(memory), bytes.size(),
                                           [](uint8_t* p) { (void)aclrtFree(p); });
        if (status != ge::GRAPH_SUCCESS) {
            (void)aclrtFree(memory);
            throw std::runtime_error("device input SetData failed");
        }
        Require(aclrtMemcpy(memory, bytes.size(), bytes.data(), bytes.size(), ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS,
                "input copy failed");
    } else {
        Require(tensor.SetData(bytes.data(), bytes.size()) == ge::GRAPH_SUCCESS, "SetData failed");
    }
    return tensor;
}
std::string Type(const ge::GNode& node)
{
    ge::AscendString type;
    node.GetType(type);
    return type.GetString() == nullptr ? "" : type.GetString();
}
class QualificationPass : public ops::RmsNormFusionPass {
    bool CheckTarget(const ge::GNode& node) const override
    {
        bool supported = false;
        ge::AscendString reason;
        const auto status = ge::GeUtils::CheckNodeSupportOnAicore(node, supported, reason);
        std::cout << "CHECKER_STATUS=" << status << " SUPPORTED=" << supported
                  << " REASON=" << (reason.GetString() == nullptr ? "" : reason.GetString()) << std::endl;
        return status == ge::SUCCESS && supported;
    }
};

EsTensorHolder AddWarmup(ge::es::EsGraphBuilder& builder, int64_t index)
{
    using namespace ge::es;
    const Dims shape{128, 1024, 1024};
    const auto input = builder.CreateInput(index, "warmup", ge::DT_FLOAT16, ge::FORMAT_ND, shape);
    const auto flat = Reshape(input, builder.CreateVector(Dims{134217728}));
    return ArgMaxV2(flat, builder.CreateScalar(int64_t{0}));
}

ge::Tensor WarmupInput()
{
    constexpr size_t bytes = 256UL * 1024 * 1024;
    const Dims shape{128, 1024, 1024};
    Require(aclrtSetDevice(0) == ACL_SUCCESS, "warmup SetDevice failed");
    void* memory = nullptr;
    Require(aclrtMalloc(&memory, bytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, "warmup allocation failed");
    ge::TensorDesc desc(ge::Shape(shape), ge::FORMAT_ND, ge::DT_FLOAT16);
    desc.SetPlacement(ge::kPlacementDevice);
    ge::Tensor tensor(desc);
    const auto status = tensor.SetData(static_cast<uint8_t*>(memory), bytes, [](uint8_t* p) { (void)aclrtFree(p); });
    if (status != ge::GRAPH_SUCCESS) {
        (void)aclrtFree(memory);
        throw std::runtime_error("warmup SetData failed");
    }
    Require(aclrtMemset(memory, bytes, 0, bytes) == ACL_SUCCESS, "warmup initialization failed");
    return tensor;
}

ge::Tensor PrepareWarmup(ge::Session& session)
{
    ge::es::EsGraphBuilder builder("RmsNormQualificationWarmup");
    const auto output = AddWarmup(builder, 0);
    auto graph = builder.BuildAndReset({output});
    Require(graph != nullptr && session.AddGraph(1, *graph) == ge::SUCCESS, "warmup AddGraph failed");
    return WarmupInput();
}

void OrderAfterWarmup(ge::Graph& graph, ge::GNode warmup)
{
    ge::AscendString warmupName, reshapeName;
    Require(warmup.GetName(warmupName) == ge::GRAPH_SUCCESS, "warmup name missing");
    const auto reshape = warmup.GetInDataNodesAndPortIndexs(0);
    Require(reshape.first != nullptr && reshape.first->GetName(reshapeName) == ge::GRAPH_SUCCESS,
            "warmup reshape missing");
    for (auto node : graph.GetAllNodes()) {
        ge::AscendString name;
        Require(node.GetName(name) == ge::GRAPH_SUCCESS, "node name missing");
        const auto type = Type(node);
        if (type != "Const" && type != "Data" && type != "NetOutput" && name != warmupName && name != reshapeName) {
            Require(graph.AddControlEdge(warmup, node) == ge::GRAPH_SUCCESS, "warmup ordering failed");
        }
    }
}

int ProbeWarmup()
{
    const std::map<ge::AscendString, ge::AscendString> options{{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "0"}};
    Require(ge::GEInitialize(options) == ge::SUCCESS, "probe GEInitialize failed");
    {
        ge::Session session(options);
        const auto input = PrepareWarmup(session);
        std::vector<ge::Tensor> outputs;
        Require(session.RunGraph(1, {input}, outputs) == ge::SUCCESS, "ArgMax warmup probe failed");
        Require(aclrtSynchronizeDevice() == ACL_SUCCESS, "probe synchronization failed");
    }
    ge::GEFinalize();
    std::cout << "OPS_WARMUP_PROBE_RESULT: {\"logical_op\":\"ArgMax\","
                 "\"implementation\":\"ge_argmax_256mib_fp16_v1\"}\n";
    return 0;
}
} // namespace

// Inputs are generated once by the Python driver and reused byte-for-byte by all three modes.
int main(int argc, char** argv)
{
    if (argc == 3 && std::string(argv[1]) == "--probe-warmup-op" && std::string(argv[2]) == "ArgMax") {
        try {
            return ProbeWarmup();
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
    if (argc != 13) {
        std::cerr << "usage: runner DIR small|fused|native|auto T float32|float16|bfloat16 X_SHAPE GAMMA_SHAPE Q A R K "
                     "EPS SWITCH_JSON\n";
        return 2;
    }
    const std::string directory = argv[1];
    const std::string mode = argv[2];
    const int precision = std::stoi(argv[3]);
    const std::string dtype = argv[4];
    const auto inputType = dtype == "float32" ? ge::DT_FLOAT : dtype == "float16" ? ge::DT_FLOAT16 : ge::DT_BF16;
    const auto gammaType = precision == 2 || precision == 4 || precision == 1 ? inputType : ge::DT_FLOAT;
    const auto shape = ParseShape(argv[5]);
    const auto gammaShape = ParseShape(argv[6]);
    if ((mode != "small" && mode != "fused" && mode != "native" && mode != "auto") ||
        (dtype != "float32" && dtype != "float16" && dtype != "bfloat16")) {
        std::cerr << "invalid mode or dtype\n";
        return 2;
    }
    const int q = std::stoi(argv[7]);
    const int a = std::stoi(argv[8]);
    const int r = std::stoi(argv[9]);
    const int k = std::stoi(argv[10]);
    const float epsilon = std::stof(argv[11]);
    const std::map<ge::AscendString, ge::AscendString> options{
        {"ge.exec.deviceId", "0"},
        {"ge.graphRunMode", "0"},
        {"ge.exec.precision_mode", "must_keep_origin_dtype"},
        {"ge.fusionSwitchFile", argv[12]},
        {"ge.socVersion", std::getenv("SOC_VERSION") == nullptr ? "Ascend950PR_9579" : std::getenv("SOC_VERSION")}};
    const auto init = ge::GEInitialize(options);
    if (init != ge::SUCCESS) {
        std::cerr << "GEInitialize=" << init << '\n';
        return 1;
    }
    int result = 0;
    try {
        using namespace ge::es;
        const bool profile = std::getenv("RMS_NORM_PROFILE") != nullptr;
        const bool embedded = profile && std::getenv("RMS_NORM_EMBEDDED_WARMUP") != nullptr;
        const bool deviceInputs = std::getenv("RMS_NORM_DEVICE_INPUTS") != nullptr;
        const bool dynamic = std::getenv("RMS_NORM_DYNAMIC_PREFIX") != nullptr;
        const bool opProfile = std::getenv("RMS_NORM_OP_PROFILE") != nullptr;
        Require(!opProfile || (dynamic && !profile),
                "operator replay requires a dynamic graph and no application profiling");
        Require(!embedded || mode != "auto", "use fused mode for profiling with graph control edges");
        Require(gammaShape.size() <= shape.size(), "gamma rank");
        const size_t begin = shape.size() - gammaShape.size();
        Require(!dynamic || begin > 0, "dynamic prefix requires a non-normalized axis");
        auto graphShape = shape;
        if (dynamic) {
            graphShape[0] = -1;
        }
        std::cout << "INPUT_PLACEMENT=" << (deviceInputs ? "device" : "host") << " DYNAMIC_PREFIX=" << dynamic
                  << std::endl;
        EsGraphBuilder builder("RmsNormQualification");
        auto x = builder.CreateInput(0, "x", inputType, ge::FORMAT_ND, graphShape);
        auto gamma = builder.CreateInput(1, "gamma", gammaType, ge::FORMAT_ND, gammaShape);
        Dims axes;
        Dims restored = graphShape;
        int64_t count = 1;
        for (size_t i = begin; i < shape.size(); ++i) {
            axes.push_back(static_cast<int64_t>(i));
            restored[i] = 1;
            count *= shape[i];
        }
        auto y = x;
        if (mode == "native") {
            y = RmsNorm(x, gamma, epsilon).y;
        } else {
            Require(precision != 1, "T1 requires separate workload qualification");
            auto work = precision >= 2 ? Cast(x, ge::DT_FLOAT) : x;
            auto squareX = precision == 4 ? Cast(x, ge::DT_FLOAT) : work;
            auto squared = q == 0 ? Square(squareX) : q == 1 ? Mul(squareX, squareX) : Pow(squareX, 2.0f);
            auto mean = a == 0 ? ReduceMean(squared, builder.CreateVector(axes), k == 0) :
                                 ReduceSum(squared, builder.CreateVector(axes), k == 0);
            if (a == 1) {
                mean = Mul(mean, 1.0f / static_cast<float>(count));
            } else if (a == 2) {
                mean = RealDiv(mean, static_cast<float>(count));
            }
            auto stable = Add(mean, epsilon);
            auto factor = r == 0 ? Rsqrt(stable) :
                          r == 3 ? Pow(stable, -0.5f) :
                          r == 5 ? Pow(stable, 0.5f) :
                                   Sqrt(stable);
            if (r == 1) {
                factor = Reciprocal(factor);
            } else if (r == 2) {
                factor = RealDiv(1.0f, factor);
            }
            if (k != 0) {
                factor = Reshape(factor, builder.CreateVector(restored));
            }
            y = r >= 4 ? RealDiv(work, factor) : Mul(work, factor);
            if (precision == 2 || precision == 4) {
                y = Cast(y, inputType);
            }
            y = Mul(y, gamma);
            if (precision == 3) {
                y = Cast(y, inputType);
            }
        }
        std::vector<EsTensorHolder> graphOutputs{y};
        std::vector<ge::Shape> graphShapes{ge::Shape(graphShape), ge::Shape(gammaShape)};
        ge::GNode warmupNode;
        if (embedded) {
            const auto warmup = AddWarmup(builder, 2);
            warmupNode = *warmup.GetProducer();
            graphOutputs.push_back(warmup);
            graphShapes.emplace_back(Dims{128, 1024, 1024});
        }
        ge::GraphPtr graph = builder.BuildAndReset(graphOutputs);
        Require(graph != nullptr, "BuildAndReset failed");
        Require(ge::GeUtils::InferShape(*graph, graphShapes) == ge::SUCCESS, "source InferShape failed");
        if (mode == "fused") {
            ge::CustomPassContext context;
            context.SetPassName("RmsNormFusionQualification");
            QualificationPass pass;
            const auto status = pass.Run(graph, context);
            std::cout << "PASS_STATUS=" << status << std::endl;
            Require(status == ge::SUCCESS, "production pass did not fuse");
        }
        size_t fusedNodes = 0;
        for (const auto& node : graph->GetAllNodes()) {
            fusedNodes += Type(node) == "RmsNorm";
        }
        Require(fusedNodes == (mode == "small" || mode == "auto" ? 0U : 1U), "wrong RmsNorm node count");
        if (embedded) {
            // Instrument after the production pass: its control-dependency guard must remain strict.
            OrderAfterWarmup(*graph, warmupNode);
        }
        graph->SaveToFile((directory + "/" + mode + "_graph").c_str());
        std::vector<ge::Tensor> inputs{Input(directory + "/x.bin", shape, inputType, deviceInputs),
                                       Input(directory + "/gamma.bin", gammaShape, gammaType, deviceInputs)};
        if (embedded) {
            inputs.push_back(WarmupInput());
        }
        ge::Session session(options);
        Require(session.AddGraph(0, *graph) == ge::SUCCESS, "AddGraph failed");
        std::vector<ge::Tensor> outputs;
        const auto first = session.RunGraph(0, inputs, outputs);
        std::cout << "RUN_STATUS=" << first << std::endl;
        Require(first == ge::SUCCESS, "RunGraph failed");
        Require(outputs.size() == (embedded ? 2U : 1U) && outputs[0].GetTensorDesc().GetDataType() == inputType &&
                    outputs[0].GetTensorDesc().GetShape().GetDims() == shape,
                "external output contract changed");
        if (opProfile) {
            // msprof op performs its own warm-up before every captured kernel. Execute ten
            // complete graphs so every operator in the original sequence is represented ten times.
            for (int group = 1; group < 10; ++group) {
                Require(session.RunGraph(0, inputs, outputs) == ge::SUCCESS, "operator replay target failed");
                Require(aclrtSynchronizeDevice() == ACL_SUCCESS, "operator replay synchronization failed");
            }
        }
        if (profile) {
            ge::Tensor warmup;
            if (!embedded) {
                warmup = PrepareWarmup(session);
            }
            // The first target above is preparation. Each measured target follows a 256 MiB ArgMax.
            // Only device task durations from msprof are used as performance evidence.
            for (int group = 0; group < 10; ++group) {
                if (!embedded) {
                    Require(session.RunGraph(1, {warmup}, outputs) == ge::SUCCESS, "warmup failed");
                    Require(aclrtSynchronizeDevice() == ACL_SUCCESS, "warmup synchronization failed");
                }
                Require(session.RunGraph(0, inputs, outputs) == ge::SUCCESS, "target failed");
                Require(aclrtSynchronizeDevice() == ACL_SUCCESS, "target synchronization failed");
            }
        }
        Require(outputs.size() == (embedded ? 2U : 1U) && outputs[0].GetTensorDesc().GetDataType() == inputType &&
                    outputs[0].GetTensorDesc().GetShape().GetDims() == shape,
                "final output contract changed");
        // Validate the result after profiling too; a successful preparation run is insufficient.
        std::ofstream output(directory + "/" + mode + ".bin", std::ios::binary);
        output.write(reinterpret_cast<const char*>(outputs[0].GetData()), outputs[0].GetSize());
        Require(output.good(), "output write failed");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        result = 1;
    }
    ge::GEFinalize();
    return result;
}
