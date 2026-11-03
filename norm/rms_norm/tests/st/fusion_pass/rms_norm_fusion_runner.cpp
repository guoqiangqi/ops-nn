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
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <numeric>
#include <set>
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

EsTensorHolder Scalar(ge::es::EsGraphBuilder& builder, float value, ge::DataType dtype, const Dims& shape = {})
{
    if (dtype == ge::DT_FLOAT) {
        return builder.CreateConstV2(std::vector<float>{value}, shape, dtype);
    }
    uint16_t bits = 0;
    if (dtype == ge::DT_FLOAT16) {
        const _Float16 half = static_cast<_Float16>(value);
        std::memcpy(&bits, &half, sizeof(bits));
    } else {
        uint32_t fp32 = 0;
        std::memcpy(&fp32, &value, sizeof(fp32));
        bits = static_cast<uint16_t>((fp32 + 0x7fffU + ((fp32 >> 16) & 1U)) >> 16);
    }
    return builder.CreateConstV2(std::vector<uint16_t>{bits}, shape, dtype);
}

void SaveSourceNodes(const ge::Graph& graph, const std::string& path)
{
    std::ofstream file(path);
    for (const auto& node : graph.GetAllNodes()) {
        ge::AscendString name;
        Require(node.GetName(name) == ge::GRAPH_SUCCESS && name.GetString() != nullptr, "source node name missing");
        file << name.GetString() << '\t' << Type(node) << '\n';
    }
    Require(file.good(), "source node list write failed");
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
    if (argc != 13 && argc != 14) {
        std::cerr << "usage: runner DIR small|fused|native|auto T float32|float16|bfloat16 X_SHAPE GAMMA_SHAPE Q A R K "
                     "EPS SWITCH_JSON [GRAPH_VARIANT]\n";
        return 2;
    }
    const std::string directory = argv[1];
    const std::string mode = argv[2];
    const std::string variant = argc == 14 ? argv[13] : "standard";
    const std::set<std::string> variants{"standard",
                                         "swap",
                                         "addv2",
                                         "adds",
                                         "epsilon_vector",
                                         "epsilon_ones",
                                         "axes_negative",
                                         "axes_int32",
                                         "unsqueeze",
                                         "expand_dims",
                                         "direct_broadcast",
                                         "gamma_leading",
                                         "pow_near_two",
                                         "pow_near_half",
                                         "wrong_denominator",
                                         "reverse_mean_div",
                                         "distinct_x",
                                         "live_square",
                                         "beta",
                                         "batch_gamma",
                                         "non_tail_axis",
                                         "runtime_epsilon",
                                         "reassociate",
                                         "rstd_downcast"};
    if (variants.count(variant) == 0) {
        std::cerr << "unknown graph variant\n";
        return 2;
    }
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
        const size_t begin = (variant == "gamma_leading" || variant == "batch_gamma") ?
                                 shape.size() - 1 :
                                 shape.size() - gammaShape.size();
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
        EsTensorHolder auxiliary(nullptr);
        Dims axes;
        Dims restored = graphShape;
        int64_t count = 1;
        for (size_t i = begin; i < shape.size(); ++i) {
            axes.push_back(static_cast<int64_t>(i));
            restored[i] = 1;
            count *= shape[i];
        }
        if (variant == "non_tail_axis") {
            Require(shape.size() >= 2 && k == 0, "non-tail fixture requires rank >= 2 and keepdims");
            axes = {static_cast<int64_t>(shape.size()) - 2};
        } else if (variant == "axes_negative") {
            for (auto& axis : axes) {
                axis -= static_cast<int64_t>(shape.size());
            }
        }
        auto y = x;
        if (mode == "native") {
            auto weight = variant == "gamma_leading" ? Reshape(gamma, builder.CreateVector(Dims{shape.back()})) : gamma;
            y = RmsNorm(x, weight, epsilon).y;
        } else {
            Require(precision != 1 || mode != "fused", "T1 manual fusion is not qualified");
            const auto computeType = precision == 1 ? inputType : ge::DT_FLOAT;
            auto scalar = [&](float value) { return Scalar(builder, value, computeType); };
            auto work = precision >= 2 ? Cast(x, ge::DT_FLOAT) : x;
            auto squareX = precision == 4 ? Cast(x, ge::DT_FLOAT) : work;
            if (variant == "distinct_x") {
                squareX = builder.CreateInput(2, "other_x", computeType, ge::FORMAT_ND, graphShape);
            }
            auto squared = q == 0 ? Square(squareX) :
                           q == 1 ? Mul(squareX, squareX) :
                                    Pow(squareX, scalar(variant == "pow_near_two" ? 2.0001f : 2.0f));
            if (variant == "live_square") {
                auxiliary = squared;
            }
            auto axisTensor = variant == "axes_int32" ?
                                  builder.CreateVector(std::vector<int32_t>(axes.begin(), axes.end())) :
                                  builder.CreateVector(axes);
            auto mean = a == 0 ? ReduceMean(squared, axisTensor, k == 0) : ReduceSum(squared, axisTensor, k == 0);
            if (a == 1) {
                auto scale = scalar(1.0f / static_cast<float>(count + (variant == "wrong_denominator" ? 1 : 0)));
                mean = variant == "swap" ? Mul(scale, mean) : Mul(mean, scale);
            } else if (a == 2) {
                auto scale = scalar(static_cast<float>(count + (variant == "wrong_denominator" ? 1 : 0)));
                mean = variant == "reverse_mean_div" ? RealDiv(scale, mean) : RealDiv(mean, scale);
            }
            const Dims epsShape = variant == "epsilon_vector" ? Dims{1} :
                                  variant == "epsilon_ones"   ? Dims{1, 1, 1} :
                                                                Dims{};
            auto eps = variant == "runtime_epsilon" ?
                           builder.CreateInput(2, "epsilon", computeType, ge::FORMAT_ND, {}) :
                           Scalar(builder, epsilon, computeType, epsShape);
            auto stable = variant == "adds"  ? Adds(mean, epsilon) :
                          variant == "addv2" ? AddV2(mean, eps) :
                          variant == "swap"  ? Add(eps, mean) :
                                               Add(mean, eps);
            auto factor = r == 0 ? Rsqrt(stable) :
                          r == 3 ? Pow(stable, scalar(variant == "pow_near_half" ? -0.4999f : -0.5f)) :
                          r == 5 ? Pow(stable, scalar(variant == "pow_near_half" ? 0.4999f : 0.5f)) :
                                   Sqrt(stable);
            if (r == 1) {
                factor = Reciprocal(factor);
            } else if (r == 2) {
                factor = RealDiv(scalar(1.0f), factor);
            }
            if (k != 0 && variant != "direct_broadcast") {
                factor = variant == "unsqueeze"   ? Unsqueeze(factor, axes) :
                         variant == "expand_dims" ? ExpandDims(factor, builder.CreateScalar(int64_t{-1})) :
                                                    Reshape(factor, builder.CreateVector(restored));
            }
            if (variant == "rstd_downcast") {
                factor = Cast(Cast(factor, inputType), ge::DT_FLOAT);
            }
            if (variant == "reassociate") {
                work = Mul(work, gamma);
            }
            y = r >= 4 ? RealDiv(work, factor) : variant == "swap" ? Mul(factor, work) : Mul(work, factor);
            if (precision == 2 || precision == 4) {
                y = Cast(y, inputType);
            }
            if (variant != "reassociate") {
                y = variant == "swap" ? Mul(gamma, y) : Mul(y, gamma);
            }
            if (precision == 3) {
                y = Cast(y, inputType);
            }
            if (variant == "beta") {
                y = Add(y, Scalar(builder, 0.25f, inputType));
            }
        }
        std::vector<EsTensorHolder> graphOutputs{y};
        std::vector<ge::Shape> graphShapes{ge::Shape(graphShape), ge::Shape(gammaShape)};
        if (variant == "live_square") {
            graphOutputs.push_back(auxiliary);
        }
        if (variant == "distinct_x") {
            graphShapes.emplace_back(graphShape);
        } else if (variant == "runtime_epsilon") {
            graphShapes.emplace_back(Dims{});
        }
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
        SaveSourceNodes(*graph, directory + "/" + mode + "_source_nodes.tsv");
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
        if (variant == "distinct_x") {
            inputs.push_back(Input(directory + "/other_x.bin", shape, ge::DT_FLOAT, deviceInputs));
        } else if (variant == "runtime_epsilon") {
            inputs.push_back(Input(directory + "/epsilon.bin", {}, ge::DT_FLOAT, deviceInputs));
        }
        if (embedded) {
            inputs.push_back(WarmupInput());
        }
        ge::Session session(options);
        Require(session.AddGraph(0, *graph) == ge::SUCCESS, "AddGraph failed");
        std::vector<ge::Tensor> outputs;
        const auto first = session.RunGraph(0, inputs, outputs);
        std::cout << "RUN_STATUS=" << first << std::endl;
        Require(first == ge::SUCCESS, "RunGraph failed");
        Require(outputs.size() == graphOutputs.size() && outputs[0].GetTensorDesc().GetDataType() == inputType &&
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
        Require(outputs.size() == graphOutputs.size() && outputs[0].GetTensorDesc().GetDataType() == inputType &&
                    outputs[0].GetTensorDesc().GetShape().GetDims() == shape,
                "final output contract changed");
        // Validate the result after profiling too; a successful preparation run is insufficient.
        std::ofstream output(directory + "/" + mode + ".bin", std::ios::binary);
        output.write(reinterpret_cast<const char*>(outputs[0].GetData()), outputs[0].GetSize());
        Require(output.good(), "output write failed");
        if (variant == "live_square") {
            Require(outputs[1].GetTensorDesc().GetShape().GetDims() == shape &&
                        outputs[1].GetTensorDesc().GetDataType() == ge::DT_FLOAT,
                    "shared output contract changed");
            std::ofstream side(directory + "/" + mode + "_side.bin", std::ios::binary);
            side.write(reinterpret_cast<const char*>(outputs[1].GetData()), outputs[1].GetSize());
            Require(side.good(), "shared output write failed");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        result = 1;
    }
    ge::GEFinalize();
    return result;
}
