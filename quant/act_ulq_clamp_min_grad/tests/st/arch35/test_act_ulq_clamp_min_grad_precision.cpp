/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "ge/ge_api.h"
#include "graph/graph.h"
#include "graph/tensor.h"
#include "ops_proto_math.h"
#include "tiling/platform/platform_ascendc.h"
#include "../../../op_graph/act_ulq_clamp_min_grad_proto.h"

namespace {
constexpr size_t kFp32Lanes = 64;
constexpr size_t kChunksPerCore = 4;
constexpr float kCancellationValue = 0x1p24f;

struct GeFinalizer {
    ~GeFinalizer() { ge::GEFinalize(); }
};

struct Sample {
    size_t index;
    float gradient;
    float loss;
    float maskMagnitude;
};

struct Fixture {
    std::string name;
    size_t length;
    std::vector<Sample> samples;
    double expected;
    bool supportsBoolMask = true;
};

std::vector<Fixture> MakeFixtures(size_t cores, size_t ubBytes)
{
    // A chunk cannot contain more FP32 inputs than the entire UB can hold.
    // Separate the samples by at least that bound, rounded up to 64 lanes.
    const size_t spacing = ((ubBytes / sizeof(float) + kFp32Lanes - 1) / kFp32Lanes) * kFp32Lanes;
    const size_t largeLength = cores * kChunksPerCore * spacing + 1;
    // In the large shape the first group's span is >= largeLength / cores,
    // so indices 0, spacing and 2*spacing are in distinct chunks of that group.
    // Conversely, indices 0 and largeLength-1 belong to different groups.
    return {
        {"lane_cancellation", 3,
         {{0, kCancellationValue, 0, 1}, {1, 1, 0, 1}, {2, -kCancellationValue, 0, 1}}, 1},
        {"tail_preserves_lanes", kFp32Lanes + 1,
         {{0, kCancellationValue, 0, 1}, {1, 1, 0, 1}, {kFp32Lanes, -kCancellationValue, 0, 1}}, 1},
        {"cross_r_chunks", largeLength,
         {{0, kCancellationValue, 0, 1}, {spacing, 1, 0, 1}, {2 * spacing, -kCancellationValue, 0, 1}}, 1},
        {"cross_groups", largeLength,
         {{0, kCancellationValue, 0, 1}, {1, 1, 0, 1}, {largeLength - 1, -kCancellationValue, 0, 1}}, 1},
        {"addition_residual", 2,
         {{0, 1, kCancellationValue, 1}, {1, -1, kCancellationValue, 0}}, 1},
        {"multiplication_residual", 2,
         {{0, 0x1.000002p0f, 0, 0x1.000002p0f}, {1, -1, 0, 0x1.000004p0f}}, 0x1p-46, false},
        {"finite_coefficient_overflow", 1, {{0, 0.25f, 0x1p127f, 0x1p127f}}, 0x1p126, false},
    };
}

bool RunFixture(const Fixture& fixture, bool boolMask, ge::Session& session, uint32_t graphId)
{
    const std::string name = fixture.name + (boolMask ? "_bool" : "_float");
    std::vector<float> gradient(fixture.length, 0);
    std::vector<float> loss(fixture.length, 0);
    std::vector<float> floatMask(boolMask ? 0 : fixture.length, 0);
    std::vector<uint8_t> booleanMask(boolMask ? fixture.length : 0, 0);
    for (const auto& sample : fixture.samples) {
        gradient[sample.index] = sample.gradient;
        loss[sample.index] = sample.loss;
        if (boolMask) {
            booleanMask[sample.index] = sample.maskMagnitude != 0;
        } else {
            floatMask[sample.index] = -sample.maskMagnitude;
        }
    }

    // The independent reference evaluates the actual inputs entirely in FP64.
    // These sparse fixtures also have explicit, exactly representable answers.
    double expected = 0;
    for (size_t index = 0; index < fixture.length; ++index) {
        const double magnitude = boolMask ? static_cast<double>(booleanMask[index]) :
                                           std::abs(static_cast<double>(floatMask[index]));
        expected += static_cast<double>(gradient[index]) * (static_cast<double>(loss[index]) + magnitude);
    }
    if (expected != fixture.expected) {
        std::cerr << name << ": invalid fixture reference\n";
        return false;
    }

    ge::Graph graph(name.c_str());
    ge::TensorDesc floatDesc(ge::Shape({static_cast<int64_t>(fixture.length)}), ge::FORMAT_ND, ge::DT_FLOAT);
    floatDesc.SetPlacement(ge::kPlacementHost);
    ge::TensorDesc maskDesc(floatDesc);
    maskDesc.SetDataType(boolMask ? ge::DT_BOOL : ge::DT_FLOAT);
    const std::array<ge::TensorDesc, 3> descriptors = {floatDesc, maskDesc, floatDesc};
    const auto* maskData = boolMask ? booleanMask.data() : reinterpret_cast<const uint8_t*>(floatMask.data());
    const std::array<const uint8_t*, 3> addresses = {
        reinterpret_cast<const uint8_t*>(gradient.data()), maskData, reinterpret_cast<const uint8_t*>(loss.data())};
    const std::array<size_t, 3> bytes = {
        gradient.size() * sizeof(float), fixture.length * (boolMask ? sizeof(uint8_t) : sizeof(float)),
        loss.size() * sizeof(float)};
    std::vector<ge::Operator> nodes;
    std::vector<ge::Tensor> inputs;
    for (size_t index = 0; index < descriptors.size(); ++index) {
        const std::string inputName = "input_" + std::to_string(index);
        auto node = ge::op::Data(inputName.c_str()).set_attr_index(static_cast<int64_t>(index));
        node.update_input_desc_x(descriptors[index]);
        node.update_output_desc_y(descriptors[index]);
        graph.AddOp(node);
        nodes.push_back(node);
        inputs.emplace_back(descriptors[index], addresses[index], bytes[index]);
    }
    auto op = ge::op::ActULQClampMinGrad("act_ulq_clamp_min_grad");
    op.update_input_desc_y_grad(floatDesc);
    op.update_input_desc_clamp_min_mask(maskDesc);
    op.update_input_desc_x_clamped_loss(floatDesc);
    op.set_input_y_grad(nodes[0]);
    op.set_input_clamp_min_mask(nodes[1]);
    op.set_input_x_clamped_loss(nodes[2]);
    op.update_output_desc_clamp_min_grad(
        ge::TensorDesc(ge::Shape(std::vector<int64_t>{}), ge::FORMAT_ND, ge::DT_FLOAT));
    graph.AddOp(op);
    graph.SetInputs(nodes).SetOutputs({op});
    std::vector<ge::Tensor> outputs;
    if (session.AddGraph(graphId, graph) != ge::SUCCESS ||
        session.RunGraph(graphId, inputs, outputs) != ge::SUCCESS) {
        std::cerr << name << ": GE execution failed: " << ge::GEGetErrorMsgV2().GetString() << '\n';
        return false;
    }
    if (outputs.size() != 1 || outputs[0].GetSize() != sizeof(float) ||
        outputs[0].GetTensorDesc().GetDataType() != ge::DT_FLOAT ||
        outputs[0].GetTensorDesc().GetShape().GetDimNum() != 0) {
        std::cerr << name << ": unexpected output descriptor\n";
        return false;
    }
    float actual;
    std::memcpy(&actual, outputs[0].GetData(), sizeof(actual));
    const bool passed = std::isfinite(actual) && actual == static_cast<float>(expected);
    std::cout << (passed ? "PASS " : "FAIL ") << name << " length=" << fixture.length << std::hexfloat
              << " expected=" << expected << " actual=" << actual << std::defaultfloat << std::endl;
    if (session.RemoveGraph(graphId) != ge::SUCCESS) {
        std::cerr << name << ": RemoveGraph failed\n";
        return false;
    }
    return passed;
}
} // namespace

int main(int argc, char** argv)
{
    if (argc != 3) {
        std::cerr << "Usage: precision_st DEVICE_ID CASE_NAME_OR_all\n";
        return 2;
    }
    const std::map<ge::AscendString, ge::AscendString> options = {
        {"ge.exec.deviceId", argv[1]}, {"ge.graphRunMode", "1"}};
    if (ge::GEInitialize(options) != ge::SUCCESS) {
        std::cerr << "GEInitialize failed\n";
        return 1;
    }
    GeFinalizer finalizer;
    const char* soc = aclrtGetSocName();
    auto* platform = soc == nullptr ? nullptr : platform_ascendc::PlatformAscendCManager::GetInstance(soc);
    uint64_t ubBytes = 0;
    if (platform == nullptr) {
        std::cerr << "Cannot query device platform\n";
        return 1;
    }
    platform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    const size_t cores = platform->GetCoreNumAiv();
    if (cores < 2 || ubBytes < kFp32Lanes * sizeof(float)) {
        std::cerr << "These regressions require at least two AIV cores and one FP32 vector of UB\n";
        return 1;
    }
    std::cout << "soc=" << soc << " AIV=" << cores << " UB=" << ubBytes << std::endl;
    ge::Session session(std::map<ge::AscendString, ge::AscendString>{
        {"ge.exec.placement", "DEVICE"}, {"ge.jit_compile", "0"}});
    size_t failures = 0;
    uint32_t graphId = 0;
    for (const auto& fixture : MakeFixtures(cores, ubBytes)) {
        if (std::string(argv[2]) != "all" && fixture.name != argv[2]) {
            continue;
        }
        failures += !RunFixture(fixture, false, session, ++graphId);
        if (fixture.supportsBoolMask) {
            failures += !RunFixture(fixture, true, session, ++graphId);
        }
    }
    if (graphId == 0) {
        std::cerr << "Unknown fixture: " << argv[2] << '\n';
        return 2;
    }
    std::cout << "Device precision regressions: " << (graphId - failures) << '/' << graphId << " passed\n";
    return failures == 0 ? 0 : 1;
}
