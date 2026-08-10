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
 * \file inplace_add_layer_norm_fusion_pass.cpp
 * \brief AddLayerNorm --> InplaceAddLayerNorm (es API rewrite of the legacy FusionTurbo pass)
 */
#include <cstdlib>
#include <set>
#include <string>
#include <vector>

#include "common/inc/error_util.h"
#include "es_nn_ops.h"
#include "external/ge_common/ge_api_types.h"
#include "ge/ge_utils.h"
#include "platform/platform_info.h"
#include "version/ge-compiler_version.h"
#include "acl/acl_rt.h"
#include "inplace_add_layer_norm_fusion_pass.h"

#if GE_COMPILER_VERSION_NUM >= 90100000

namespace ops {
namespace {
const std::string kPassName = "ZInplaceAddLayerNormFusionPass";

// AddLayerNorm 输入下标
const int32_t kInputX1 = 0;
const int32_t kInputX2 = 1;
const int32_t kInputGamma = 2;

const int32_t kInputRefNums = 2;
const int64_t kMainPartsNums = 4;
// 动态 shape 下认为原地有收益的归约轴大小
const int64_t kReduceAxisValue = 5120;
// L2 收益经验系数
const int64_t kL2UpperFactor = 2; // inputSize > 2 * L2 → 太大，不原地
const int64_t kL2LowerFactor = 2; // inputSize * parts < L2 / 2 → 太小，不原地

const int64_t kAddLnCaptureIdx = 0l;
const float32_t kDefaultEpsilon = 0.00001f;

// GE 版本下限：PatternFusionPassV2 与 CustomPassContext::GetOptionValue 依赖的最低版本
constexpr int32_t kMinRuntimeVersion = 90100000;
const char* const kGeCompilerPkgName = "ge-compiler";

// 运行时check
bool IsRuntimeSupported()
{
    int32_t version = 0;
    (void)aclsysGetVersionNum(const_cast<char*>(kGeCompilerPkgName), &version);
    return version >= kMinRuntimeVersion;
}

CustomPassStage GetStageByRuntime()
{
    return IsRuntimeSupported() ? CustomPassStage::kAfterInferShape : CustomPassStage::kCompatibleInherited;
}

bool IsInferenceScene(CustomPassContext& pass_context)
{
    AscendString value;
    if (pass_context.GetOptionValue(AscendString(OPTION_GRAPH_RUN_MODE), value) != GRAPH_SUCCESS) {
        OPS_LOG_D(kPassName.c_str(), "Get graph run mode failed, treat as inference scene.");
        return true;
    }
    const char* mode_str = value.GetString();
    if (mode_str == nullptr) {
        return true;
    }
    const int32_t base = 10;
    const int32_t mode = static_cast<int32_t>(std::strtol(mode_str, nullptr, base));
    if (static_cast<GraphRunMode>(mode) == TRAIN) {
        OPS_LOG_D(kPassName.c_str(), "Train mode is not supported, skip inplace fusion.");
        return false;
    }
    return true;
}

bool GetCapturedNode(const std::unique_ptr<MatchResult>& match_result, int64_t index, GNode& node)
{
    NodeIo node_io;
    OP_LOGE_IF(match_result->GetCapturedTensor(index, node_io) != SUCCESS, false, kPassName.c_str(),
               "get captured node failed, index is %ld.", index);
    node = node_io.node;
    return true;
}

bool IsUnknownShape(const Shape& shape)
{
    const auto dims = shape.GetDims();
    for (const auto dim : dims) {
        if (dim < 0) {
            return true;
        }
    }
    return false;
}

bool IsSupportedPlatform()
{
    fe::PlatformInfo platform_info;
    fe::OptionalInfo optional_info;
    OP_LOGE_IF(
        fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_info, optional_info) != SUCCESS,
        false, kPassName.c_str(), "Get platform_info failed.");

    const std::string soc = platform_info.str_info.short_soc_version;
    OPS_LOG_D(kPassName.c_str(), "Platform short soc: %s", soc.c_str());
    const static std::set<std::string> support_soc = {"Ascend910B", "Ascend910_93", "Ascend950"};
    if (support_soc.count(soc) == 0) {
        OPS_LOG_D(kPassName.c_str(), "Platform is not support.");
        return false;
    }
    return true;
}

bool IsShapeSupport(const GNode& node)
{
    TensorDesc x1_desc;
    OP_LOGE_IF(node.GetInputDesc(kInputX1, x1_desc) != GRAPH_SUCCESS, false, kPassName.c_str(),
               "get x1 input desc failed.");
    const Shape x1_shape = x1_desc.GetShape();

    // 动态 shape：仅当末维等于经验归约轴大小时认为原地有收益
    if (IsUnknownShape(x1_shape)) {
        const size_t dim_num = x1_shape.GetDimNum();
        if (dim_num == 0) {
            return false;
        }
        const bool effective = x1_shape.GetDim(dim_num - 1) == kReduceAxisValue;
        OPS_LOG_D(kPassName.c_str(), "Dynamic shape, inplace effective: %d.", static_cast<int32_t>(effective));
        return effective;
    }

    // 静态 shape：按字节数与 L2 大小对比
    const int64_t shape_size = x1_shape.GetShapeSize();
    const int64_t type_size = static_cast<int64_t>(GetSizeByDataType(x1_desc.GetDataType()));
    const int64_t x1_size = shape_size * type_size;

    fe::PlatFormInfos platform_infos;
    fe::OptionalInfos optional_infos;
    OP_LOGE_IF(
        fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_infos, optional_infos) != SUCCESS,
        false, kPassName.c_str(), "Get platform_infos failed.");
    std::string l2_size_str;
    platform_infos.GetPlatformRes("SoCInfo", "l2_size", l2_size_str);
    const int64_t l2_size = static_cast<int64_t>(std::atol(l2_size_str.c_str()));
    if (l2_size <= 0) {
        OPS_LOG_D(kPassName.c_str(), "Invalid l2_size: %s.", l2_size_str.c_str());
        return false;
    }

    if (x1_size > l2_size * kL2UpperFactor) {
        OPS_LOG_D(kPassName.c_str(), "Input x1 size is much more than l2 cache, no need to inplace.");
        return false;
    }
    if (x1_size * kMainPartsNums < l2_size / kL2LowerFactor) {
        OPS_LOG_D(kPassName.c_str(), "Inputs and outputs size is much less than l2 cache, no need to inplace.");
        return false;
    }
    return true;
}

// 原地可行性：x1/x2 必须被 AddLayerNorm 独占消费；上游多输出且连续输出时不可原地。
bool IsFusionInplace(const GNode& node)
{
    for (int32_t input_idx = 0; input_idx < kInputRefNums; ++input_idx) {
        const auto peer = node.GetInDataNodesAndPortIndexs(input_idx);
        const GNodePtr producer = peer.first;
        const int32_t producer_port = peer.second;
        if (producer == nullptr) {
            OPS_LOG_D(kPassName.c_str(), "Input %d producer is null.", input_idx);
            return false;
        }

        // 该输入若还被其它节点消费，原地写回会踩踏其数据
        const auto consumers = producer->GetOutDataNodesAndPortIndexs(producer_port);
        if (consumers.size() > 1) {
            OPS_LOG_D(kPassName.c_str(), "Input %d is used by other nodes, cannot inplace.", input_idx);
            return false;
        }

        // 上游多输出 + 连续输出属性：内存连续块不可单独原地改写
        const size_t producer_output_num = producer->GetOutputsSize();
        bool is_continuous_output = false;
        (void)node.GetAttr(AscendString("continuous_output"), is_continuous_output);
        if (producer_output_num > 1 && is_continuous_output) {
            OPS_LOG_D(kPassName.c_str(), "Peer producer has continuous multi-outputs, cannot inplace.");
            return false;
        }
    }
    return IsShapeSupport(node);
}

// x1 / x2 / gamma 的 dtype 必须一致
bool IsSameInputDataType(const GNode& node)
{
    TensorDesc x1_desc;
    TensorDesc x2_desc;
    TensorDesc gamma_desc;
    OP_LOGE_IF(node.GetInputDesc(kInputX1, x1_desc) != GRAPH_SUCCESS, false, kPassName.c_str(), "get x1 desc failed.");
    OP_LOGE_IF(node.GetInputDesc(kInputX2, x2_desc) != GRAPH_SUCCESS, false, kPassName.c_str(), "get x2 desc failed.");
    OP_LOGE_IF(node.GetInputDesc(kInputGamma, gamma_desc) != GRAPH_SUCCESS, false, kPassName.c_str(),
               "get gamma desc failed.");
    if (x1_desc.GetDataType() != x2_desc.GetDataType() || x1_desc.GetDataType() != gamma_desc.GetDataType()) {
        OPS_LOG_D(kPassName.c_str(), "Inputs have different data type, do not fuse.");
        return false;
    }
    return true;
}

PatternUniqPtr MakePattern(bool with_bias)
{
    auto graph_builder = es::EsGraphBuilder(kPassName.c_str());
    es::AddLayerNormOutput out;
    if (with_bias) {
        auto [x1, x2, gamma, beta, bias] = graph_builder.CreateInputs<5>();
        out = es::AddLayerNorm(x1, x2, gamma, beta, bias);
    } else {
        auto [x1, x2, gamma, beta] = graph_builder.CreateInputs<4>();
        out = es::AddLayerNorm(x1, x2, gamma, beta);
    }

    std::vector<es::EsTensorHolder> outputs = {out.y, out.mean, out.rstd, out.x};
    auto graph = graph_builder.BuildAndReset(outputs);
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*out.y.GetProducer(), 0});
    return pattern;
}

std::vector<es::EsTensorHolder> CreateReplacementInputs(es::EsGraphBuilder& graph_builder,
                                                        const std::vector<SubgraphInput>& subgraph_inputs)
{
    std::vector<es::EsTensorHolder> inputs;
    for (size_t i = 0; i < subgraph_inputs.size(); ++i) {
        const auto all_inputs = subgraph_inputs[i].GetAllInputs();
        if (all_inputs.empty()) {
            OPS_LOG_E(kPassName.c_str(), "subgraph input is empty.");
            return {};
        }
        TensorDesc tensor_desc;
        const auto match_node = all_inputs.at(0);
        if (match_node.node.GetInputDesc(match_node.index, tensor_desc) != GRAPH_SUCCESS) {
            OPS_LOG_E(kPassName.c_str(), "get subgraph input desc failed.");
            return {};
        }
        auto data = graph_builder.CreateInput(
            static_cast<int64_t>(i), ("replacement_input_" + std::to_string(i)).c_str(), tensor_desc.GetDataType(),
            tensor_desc.GetFormat(), tensor_desc.GetShape().GetDims());
        inputs.emplace_back(data);
    }
    return inputs;
}

Status InferShape(const std::unique_ptr<Graph>& replace_graph, const std::vector<SubgraphInput>& subgraph_inputs)
{
    std::vector<Shape> input_shapes;
    for (const auto& subgraph_input : subgraph_inputs) {
        const auto all_inputs = subgraph_input.GetAllInputs();
        if (all_inputs.empty()) {
            OPS_LOG_E(kPassName.c_str(), "subgraph input is empty.");
            return FAILED;
        }
        TensorDesc tensor_desc;
        const auto match_node = all_inputs.at(0);
        if (match_node.node.GetInputDesc(match_node.index, tensor_desc) != GRAPH_SUCCESS) {
            OPS_LOG_E(kPassName.c_str(), "get subgraph input desc failed.");
            return FAILED;
        }
        input_shapes.emplace_back(tensor_desc.GetShape());
    }
    return GeUtils::InferShape(*replace_graph, input_shapes);
}

} // namespace

std::vector<PatternUniqPtr> ZInplaceAddLayerNormFusionPass::Patterns()
{
    std::vector<PatternUniqPtr> patterns;
    patterns.emplace_back(MakePattern(true));
    patterns.emplace_back(MakePattern(false));
    return patterns;
}

bool ZInplaceAddLayerNormFusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& match_result,
                                                      CustomPassContext& pass_context)
{
    OPS_LOG_D(kPassName.c_str(), "Enter ZInplaceAddLayerNormFusionPass MeetRequirements.");
    if (!IsRuntimeSupported()) {
        OPS_LOG_D(kPassName.c_str(), "Runtime ge-compiler version is lower than required, skip.");
        return false;
    }

    if (!IsInferenceScene(pass_context)) {
        return false;
    }

    if (!IsSupportedPlatform()) {
        return false;
    }

    GNode add_ln_node;
    if (!GetCapturedNode(match_result, kAddLnCaptureIdx, add_ln_node)) {
        return false;
    }

    if (!IsFusionInplace(add_ln_node)) {
        OPS_LOG_D(kPassName.c_str(), "Check inplace condition failed.");
        return false;
    }

    if (!IsSameInputDataType(add_ln_node)) {
        return false;
    }
    return true;
}

std::unique_ptr<Graph> ZInplaceAddLayerNormFusionPass::Replacement(const std::unique_ptr<MatchResult>& match_result,
                                                                   CustomPassContext& pass_context)
{
    (void)pass_context;
    OPS_LOG_D(kPassName.c_str(), "Enter Replacement for ZInplaceAddLayerNormFusionPass.");
    GNode add_ln_node;
    OP_LOGE_IF(!GetCapturedNode(match_result, kAddLnCaptureIdx, add_ln_node), nullptr, kPassName.c_str(),
               "Get captured AddLayerNorm node failed.");

    float32_t epsilon = kDefaultEpsilon;
    OP_LOGW_IF(add_ln_node.GetAttr(AscendString("epsilon"), epsilon) != GRAPH_SUCCESS, kPassName.c_str(),
               "Get epsilon attr failed, use default.");
    bool additional_output = false;
    (void)add_ln_node.GetAttr(AscendString("additional_output"), additional_output);

    std::vector<SubgraphInput> subgraph_inputs;
    match_result->ToSubgraphBoundary()->GetAllInputs(subgraph_inputs);
    if (subgraph_inputs.size() < 4) {
        OPS_LOG_E(kPassName.c_str(), "Subgraph inputs are fewer than expected.");
        return nullptr;
    }

    auto graph_builder = es::EsGraphBuilder("replacement");
    auto inputs = CreateReplacementInputs(graph_builder, subgraph_inputs);
    if (inputs.size() != subgraph_inputs.size()) {
        return nullptr;
    }

    es::InplaceAddLayerNormOutput out;
    if (inputs.size() >= 5) {
        out = es::InplaceAddLayerNorm(inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], epsilon,
                                      additional_output);
    } else {
        out = es::InplaceAddLayerNorm(inputs[0], inputs[1], inputs[2], inputs[3], nullptr, epsilon, additional_output);
    }

    std::vector<es::EsTensorHolder> outputs = {out.ref_x1, out.mean, out.rstd, out.ref_x2};
    auto graph = graph_builder.BuildAndReset(outputs);
    if (InferShape(graph, subgraph_inputs) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Infershape for replacement failed.");
        return nullptr;
    }
    return graph;
}

REG_FUSION_PASS(ZInplaceAddLayerNormFusionPass).Stage(GetStageByRuntime());
} // namespace ops

#endif // GE_COMPILER_VERSION_NUM >= 90100000
