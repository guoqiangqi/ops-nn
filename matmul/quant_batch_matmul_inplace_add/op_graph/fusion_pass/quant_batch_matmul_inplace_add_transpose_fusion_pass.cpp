/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "quant_batch_matmul_inplace_add_transpose_fusion_pass.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <set>
#include "acl/acl_rt.h"
#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "platform/platform_info.h"
#include "version/ge-compiler_version.h"

namespace ops {
namespace {
using namespace ge;
constexpr char PASS_NAME[] = "QuantBatchMatmulInplaceAddTransposeFusionPass";
constexpr char OP_TYPE[] = "QuantBatchMatmulInplaceAdd";
constexpr int64_t X1_SCALE = 4;
constexpr int64_t X2_SCALE = 2;
constexpr int64_t Y_REF = 3;
constexpr int64_t MX_PACK = 64;
constexpr int64_t MX_GROUP = 32;
constexpr int32_t TARGET_VERSION = 90100000;

bool IsTargetVersion()
{
    int32_t version = 0;
    char component[] = "ge-compiler";
    return aclsysGetVersionNum(component, &version) == 0 && version >= TARGET_VERSION;
}

struct InputPlan {
    int64_t port = 0;
    GNodePtr transform;
    std::string transformName;
    GNodePtr bitcast;
    GNodePtr source;
    int64_t sourcePort = 0;
    TensorDesc sourceDesc;
    TensorDesc resultDesc;
};

bool IsType(const GNodePtr& node, const char* type)
{
    AscendString actual;
    return node && node->GetType(actual) == GRAPH_SUCCESS && actual == type;
}

bool IsFp8(DataType type) { return type == DT_FLOAT8_E4M3FN || type == DT_FLOAT8_E5M2; }

bool IsByte(DataType type)
{
    return IsFp8(type) || type == DT_HIFLOAT8 || type == DT_FLOAT8_E8M0 || type == DT_INT8 || type == DT_UINT8;
}

bool IsStaticNd(const TensorDesc& desc, size_t rank)
{
    const auto dims = desc.GetShape().GetDims();
    return desc.GetFormat() == FORMAT_ND && desc.GetOriginFormat() == FORMAT_ND && dims.size() == rank &&
           desc.GetOriginShape().GetDims() == dims &&
           std::all_of(dims.begin(), dims.end(), [](int64_t dim) { return dim > 0; });
}

bool SameDesc(const TensorDesc& a, const TensorDesc& b)
{
    return a.GetDataType() == b.GetDataType() && a.GetFormat() == b.GetFormat() &&
           a.GetShape().GetDims() == b.GetShape().GetDims() &&
           a.GetOriginShape().GetDims() == b.GetOriginShape().GetDims();
}

bool NoControlEdges(const GNode& node) { return node.GetInControlNodes().empty() && node.GetOutControlNodes().empty(); }

bool ReadConstantVector(const GNodePtr& node, std::vector<int64_t>& values, size_t rank)
{
    Tensor value;
    if (node->GetInputConstData(1, value) != GRAPH_SUCCESS || value.GetData() == nullptr ||
        value.GetTensorDesc().GetShape().GetDims() != std::vector<int64_t>{static_cast<int64_t>(rank)}) {
        return false;
    }
    const auto type = value.GetTensorDesc().GetDataType();
    const size_t width = type == DT_INT32 ? sizeof(int32_t) : sizeof(int64_t);
    if ((type != DT_INT32 && type != DT_INT64) || value.GetSize() != rank * width) {
        return false;
    }
    for (size_t i = 0; i < rank; ++i) {
        int64_t item = 0;
        if (type == DT_INT32) {
            int32_t narrow = 0;
            std::memcpy(&narrow, value.GetData() + i * width, width);
            item = narrow;
        } else {
            std::memcpy(&item, value.GetData() + i * width, width);
        }
        values.push_back(item);
    }
    return true;
}

bool ReadPerm(const GNodePtr& node, size_t rank)
{
    std::vector<int64_t> perm;
    if (IsType(node, "TransposeD")) {
        if (node->GetAttr("perm", perm) != GRAPH_SUCCESS) {
            return false;
        }
    } else if (!ReadConstantVector(node, perm, rank)) {
        return false;
    }
    return perm == (rank == 2 ? std::vector<int64_t>{1, 0} : std::vector<int64_t>{1, 0, 2});
}

// A Bitcast stays in the graph. Only byte-to-byte, shape-preserving casts commute with this transpose.
bool PrepareBitcast(const GNode& target, InputPlan& plan)
{
    auto peer = target.GetInDataNodesAndPortIndexs(plan.port);
    if (!peer.first || peer.second != 0) {
        return false;
    }
    plan.transform = peer.first;
    if (!IsType(peer.first, "Bitcast")) {
        return true;
    }
    plan.bitcast = peer.first;
    TensorDesc input;
    TensorDesc output;
    if (!NoControlEdges(*plan.bitcast) || plan.bitcast->GetOutputsSize() != 1 ||
        plan.bitcast->GetOutDataNodesAndPortIndexs(0).size() != 1 ||
        plan.bitcast->GetInputDesc(0, input) != GRAPH_SUCCESS ||
        plan.bitcast->GetOutputDesc(0, output) != GRAPH_SUCCESS || !IsByte(input.GetDataType()) ||
        !IsByte(output.GetDataType()) || input.GetShape().GetDims() != output.GetShape().GetDims() ||
        input.GetOriginShape().GetDims() != output.GetOriginShape().GetDims() || !SameDesc(output, plan.resultDesc)) {
        return false;
    }
    peer = plan.bitcast->GetInDataNodesAndPortIndexs(0);
    if (!peer.first || peer.second != 0) {
        return false;
    }
    TensorDesc transformOutput;
    if (peer.first->GetOutputDesc(0, transformOutput) != GRAPH_SUCCESS || !SameDesc(transformOutput, input)) {
        return false;
    }
    plan.transform = peer.first;
    return true;
}

bool PrepareInput(const GNode& target, int64_t port, bool scale, InputPlan& plan)
{
    plan.port = port;
    const size_t rank = scale ? 3 : 2;
    if (target.GetInputDesc(port, plan.resultDesc) != GRAPH_SUCCESS || !IsStaticNd(plan.resultDesc, rank) ||
        !PrepareBitcast(target, plan)) {
        return false;
    }
    const bool reshape = scale && IsType(plan.transform, "Reshape");
    AscendString transformName;
    if ((!reshape && !IsType(plan.transform, "Transpose") && !IsType(plan.transform, "TransposeD")) ||
        !NoControlEdges(*plan.transform) || plan.transform->GetOutputsSize() != 1) {
        return false;
    }
    if (plan.transform->GetName(transformName) != GRAPH_SUCCESS) {
        return false;
    }
    plan.transformName = transformName.GetString();
    auto source = plan.transform->GetInDataNodesAndPortIndexs(0);
    plan.source = source.first;
    plan.sourcePort = source.second;
    TensorDesc input;
    TensorDesc output;
    if (!plan.source || plan.source->GetOutputDesc(plan.sourcePort, plan.sourceDesc) != GRAPH_SUCCESS ||
        plan.transform->GetInputDesc(0, input) != GRAPH_SUCCESS || !SameDesc(input, plan.sourceDesc) ||
        plan.transform->GetOutputDesc(0, output) != GRAPH_SUCCESS || !IsStaticNd(input, rank) ||
        !IsStaticNd(output, rank) || input.GetDataType() != output.GetDataType() ||
        (!plan.bitcast && !SameDesc(output, plan.resultDesc))) {
        return false;
    }
    auto expected = input.GetShape().GetDims();
    std::swap(expected[0], expected[1]);
    if (output.GetShape().GetDims() != expected || (scale && expected[2] != 2)) {
        return false;
    }
    if (reshape ? (expected[0] != 1 && expected[1] != 1) : !ReadPerm(plan.transform, rank)) {
        return false;
    }
    if (reshape) {
        std::vector<int64_t> targetShape;
        if (!ReadConstantVector(plan.transform, targetShape, rank) || targetShape != expected) {
            return false;
        }
    }
    const auto resultType = plan.resultDesc.GetDataType();
    plan.resultDesc = plan.sourceDesc;
    plan.resultDesc.SetDataType(resultType);
    return true;
}

bool CheckGroup(const GNode& node, bool mx, int64_t k)
{
    int64_t group = 0;
    (void)node.GetAttr("group_size", group);
    if (!mx) {
        return group == 0;
    }
    // Zero M/N groups are inferred as one from the already validated scale shapes.
    const uint64_t bits = static_cast<uint64_t>(group);
    const auto gm = (bits >> 32) & 0xffff;
    const auto gn = (bits >> 16) & 0xffff;
    const auto gk = bits & 0xffff;
    return (bits >> 48) == 0 && gm <= 1 && gn <= 1 && (gk == MX_GROUP || (gk == 0 && k % MX_PACK == 0));
}

bool PrepareFusion(const GNode& node, std::vector<InputPlan>& plans)
{
    std::array<TensorDesc, 5> desc;
    for (size_t i = 0; i < desc.size(); ++i) {
        auto peer = node.GetInDataNodesAndPortIndexs(i);
        TensorDesc source;
        if (!peer.first || node.GetInputDesc(i, desc[i]) != GRAPH_SUCCESS ||
            peer.first->GetOutputDesc(peer.second, source) != GRAPH_SUCCESS || !SameDesc(source, desc[i])) {
            return false;
        }
    }
    const bool mx = IsFp8(desc[0].GetDataType()) && IsFp8(desc[1].GetDataType());
    if (!mx && (desc[0].GetDataType() != DT_HIFLOAT8 || desc[1].GetDataType() != DT_HIFLOAT8)) {
        return false;
    }
    if (!IsStaticNd(desc[0], 2) || !IsStaticNd(desc[1], 2) || !IsStaticNd(desc[Y_REF], 2) ||
        desc[Y_REF].GetDataType() != DT_FLOAT) {
        return false;
    }
    TensorDesc output;
    if (node.GetOutputDesc(0, output) != GRAPH_SUCCESS || !SameDesc(desc[Y_REF], output)) {
        return false;
    }
    bool transA = false;
    bool transB = false;
    (void)node.GetAttr("transpose_x1", transA);
    (void)node.GetAttr("transpose_x2", transB);
    // Fold exactly the sides needed to reach the existing (true, false) kernel contract.
    const std::array<bool, 2> fold = {!transA, transB};
    if (!fold[0] && !fold[1]) {
        return false;
    }
    for (size_t side = 0; side < fold.size(); ++side) {
        if (!fold[side]) {
            continue;
        }
        InputPlan data;
        if (!PrepareInput(node, side, false, data)) {
            return false;
        }
        desc[side] = data.resultDesc;
        plans.push_back(data);
        if (mx) {
            InputPlan scale;
            const auto port = side == 0 ? X1_SCALE : X2_SCALE;
            if (!PrepareInput(node, port, true, scale)) {
                return false;
            }
            desc[port] = scale.resultDesc;
            plans.push_back(scale);
        }
    }
    const auto k = desc[0].GetShape().GetDim(0);
    const auto m = desc[0].GetShape().GetDim(1);
    const auto n = desc[1].GetShape().GetDim(1);
    if (desc[1].GetShape().GetDim(0) != k || desc[Y_REF].GetShape().GetDims() != std::vector<int64_t>{m, n} ||
        !CheckGroup(node, mx, k)) {
        return false;
    }
    for (const auto port : {X1_SCALE, X2_SCALE}) {
        const auto dim = port == X1_SCALE ? m : n;
        const std::vector<int64_t> expected = mx ? std::vector<int64_t>{k / MX_PACK + (k % MX_PACK != 0), dim, 2} :
                                                   std::vector<int64_t>{1};
        if (!IsStaticNd(desc[port], mx ? 3 : 1) || desc[port].GetShape().GetDims() != expected ||
            desc[port].GetDataType() != (mx ? DT_FLOAT8_E8M0 : DT_FLOAT)) {
            return false;
        }
    }
    return true;
}

std::vector<GNode> FusionNodes(const GNode& node, const std::vector<InputPlan>& plans, bool before)
{
    std::vector<GNode> result = {node};
    std::set<std::string> names;
    for (const auto& plan : plans) {
        for (const auto& candidate : {before ? plan.transform : nullptr, plan.bitcast}) {
            if (!candidate) {
                continue;
            }
            AscendString name;
            if (candidate->GetName(name) == GRAPH_SUCCESS && names.insert(name.GetString()).second) {
                result.push_back(*candidate);
            }
        }
    }
    return result;
}

Status Commit(const GraphPtr& graph, GNode& node, const std::vector<InputPlan>& plans, CustomPassContext& context)
{
    const auto before = FusionNodes(node, plans, true);
    for (const auto& plan : plans) {
        auto& destination = plan.bitcast ? *plan.bitcast : node;
        const int64_t port = plan.bitcast ? 0 : plan.port;
        if (graph->RemoveEdge(*plan.transform, 0, destination, port) != GRAPH_SUCCESS ||
            graph->AddDataEdge(*plan.source, plan.sourcePort, destination, port) != GRAPH_SUCCESS ||
            node.UpdateInputDesc(plan.port, plan.resultDesc) != GRAPH_SUCCESS) {
            return GRAPH_FAILED;
        }
        if (plan.bitcast && (plan.bitcast->UpdateInputDesc(0, plan.sourceDesc) != GRAPH_SUCCESS ||
                             plan.bitcast->UpdateOutputDesc(0, plan.resultDesc) != GRAPH_SUCCESS)) {
            return GRAPH_FAILED;
        }
    }
    bool transA = true;
    bool transB = false;
    if (node.SetAttr("transpose_x1", transA) != GRAPH_SUCCESS ||
        node.SetAttr("transpose_x2", transB) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    if (ge::fusion::GraphFuseInspectorUtils::ReportFuse(before, FusionNodes(node, plans, false), context) != SUCCESS) {
        return GRAPH_FAILED;
    }
    // Shared transforms keep their other consumers. Never touch yRef, target outputs or control edges.
    std::set<std::string> removed;
    for (const auto& plan : plans) {
        if (!removed.insert(plan.transformName).second) {
            continue;
        }
        if (!plan.transform->GetOutDataNodesAndPortIndexs(0).empty()) {
            continue;
        }
        for (size_t i = 0; i < plan.transform->GetInputsSize(); ++i) {
            auto peer = plan.transform->GetInDataNodesAndPortIndexs(i);
            if (peer.first && graph->RemoveEdge(*peer.first, peer.second, *plan.transform, i) != GRAPH_SUCCESS) {
                return GRAPH_FAILED;
            }
        }
        if (graph->RemoveNode(*plan.transform) != GRAPH_SUCCESS) {
            return GRAPH_FAILED;
        }
    }
    return SUCCESS;
}

bool SupportedEnvironment()
{
    fe::PlatformInfo platform;
    fe::OptionalInfo optional;
    if (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform, optional) != GRAPH_SUCCESS) {
        return false;
    }
    const auto found = platform.ai_core_intrinsic_dtype_map.find("Intrinsic_data_move_l12bt");
    return found != platform.ai_core_intrinsic_dtype_map.end() &&
           std::find(found->second.begin(), found->second.end(), "bf16") != found->second.end();
}
} // namespace

ge::Status QuantBatchMatmulInplaceAddTransposeFusionPass::Run(ge::GraphPtr& graph, ge::CustomPassContext& context)
{
    if (!IsTargetVersion() || ge::fusion::GraphFuseInspectorUtils::CanFuse == nullptr ||
        ge::fusion::GraphFuseInspectorUtils::ReportFuse == nullptr) {
        return ge::GRAPH_NOT_CHANGED;
    }
    if (!graph || !graph->IsValid() || !SupportedEnvironment()) {
        return ge::GRAPH_NOT_CHANGED;
    }
    std::vector<ge::GNode> targets;
    for (const auto& node : graph->GetDirectNode()) {
        ge::AscendString type;
        if (node.GetType(type) == ge::GRAPH_SUCCESS && type == OP_TYPE) {
            targets.push_back(node);
        }
    }
    context.SetPassName(PASS_NAME);
    bool changed = false;
    for (auto& node : targets) {
        std::vector<InputPlan> plans;
        if (!PrepareFusion(node, plans)) {
            continue;
        }
        ge::AscendString reason;
        if (!ge::fusion::GraphFuseInspectorUtils::CanFuse(FusionNodes(node, plans, true), reason)) {
            continue;
        }
        if (Commit(graph, node, plans, context) != ge::SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        changed = true;
    }
    return changed ? ge::SUCCESS : ge::GRAPH_NOT_CHANGED;
}

#if GE_COMPILER_VERSION_NUM >= 90100000
REG_FUSION_PASS(QuantBatchMatmulInplaceAddTransposeFusionPass)
    .Stage(IsTargetVersion() ? ge::CustomPassStage::kCompatibleInherited : ge::CustomPassStage::kAfterInferShape);
#endif
} // namespace ops
