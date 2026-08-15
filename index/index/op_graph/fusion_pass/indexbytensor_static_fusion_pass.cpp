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
 * \file indexbytensor_static_fusion_pass.cpp
 * \brief indexbytensor_static_fusion_pass
 * static: IndexByTensor => Index;
 * dynamic: skip, do nothing;
 *
 * 使用 FusionBasePass + 手动构建 SubgraphBoundary 方式处理动态输入数量。
 * 参考 example: 2_move_relu_before_concat_pass
 */

#include <vector>
#include <string>
#include <algorithm>
#include <cstdint>
#include <limits>

#include "es_nn_ops.h"
#include "platform/platform_info.h"
#include "ge/ge_utils.h"
#include "ge/compliant_node_builder.h"
#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "ge/fusion/graph_rewriter.h"
#include "ge/ge_utils.h"
#include "ge/fusion/pass/decompose_pass.h"
#include "common/inc/error_util.h"
#include "indexbytensor_static_fusion_pass.h"
#include "version/ge-compiler_version.h"

using namespace ge;
using namespace ge::fusion;
using namespace fe;

namespace ops {

static const std::string kPassName = "IndexByTensorStaticFusionPass";
static const size_t kMinInputSize = 2; // IndexByTensor 至少需要 x + 1个indices
static constexpr uint64_t kMaxIndexKernelElements = std::numeric_limits<uint32_t>::max();

static bool IsDynamicShape(const std::vector<int64_t>& dims)
{
    return std::any_of(dims.begin(), dims.end(), [](int64_t d) { return d < 0; });
}

// This pass may only route inputs into the already-released Index kernel; it
// must not patch or extend that kernel's support surface.  Empty tensors and
// element counts beyond uint32 stay on IndexByTensor's existing fallback.
static bool IsSafeStaticKernelShape(const std::vector<int64_t>& dims)
{
    uint64_t elementCount = 1;
    for (const int64_t dim : dims) {
        if (dim <= 0 || elementCount > kMaxIndexKernelElements / static_cast<uint64_t>(dim)) {
            return false;
        }
        elementCount *= static_cast<uint64_t>(dim);
    }
    return true;
}

// The reused Index kernel consumes every index tensor with one shared linear
// offset and therefore requires identical index shapes.  IndexByTensor itself
// supports broadcastable index shapes; those cases must stay on the existing
// aclnnIndex fallback path, which materializes the broadcasts before Index.
static bool HasUniformStaticIndicesShape(const GNode& node)
{
    TensorDesc firstIndexDesc;
    if (node.GetInputDesc(1, firstIndexDesc) != GRAPH_SUCCESS) {
        OPS_LOG_D(kPassName.c_str(), "Failed to get the first indices desc.");
        return false;
    }
    const auto firstIndexDims = firstIndexDesc.GetShape().GetDims();
    if (IsDynamicShape(firstIndexDims) || !IsSafeStaticKernelShape(firstIndexDims)) {
        OPS_LOG_D(kPassName.c_str(), "Skip because an indices shape is dynamic, empty, or overlength.");
        return false;
    }

    for (size_t i = 2; i < node.GetInputsSize(); ++i) {
        TensorDesc indexDesc;
        if (node.GetInputDesc(static_cast<uint32_t>(i), indexDesc) != GRAPH_SUCCESS) {
            OPS_LOG_D(kPassName.c_str(), "Failed to get indices desc %zu.", i - 1);
            return false;
        }
        const auto indexDims = indexDesc.GetShape().GetDims();
        if (IsDynamicShape(indexDims) || !IsSafeStaticKernelShape(indexDims) || indexDims != firstIndexDims) {
            OPS_LOG_D(kPassName.c_str(),
                      "Skip because Index does not support dynamic, empty, overlength, or broadcasted indices shapes.");
            return false;
        }
    }
    return true;
}

// The released continuous Index path uses the product beginning at the first
// indexed axis as a sentinel for whether leading retained axes exist.  When
// that product is one, lowering a leading-retained-axis case would lose the
// outer loop.  Keep this already-supported public shape on fallback instead
// of changing the existing Index implementation.
static bool HasUnsafeUnitFormerStride(const std::vector<int64_t>& xDims, const std::vector<int64_t>& indicesMask)
{
    std::vector<size_t> indexedAxes;
    for (size_t axis = 0; axis < indicesMask.size(); ++axis) {
        if (indicesMask[axis] == 1) {
            indexedAxes.push_back(axis);
        }
    }
    if (indexedAxes.empty() || indexedAxes.front() == 0) {
        return false;
    }
    const bool contiguous = indexedAxes.back() - indexedAxes.front() + 1 == indexedAxes.size();
    if (!contiguous) {
        return false;
    }
    uint64_t formerNonIndexStride = 1;
    for (size_t axis = indexedAxes.front(); axis < xDims.size(); ++axis) {
        formerNonIndexStride *= static_cast<uint64_t>(xDims[axis]);
    }
    return formerNonIndexStride == 1;
}

// Index 只在 Ascend950 注册 AICore 实现，因此该改写只允许在 Ascend950 生效，
// 其余平台保持 IndexByTensor 原有的处理链路不变
static bool IsPlatformSupported()
{
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    OP_LOGE_IF(PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS,
               false, kPassName.c_str(), "Get platform_info failed.");
    const std::string soc = platformInfo.str_info.short_soc_version;
    OPS_LOG_D(kPassName.c_str(), "Platform short soc: %s", soc.c_str());
    if (soc != "Ascend950") {
        OPS_LOG_D(kPassName.c_str(), "Platform is not supported, only work on Ascend950.");
        return false;
    }
    return true;
}

// Index 的 ops-info 只登记 ND（x / indexed_sizes / indexed_strides / indices / y 全部为 ND），
// 而 aclnnIndex 侧只拒绝私有格式、放行其余公开格式。改写会把原节点的 format 原样带进替换图，
// 因此非 ND 必须留给既有 fallback，不能下沉到 Index。
static bool CheckNdFormats(const GNode& node)
{
    TensorDesc xDesc;
    TensorDesc yDesc;
    if (node.GetInputDesc(0, xDesc) != GRAPH_SUCCESS || node.GetOutputDesc(0, yDesc) != GRAPH_SUCCESS) {
        OPS_LOG_D(kPassName.c_str(), "Failed to get x or y desc for format check.");
        return false;
    }
    if (xDesc.GetFormat() != FORMAT_ND || yDesc.GetFormat() != FORMAT_ND) {
        OPS_LOG_D(kPassName.c_str(), "Skip because x or y is not ND, which the reused Index only registers.");
        return false;
    }

    for (size_t i = 1; i < node.GetInputsSize(); ++i) {
        TensorDesc indexDesc;
        if (node.GetInputDesc(static_cast<uint32_t>(i), indexDesc) != GRAPH_SUCCESS) {
            OPS_LOG_D(kPassName.c_str(), "Failed to get indices desc %zu for format check.", i - 1);
            return false;
        }
        if (indexDesc.GetFormat() != FORMAT_ND) {
            OPS_LOG_D(kPassName.c_str(), "Skip because indices %zu is not ND.", i - 1);
            return false;
        }
    }
    return true;
}

// x 与 y 必须是非空、非动态、且元素数不超过既有 Index 内核上限的静态 shape。
// 出参 xDims / yDims 供后续 mask 与 stride 判定复用，避免重复取描述。
static bool CheckStaticShapes(const GNode& node, std::vector<int64_t>& xDims, std::vector<int64_t>& yDims)
{
    TensorDesc xDesc;
    if (node.GetInputDesc(0, xDesc) != GRAPH_SUCCESS) {
        OPS_LOG_D(kPassName.c_str(), "Failed to get input x desc.");
        return false;
    }
    xDims = xDesc.GetShape().GetDims();
    if (IsDynamicShape(xDims)) {
        OPS_LOG_D(kPassName.c_str(), "Skip because of dynamic input shape.");
        return false;
    }

    TensorDesc yDesc;
    if (node.GetOutputDesc(0, yDesc) != GRAPH_SUCCESS) {
        OPS_LOG_D(kPassName.c_str(), "Failed to get output y desc.");
        return false;
    }
    yDims = yDesc.GetShape().GetDims();
    if (IsDynamicShape(yDims)) {
        OPS_LOG_D(kPassName.c_str(), "Skip because of dynamic output shape.");
        return false;
    }

    if (!IsSafeStaticKernelShape(xDims) || !IsSafeStaticKernelShape(yDims)) {
        OPS_LOG_D(kPassName.c_str(), "Skip because x or y is empty or exceeds the reused Index kernel limit.");
        return false;
    }
    return true;
}

// indices_mask 被原样透传给 Index 的 indexed_sizes，二者语义一致：逐维标记 x 的该维是否被索引。
// 下面三项不满足时保持 IndexByTensor 不变，由既有 ACLNN fallback 处理，此处不放宽也不收窄语义。
static bool CheckIndicesMask(const GNode& node, const std::vector<int64_t>& xDims,
                             const std::vector<int64_t>& indicesMask)
{
    if (indicesMask.size() > xDims.size()) {
        OPS_LOG_D(kPassName.c_str(), "Skip because indices_mask length %zu is greater than the rank of x %zu.",
                  indicesMask.size(), xDims.size());
        return false;
    }

    if (std::any_of(indicesMask.begin(), indicesMask.end(), [](int64_t m) { return m != 0 && m != 1; })) {
        OPS_LOG_D(kPassName.c_str(), "Skip because indices_mask contains a value other than 0 or 1.");
        return false;
    }

    auto maskOneNum = static_cast<size_t>(std::count(indicesMask.begin(), indicesMask.end(), 1));
    size_t indicesCount = node.GetInputsSize() - 1;
    if (maskOneNum != indicesCount) {
        OPS_LOG_D(kPassName.c_str(),
                  "Skip because the number of ones in indices_mask %zu does not match the number "
                  "of indices %zu.",
                  maskOneNum, indicesCount);
        return false;
    }
    return true;
}

// 判断节点是否为 IndexByTensor 且满足替换条件
static bool MeetRequirements(const GNode& node)
{
    OPS_LOG_D(kPassName.c_str(), "Enter MeetRequirements for IndexByTensorStaticFusionPass");

    AscendString nodeType;
    if (node.GetType(nodeType) != GRAPH_SUCCESS) {
        OPS_LOG_D(kPassName.c_str(), "Failed to get node type.");
        return false;
    }
    if (nodeType != "IndexByTensor") {
        return false;
    }

    // 先卡输入/输出个数，后面按下标取描述才是安全的
    if (node.GetInputsSize() < kMinInputSize) {
        OPS_LOG_D(kPassName.c_str(), "IndexByTensor should have at least %zu inputs, got %zu.", kMinInputSize,
                  node.GetInputsSize());
        return false;
    }

    if (node.GetOutputsSize() != 1) {
        OPS_LOG_D(kPassName.c_str(), "IndexByTensor should have exactly 1 output, got %zu.", node.GetOutputsSize());
        return false;
    }

    if (!CheckNdFormats(node)) {
        return false;
    }

    std::vector<int64_t> xDims;
    std::vector<int64_t> yDims;
    if (!CheckStaticShapes(node, xDims, yDims)) {
        return false;
    }

    std::vector<int64_t> indicesMask;
    if (node.GetAttr("indices_mask", indicesMask) != GRAPH_SUCCESS) {
        OPS_LOG_D(kPassName.c_str(), "Failed to get indices_mask attribute.");
        return false;
    }
    if (!CheckIndicesMask(node, xDims, indicesMask)) {
        return false;
    }

    if (HasUnsafeUnitFormerStride(xDims, indicesMask)) {
        OPS_LOG_D(kPassName.c_str(), "Skip the unit former-stride shape unsupported by the reused Index kernel.");
        return false;
    }

    if (!HasUniformStaticIndicesShape(node)) {
        return false;
    }

    return true;
}

// 设置单个 producer 的输出描述
static void SetProducerOutputDesc(GNode* producer, const DataType& dtype, const Shape& shape, const Format& format)
{
    if (producer == nullptr) {
        return;
    }
    TensorDesc desc;
    if (producer->GetOutputDesc(0, desc) != GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Failed to get producer output desc, skip updating it.");
        return;
    }
    desc.SetDataType(dtype);
    desc.SetShape(shape);
    desc.SetFormat(format);
    desc.SetOriginShape(shape);
    desc.SetOriginFormat(format);
    producer->UpdateOutputDesc(0, desc);
}

// 收集所有 indices 输入的描述信息
struct IndicesDescInfo {
    std::vector<Shape> shapes;
    std::vector<DataType> dtypes;
    std::vector<Format> formats;
};

// 构建替换图所需的全部输入描述
struct ReplacementDescs {
    Shape xShape;
    DataType xDtype = DT_UNDEFINED;
    Format xFormat = FORMAT_ND;
    IndicesDescInfo indices;
};

// 任一描述取不到都必须失败返回：默认构造的 TensorDesc 会让替换图带着错误的 shape/dtype 建出来，
// 比直接放弃改写更危险。
static bool CollectReplacementDescs(const GNode& node, size_t indicesCount, ReplacementDescs& descs)
{
    TensorDesc xDesc;
    if (node.GetInputDesc(0, xDesc) != GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Failed to get input x desc in Replacement.");
        return false;
    }
    descs.xShape = xDesc.GetShape();
    descs.xDtype = xDesc.GetDataType();
    descs.xFormat = xDesc.GetFormat();

    descs.indices.shapes.resize(indicesCount);
    descs.indices.dtypes.resize(indicesCount);
    descs.indices.formats.resize(indicesCount);
    for (size_t i = 0; i < indicesCount; i++) {
        TensorDesc idxDesc;
        if (node.GetInputDesc(static_cast<uint32_t>(1 + i), idxDesc) != GRAPH_SUCCESS) {
            OPS_LOG_E(kPassName.c_str(), "Failed to get indices desc %zu in Replacement.", i);
            return false;
        }
        descs.indices.shapes[i] = idxDesc.GetShape();
        descs.indices.dtypes[i] = idxDesc.GetDataType();
        descs.indices.formats[i] = idxDesc.GetFormat();
    }
    return true;
}

// EsGraphBuilder 建出的 Data 节点默认描述不带原图的 dtype/format，逐个回填
static void ApplyProducerDescs(es::EsTensorHolder& rX, std::vector<es::EsTensorHolder>& rIndices,
                               const ReplacementDescs& descs)
{
    SetProducerOutputDesc(rX.GetProducer(), descs.xDtype, descs.xShape, descs.xFormat);
    for (size_t i = 0; i < rIndices.size(); i++) {
        SetProducerOutputDesc(rIndices[i].GetProducer(), descs.indices.dtypes[i], descs.indices.shapes[i],
                              descs.indices.formats[i]);
    }
}

// 用原节点的输入 shape 对替换图做一次 InferShape，确保下沉后的 Index 输出描述正确
static bool InferReplacementShapes(Graph& replaceGraph, const ReplacementDescs& descs)
{
    std::vector<Shape> allInputShapes = {descs.xShape};
    allInputShapes.insert(allInputShapes.end(), descs.indices.shapes.begin(), descs.indices.shapes.end());
    if (GeUtils::InferShape(replaceGraph, allInputShapes) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "InferShape for replacement failed.");
        return false;
    }
    return true;
}

// 构建替换子图: IndexByTensor -> Index
static GraphUniqPtr Replacement(const GNode& matchedNode)
{
    OPS_LOG_D(kPassName.c_str(), "Enter Replacement for IndexByTensorStaticFusionPass");

    if (matchedNode.GetInputsSize() == 0) {
        OPS_LOG_E(kPassName.c_str(), "GetInputsSize is 0, invalid for IndexByTensor.");
        return nullptr;
    }

    size_t indicesCount = matchedNode.GetInputsSize() - 1;
    ReplacementDescs descs;
    if (!CollectReplacementDescs(matchedNode, indicesCount, descs)) {
        return nullptr;
    }

    std::vector<int64_t> indicesMask;
    if (matchedNode.GetAttr("indices_mask", indicesMask) != GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Failed to get indices_mask attribute in Replacement.");
        return nullptr;
    }

    // indexed_strides 填输出 y 的 shape，与 aclnnIndex 构造 Index 输入的方式保持一致
    TensorDesc yDesc;
    if (matchedNode.GetOutputDesc(0, yDesc) != GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Failed to get output y desc in Replacement.");
        return nullptr;
    }

    auto replaceGraphBuilder = es::EsGraphBuilder("replacement");
    auto rX = replaceGraphBuilder.CreateInput(0, "x", descs.xDtype, descs.xFormat, descs.xShape.GetDims());

    std::vector<es::EsTensorHolder> rIndices;
    for (size_t i = 0; i < indicesCount; i++) {
        std::string idxName = "indices" + std::to_string(i);
        auto rIdx = replaceGraphBuilder.CreateInput(static_cast<int64_t>(i + 1), idxName.c_str(),
                                                    descs.indices.dtypes[i], descs.indices.formats[i],
                                                    descs.indices.shapes[i].GetDims());
        rIndices.push_back(rIdx);
    }

    // indexed_sizes 与 indices_mask 语义一致：逐维标记 x 的该维是否被索引
    auto rIndexedSizes = replaceGraphBuilder.CreateVector(indicesMask);
    auto rIndexedStrides = replaceGraphBuilder.CreateVector(yDesc.GetShape().GetDims());
    auto indexOutput = es::Index(rX, rIndexedSizes, rIndexedStrides, rIndices);

    ApplyProducerDescs(rX, rIndices, descs);

    GraphUniqPtr replaceGraph = replaceGraphBuilder.BuildAndReset({indexOutput});
    if (replaceGraph == nullptr) {
        OPS_LOG_E(kPassName.c_str(), "Failed to build replacement graph.");
        return nullptr;
    }

    if (!InferReplacementShapes(*replaceGraph, descs)) {
        return nullptr;
    }

    return replaceGraph;
}

// 构造被替换的子图边界（手动处理动态输入数量）
static std::unique_ptr<SubgraphBoundary> ConstructSubgraphBoundary(const GNode& node)
{
    auto inputSize = node.GetInputsSize();
    std::unique_ptr<SubgraphBoundary> boundary = std::make_unique<SubgraphBoundary>();

    // 动态添加所有输入到 boundary
    for (size_t inputIdx = 0; inputIdx < inputSize; ++inputIdx) {
        SubgraphInput subgraphInput;
        subgraphInput.AddInput({node, static_cast<int64_t>(inputIdx)});
        if (boundary->AddInput(static_cast<int64_t>(inputIdx), std::move(subgraphInput)) != SUCCESS) {
            OPS_LOG_E(kPassName.c_str(), "Failed to add input %zu to boundary.", inputIdx);
            return nullptr;
        }
    }

    // IndexByTensor 单输出
    SubgraphOutput subgraphOutput({node, 0});
    if (boundary->AddOutput(0, std::move(subgraphOutput)) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Failed to add output to boundary.");
        return nullptr;
    }

    return boundary;
}

// 对单个 IndexByTensor 节点执行替换
static bool ReplaceIndexByTensor(const GNode& node, CustomPassContext& passContext)
{
    auto replacement = Replacement(node);
    if (replacement == nullptr) {
        OPS_LOG_E(kPassName.c_str(), "Failed to create replacement graph.");
        return false;
    }

    auto boundary = ConstructSubgraphBoundary(node);
    if (boundary == nullptr) {
        OPS_LOG_E(kPassName.c_str(), "Failed to construct subgraph boundary.");
        return false;
    }

#if GE_COMPILER_VERSION_NUM >= 90200000
    if (SubgraphRewriter::Replace(*boundary, *replacement, passContext) != SUCCESS) {
#else
    if (SubgraphRewriter::Replace(*boundary, *replacement) != SUCCESS) {
#endif
        OPS_LOG_E(kPassName.c_str(), "SubgraphRewriter::Replace failed.");
        return false;
    }

    OPS_LOG_D(kPassName.c_str(), "IndexByTensorStaticFusionPass replacement succeeded.");
    return true;
}

// 查找图中所有满足条件的 IndexByTensor 节点
static bool FindIndexByTensorNodes(const GraphPtr& graph, std::vector<GNode>& matchedNodes)
{
    for (auto& node : graph->GetDirectNode()) {
        AscendString nodeType;
        if (node.GetType(nodeType) != GRAPH_SUCCESS) {
            OPS_LOG_D(kPassName.c_str(), "GetType failed during node traversal.");
            continue;
        }
        if (nodeType == "IndexByTensor" && MeetRequirements(node)) {
            matchedNodes.emplace_back(node);
        }
    }
    return true;
}

Status IndexByTensorStaticFusionPass::Run(GraphPtr& graph, CustomPassContext& passContext)
{
    OPS_LOG_D(kPassName.c_str(), "Enter IndexByTensorStaticFusionPass::Run");

    if (!IsPlatformSupported()) {
        return GRAPH_NOT_CHANGED;
    }

    // 显式登记 pass name，供 Replace 内部的 GraphFuseInspectorUtils::ReportFuse 上报融合结果。
    // 与同仓惯例一致（matmul_biasadd_fusion_pass.cpp、quant_batch_matmul_v3_transpose_fusion_pass.cpp
    // 亦在平台门控之后、遍历之前设置）。
    passContext.SetPassName(kPassName.c_str());

    // 遍历节点获取符合条件的 IndexByTensor 节点。这一步只读，不改图。
    std::vector<GNode> matchedNodes;
    if (!FindIndexByTensorNodes(graph, matchedNodes)) {
        OPS_LOG_E(kPassName.c_str(), "FindIndexByTensorNodes failed.");
        return FAILED;
    }

    if (matchedNodes.empty()) {
        OPS_LOG_D(kPassName.c_str(), "No IndexByTensor nodes found.");
        return GRAPH_NOT_CHANGED;
    }

    // 备份原图用于回退。整图深拷贝有成本，放在确认存在待改写节点之后再做，
    // 避免不含 IndexByTensor 的图（绝大多数）也付一次全图拷贝。
    Graph originGraph = *graph;

    // 遍历每个符合条件的节点进行替换
    for (auto& node : matchedNodes) {
        if (!ReplaceIndexByTensor(node, passContext)) {
            OPS_LOG_E(kPassName.c_str(), "ReplaceIndexByTensor failed.");
            *graph = originGraph;
            return FAILED;
        }
    }

    return SUCCESS;
}

REG_FUSION_PASS(IndexByTensorStaticFusionPass).Stage(CustomPassStage::kCompatibleInherited);

} // namespace ops
