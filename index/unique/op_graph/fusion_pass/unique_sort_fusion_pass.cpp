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
 * \file unique_sort_fusion_pass.cpp
 * \brief UniqueSortFusionPass (Unique | UniqueWithCounts --> Sort + UniqueConsecutive +
 * AdjacentDifference + Cumsum + ScatterElements)
 *
 *              x                                  x
 *              |                                  |
 *              |                               Sort(axis=0, stable)
 *              |                             /        \
 *           Unique /                 UniqueConsecutive  AdjacentDifference
 *      UniqueWithCounts              (return_counts)         |
 *         |      |     |    ==>        |    |    |         Cumsum(axis=0)
 *         y     idx    cnt             y   (idx)  cnt        |         \
 *                                    (count仅在cnt输出被   ScatterElements
 *                                     下游使用时输出)          |
 *                                                            idx(逆索引)
 *
 * 使用 FusionBasePass + 手动构建 SubgraphBoundary 方式处理多输出替换，
 * 参考 index_put_v2_fusion_pass / indexbytensor_static_fusion_pass。
 */

#include "unique_sort_fusion_pass.h"

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include "common/inc/error_util.h"
#include "common/inc/op_host/npu_arch_util.h"
#include "es_math_ops.h"
#include "es_nn_ops.h"
#include "ge/compliant_node_builder.h"
#include "ge/es_graph_builder.h"
#include "ge/fusion/graph_rewriter.h"
#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "ge/ge_utils.h"
#include "platform/platform_info.h"

using namespace ge;
using namespace ge::fusion;
using namespace fe;

// GE 9.2+ 的 SubgraphRewriter::Replace 新增三参重载（携带 CustomPassContext），
// 低版本 CANN 的 libge_compiler.so 中不存在该符号，编译期按头文件直接调用会产生强引用，
// 导致 so 在旧版本环境加载时因 undefined symbol 失败。
// 这里通过 asm label 对该符号做弱镜像声明，运行时判空：
// 存在则走三参版本，否则回退到新老版本都有的两参版本。
extern ge::Status SubgraphRewriterReplaceWithCtx(
    const ge::fusion::SubgraphBoundary& subgraph, const ge::Graph& replacement,
    ge::CustomPassContext& ctx) __asm__("_ZN2ge6fusion16SubgraphRewriter7ReplaceERKNS0_16SubgraphBoundaryERKNS_"
                                        "5GraphERNS_17CustomPassContextE") __attribute__((weak));

namespace ops {
namespace {

const std::string kPassName = "UniqueSortFusionPass";
const char* kUniqueType = "Unique";
const char* kUniqueWithCountsType = "UniqueWithCounts";
const char* kAdjacentDifferenceType = "AdjacentDifference";
const char* kCumsumType = "Cumsum";

constexpr int32_t kUniqueValIn = 0;
constexpr int32_t kUniqueValOut = 0;
constexpr int32_t kUniqueIdxOut = 1;
constexpr int32_t kUniqueCntOut = 2;

// 与原 pass 一致的 Sort/UniqueConsecutive/ScatterElements 属性
constexpr int64_t kSortAxis = 0;
constexpr bool kSortDescending = false;
constexpr bool kSortStable = true;
constexpr int64_t kUniqueConsecutiveAxis = 1000;
constexpr int64_t kCumsumAxis = 0;
constexpr int64_t kScatterAxis = 0;

static const std::initializer_list<DataType> kXYDtypeSupportList = {
    DT_INT64, DT_INT32, DT_INT16, DT_INT8, DT_UINT64, DT_UINT32, DT_UINT16, DT_UINT8, DT_BF16, DT_FLOAT16, DT_FLOAT};

// 原 pass 平台检查 IsRegBase() = {DAV_3510, DAV_5102}，新框架下对应
// Ascend950 / MC62CM12A（与其他 IsRegBase 迁移 pass 一致）
bool IsRegbasePlatform()
{
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    if (PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS) {
        OPS_LOG_W(kPassName.c_str(), "Get platform_info failed.");
        return false;
    }
    const std::string soc = platformInfo.str_info.short_soc_version;
    const bool isRegbase = (soc == "Ascend950" || soc == "MC62CM12A" || ops::IsDav3510Arch());
    OPS_LOG_D(kPassName.c_str(), "Platform short soc: %s, is_regbase: %d", soc.c_str(), isRegbase);
    return isRegbase;
}

bool IsSupportedInputDtype(DataType dtype)
{
    return std::find(kXYDtypeSupportList.begin(), kXYDtypeSupportList.end(), dtype) != kXYDtypeSupportList.end();
}

bool IsIdxDtype(DataType dtype) { return dtype == DT_INT32 || dtype == DT_INT64; }

// Unique/UniqueWithCounts 的输出是否有下游消费者
bool HasOutConsumer(const GNode& node, int32_t outIndex)
{
    return !node.GetOutDataNodesAndPortIndexs(outIndex).empty();
}

// 迁移自原 pass 的 CheckUniqueNode：仅支持 1 维输入、xy 白名单 dtype，
// idx 输出仅支持 int32/int64（attr out_idx 优先，否则看各输出 desc），并解析 idx 输出 dtype
bool CheckUniqueNode(const GNode& node, DataType& outIdxDtype)
{
    TensorDesc xDesc;
    if (node.GetInputDesc(kUniqueValIn, xDesc) != GRAPH_SUCCESS) {
        OPS_LOG_D(kPassName.c_str(), "Get input x desc failed.");
        return false;
    }
    if (xDesc.GetShape().GetDimNum() != 1) {
        OPS_LOG_D(kPassName.c_str(), "Unique input dim is %zu which is not support.", xDesc.GetShape().GetDimNum());
        return false;
    }
    if (!IsSupportedInputDtype(xDesc.GetDataType())) {
        OPS_LOG_D(kPassName.c_str(), "Unique input dtype is %d which is not support.",
                  static_cast<int32_t>(xDesc.GetDataType()));
        return false;
    }

    DataType outIdx = DT_UNDEFINED;
    if (node.GetAttr("out_idx", outIdx) == GRAPH_SUCCESS) {
        if (!IsIdxDtype(outIdx)) {
            OPS_LOG_D(kPassName.c_str(), "Aicore does not support idxout's type except int64 and int32.");
            return false;
        }
        outIdxDtype = outIdx;
    } else {
        for (size_t i = 1; i < node.GetOutputsSize(); i++) {
            TensorDesc outDesc;
            if (node.GetOutputDesc(static_cast<int32_t>(i), outDesc) != GRAPH_SUCCESS) {
                OPS_LOG_D(kPassName.c_str(), "Get output %zu desc failed.", i);
                return false;
            }
            if (!IsIdxDtype(outDesc.GetDataType())) {
                OPS_LOG_D(kPassName.c_str(), "Aicore does not support idxout's type except int64 and int32.");
                return false;
            }
        }
        TensorDesc idxDesc;
        if (node.GetOutputDesc(kUniqueIdxOut, idxDesc) != GRAPH_SUCCESS) {
            OPS_LOG_D(kPassName.c_str(), "Get output idx desc failed.");
            return false;
        }
        outIdxDtype = idxDesc.GetDataType();
    }
    return true;
}

// 迁移自原 pass 的 IsIdxOut：idx 输出被下游使用时才构建逆索引结构
bool IsIdxOut(const GNode& node) { return HasOutConsumer(node, kUniqueIdxOut); }

// 迁移自原 pass 的 IsCntOut：Unique 无 cnt 输出，UniqueWithCounts 的 cnt 输出被下游使用时才输出 count
bool IsCntOut(const GNode& node)
{
    AscendString nodeType;
    if (node.GetType(nodeType) != GRAPH_SUCCESS) {
        return false;
    }
    if (nodeType == kUniqueType || node.GetOutputsSize() <= static_cast<size_t>(kUniqueCntOut)) {
        return false;
    }
    return HasOutConsumer(node, kUniqueCntOut);
}

// 构建替换子图：Sort --> UniqueConsecutive，以及 idx 使用时的
// Sort --> AdjacentDifference --> Cumsum --> ScatterElements
GraphUniqPtr CreateReplacement(const GNode& node, bool idxOut, bool cntOut, DataType outIdxDtype)
{
    TensorDesc xDesc;
    if (node.GetInputDesc(kUniqueValIn, xDesc) != GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Get input x desc failed.");
        return nullptr;
    }
    TensorDesc yDesc;
    if (node.GetOutputDesc(kUniqueValOut, yDesc) != GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Get output y desc failed.");
        return nullptr;
    }
    TensorDesc idxDesc;
    if (idxOut && node.GetOutputDesc(kUniqueIdxOut, idxDesc) != GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Get output idx desc failed.");
        return nullptr;
    }
    TensorDesc cntDesc;
    if (cntOut && node.GetOutputDesc(kUniqueCntOut, cntDesc) != GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Get output count desc failed.");
        return nullptr;
    }

    auto builder = es::EsGraphBuilder("replacement");
    auto x = builder.CreateInput(0, "x", xDesc.GetDataType(), xDesc.GetFormat(), xDesc.GetShape().GetDims());

    // Sort(x, axis=0, descending=false, stable=true, y2_dtype=outIdxDtype)
    auto sortOut = es::Sort(x, kSortAxis, kSortDescending, kSortStable, outIdxDtype);

    // UniqueConsecutive(sorted values, return_idx=false, return_counts=cntOut, axis=1000, out_idx=outIdxDtype)
    auto uniqueConsOut = es::UniqueConsecutive(sortOut.y1, false, cntOut, kUniqueConsecutiveAxis, outIdxDtype);

    // 原 pass 的 UpdateUniqueConsIdxOut/TransferOutputs 语义：回填原 Unique 的输出 desc
    GNode uniqueConsNode = *uniqueConsOut.y.GetProducer();
    if (uniqueConsNode.UpdateOutputDesc(kUniqueValOut, yDesc) != GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Update UniqueConsecutive output y desc failed.");
        return nullptr;
    }
    if (cntOut && uniqueConsNode.UpdateOutputDesc(kUniqueCntOut, cntDesc) != GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Update UniqueConsecutive output count desc failed.");
        return nullptr;
    }

    // 替换图输出顺序：y、idx(若被使用)、count(若被使用)，与 boundary 输出一一对应
    std::vector<es::EsTensorHolder> outputs;
    outputs.push_back(uniqueConsOut.y);
    if (idxOut) {
        AscendString uniqueNodeName;
        if (node.GetName(uniqueNodeName) != GRAPH_SUCCESS) {
            uniqueNodeName = kPassName.c_str();
        }
        std::string baseName(uniqueNodeName.GetString());
        auto* graph = builder.GetCGraphBuilder()->GetGraph();
        const auto xDims = xDesc.GetShape().GetDims();

        // AdjacentDifference(sorted values, y_dtype=outIdxDtype)，无生成 ES API，使用 CompliantNodeBuilder
        GNode adjDiffNode = es::CompliantNodeBuilder(graph)
                                .OpType(kAdjacentDifferenceType)
                                .Name((baseName + "/AdjacentDifference").c_str())
                                .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                                .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                                .IrDefAttrs({{"y_dtype", es::CompliantNodeBuilder::kEsAttrOptional, "Int",
                                              es::CreateFrom(static_cast<int64_t>(outIdxDtype))}})
                                .InstanceOutputShape("y", xDims)
                                .InstanceOutputDataType("y", outIdxDtype)
                                .InstanceOutputFormat("y", xDesc.GetFormat())
                                .Build();
        if (es::AddEdgeAndUpdatePeerDesc(*graph, *sortOut.y1.GetProducer(), sortOut.y1.GetProducerOutIndex(),
                                         adjDiffNode, 0) != GRAPH_SUCCESS) {
            OPS_LOG_E(kPassName.c_str(), "AddEdge for AdjacentDifference input x failed.");
            return nullptr;
        }

        // Cumsum(adj diff, axis=0)，axis 为 int64 常量，无生成 ES API，使用 CompliantNodeBuilder
        GNode cumsumNode = es::CompliantNodeBuilder(graph)
                               .OpType(kCumsumType)
                               .Name((baseName + "/Cumsum").c_str())
                               .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                             {"axis", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                               .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                               .IrDefAttrs({{"exclusive", es::CompliantNodeBuilder::kEsAttrOptional, "Bool",
                                             es::CreateFrom(false)},
                                            {"reverse", es::CompliantNodeBuilder::kEsAttrOptional, "Bool",
                                             es::CreateFrom(false)}})
                               .InstanceOutputShape("y", xDims)
                               .InstanceOutputDataType("y", outIdxDtype)
                               .InstanceOutputFormat("y", xDesc.GetFormat())
                               .Build();
        if (es::AddEdgeAndUpdatePeerDesc(*graph, adjDiffNode, 0, cumsumNode, 0) != GRAPH_SUCCESS) {
            OPS_LOG_E(kPassName.c_str(), "AddEdge for Cumsum input x failed.");
            return nullptr;
        }
        auto cumsumAxis = builder.CreateConst(std::vector<int64_t>{kCumsumAxis}, {1});
        if (es::AddEdgeAndUpdatePeerDesc(*graph, *cumsumAxis.GetProducer(), cumsumAxis.GetProducerOutIndex(),
                                         cumsumNode, 1) != GRAPH_SUCCESS) {
            OPS_LOG_E(kPassName.c_str(), "AddEdge for Cumsum input axis failed.");
            return nullptr;
        }
        auto cumsumOut = es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(cumsumNode, 0));

        // ScatterElements(data=cumsum, indices=sort idx, updates=cumsum, axis=0, reduction="none")
        auto scatterOut = es::ScatterElements(cumsumOut, sortOut.y2, cumsumOut, kScatterAxis, "none");
        GNode scatterNode = *scatterOut.GetProducer();
        if (scatterNode.UpdateOutputDesc(0, idxDesc) != GRAPH_SUCCESS) {
            OPS_LOG_E(kPassName.c_str(), "Update ScatterElements output desc failed.");
            return nullptr;
        }
        outputs.push_back(scatterOut);
    }
    if (cntOut) {
        outputs.push_back(uniqueConsOut.count);
    }

    GraphUniqPtr replaceGraph = builder.BuildAndReset(outputs);
    if (replaceGraph == nullptr) {
        OPS_LOG_E(kPassName.c_str(), "BuildAndReset returned nullptr.");
        return nullptr;
    }

    if (GeUtils::InferShape(*replaceGraph, {xDesc.GetShape()}) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "InferShape for replacement failed.");
        return nullptr;
    }
    return replaceGraph;
}

// 构造被替换子图边界：输入 x；输出 y、idx(若被使用)、count(若被使用)
std::unique_ptr<SubgraphBoundary> ConstructBoundary(const GNode& node, bool idxOut, bool cntOut)
{
    auto boundary = std::make_unique<SubgraphBoundary>();
    SubgraphInput subgraphInput;
    if (subgraphInput.AddInput({node, kUniqueValIn}) != SUCCESS ||
        boundary->AddInput(0, std::move(subgraphInput)) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Failed to add boundary input.");
        return nullptr;
    }

    int64_t boundaryIdx = 0;
    SubgraphOutput yOutput({node, kUniqueValOut});
    if (boundary->AddOutput(boundaryIdx++, std::move(yOutput)) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Failed to add boundary output y.");
        return nullptr;
    }
    if (idxOut) {
        SubgraphOutput idxOutput({node, kUniqueIdxOut});
        if (boundary->AddOutput(boundaryIdx++, std::move(idxOutput)) != SUCCESS) {
            OPS_LOG_E(kPassName.c_str(), "Failed to add boundary output idx.");
            return nullptr;
        }
    }
    if (cntOut) {
        SubgraphOutput cntOutput({node, kUniqueCntOut});
        if (boundary->AddOutput(boundaryIdx++, std::move(cntOutput)) != SUCCESS) {
            OPS_LOG_E(kPassName.c_str(), "Failed to add boundary output count.");
            return nullptr;
        }
    }
    return boundary;
}

// 对单个 Unique/UniqueWithCounts 节点执行替换
bool ReplaceUniqueNode(const GNode& node, DataType outIdxDtype, CustomPassContext& passContext)
{
    const bool idxOut = IsIdxOut(node);
    const bool cntOut = IsCntOut(node);
    OPS_LOG_D(kPassName.c_str(), "Replace unique node with idx_out=%d, cnt_out=%d.", idxOut, cntOut);

    auto replacement = CreateReplacement(node, idxOut, cntOut, outIdxDtype);
    if (replacement == nullptr) {
        OPS_LOG_E(kPassName.c_str(), "Failed to create replacement graph.");
        return false;
    }

    auto boundary = ConstructBoundary(node, idxOut, cntOut);
    if (boundary == nullptr) {
        OPS_LOG_E(kPassName.c_str(), "Failed to construct subgraph boundary.");
        return false;
    }

    Status ret = FAILED;
    if (SubgraphRewriterReplaceWithCtx != nullptr) {
        ret = SubgraphRewriterReplaceWithCtx(*boundary, *replacement, passContext);
    } else {
        OPS_LOG_D(kPassName.c_str(), "Three-arg Replace is unavailable, fallback to two-arg version.");
        ret = SubgraphRewriter::Replace(*boundary, *replacement);
    }
    if (ret != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "SubgraphRewriter::Replace failed.");
        return false;
    }
    return true;
}

} // namespace

Status UniqueSortFusionPass::Run(GraphPtr& graph, CustomPassContext& passContext)
{
    OPS_LOG_D(kPassName.c_str(), "Enter UniqueSortFusionPass.");

    if (!IsRegbasePlatform()) {
        return GRAPH_NOT_CHANGED;
    }

    std::vector<std::pair<GNode, DataType>> matchedNodes;
    for (auto& node : graph->GetDirectNode()) {
        AscendString nodeType;
        if (node.GetType(nodeType) != GRAPH_SUCCESS) {
            continue;
        }
        if (nodeType != kUniqueType && nodeType != kUniqueWithCountsType) {
            continue;
        }
        DataType outIdxDtype = DT_UNDEFINED;
        if (!CheckUniqueNode(node, outIdxDtype)) {
            OPS_LOG_D(kPassName.c_str(), "Unique node check failed, skip fusion.");
            continue;
        }
        matchedNodes.emplace_back(node, outIdxDtype);
    }

    if (matchedNodes.empty()) {
        OPS_LOG_D(kPassName.c_str(), "No Unique/UniqueWithCounts node to fuse.");
        return GRAPH_NOT_CHANGED;
    }

    // 备份原图用于回退
    Graph originGraph = *graph;
    for (auto& matched : matchedNodes) {
        if (!ReplaceUniqueNode(matched.first, matched.second, passContext)) {
            OPS_LOG_W(kPassName.c_str(), "Replace Unique node failed, rollback.");
            *graph = originGraph;
            return GRAPH_NOT_CHANGED;
        }
    }

    OPS_LOG_D(kPassName.c_str(), "UniqueSortFusionPass fused %zu node(s).", matchedNodes.size());
    return SUCCESS;
}

REG_FUSION_PASS(UniqueSortFusionPass).Stage(CustomPassStage::kCompatibleInherited);

} // namespace ops
