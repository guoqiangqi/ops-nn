/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * You should obtain a copy of the License at
 *
 * http://www.hiascend.com/hiascend/cann_open_source
 */

/*!
 * \file fused_weight_quant_mat_mul_fusion_pass.cpp
 * \brief FusedWeightQuantMatMulFusionPass
 *
 * Fusion pattern（一期子模式 a）: fuse WeightQuantBatchMatmulV2 + Relu into FusedWeightQuantMatMul.
 *
 *   x  weight  antiquant_scale [bias]
 *    \    |         |             /
 *     WeightQuantBatchMatmulV2 ──┘
 *               │
 *             Relu ──> (唯一 consumer)
 * ─────────────────────────────────>
 *   x  weight  antiquant_scale [bias]
 *    \    |         |             /
 *     FusedWeightQuantMatMul (fused_op_type="relu")
 *               │
 *          y (fp16)
 *
 * 保守准入（图模式无 fallback，不满足任一条件放弃融合，Relu 保持独立节点）：
 *   1. 平台门槛：NpuArch == "5102"（1952）
 *   2. WQBMMV2：x FP16 / weight INT8 且 ND / y FP16（INT8 输出场景不融合）
 *   3. WQBMMV2 可选输入 antiquant_offset/quant_scale/quant_offset 均未接入
 *      （底座 mc62 checker 本就要求为空，pass 预判做双保险）
 *   4. antiquant_scale 为 UINT64 且 PerChannel（group_size == 0，shape (n)/(1,n)/(n,1)）
 *   5. bias 未接入或 dtype ∈ {FP16, INT32}
 *   6. Relu 是 WQBMMV2 输出的唯一 consumer
 *   7. 透传属性 transpose_x/transpose_weight/antiquant_group_size/dtype，忽略 inner_precise
 *      （融合算子固定高精度模式），fused_op_type 固定 "relu"
 */

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "ge/es_graph_builder.h"
#include "ge/compliant_node_builder.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "platform/soc_spec.h"
#include "runtime/runtime/base.h"
#include "version/ge-compiler_version.h"
#include "matmul/common/op_graph/fusion_pass/weight_quant_fusion_utils.h"
#include "fused_weight_quant_mat_mul_fusion_pass.h"

namespace ops {
using ge::fusion::GraphUniqPtr;
using ge::fusion::SubgraphBoundary;
using ge::fusion::SubgraphInput;
using ge::fusion::SubgraphOutput;
using ge::fusion::SubgraphRewriter;
using weight_quant::GetInputNode;

static const char* kFusedOpType = "FusedWeightQuantMatMulFusionPass";
static const char* kOpTypeRelu = "Relu";
static const char* kOpTypeWqbmmV2 = "WeightQuantBatchMatmulV2";
static const char* kFusedOpName = "FusedWeightQuantMatMul";

static const std::string kNpuArch5102 = "5102";

// 输入索引与底座严格对齐：x=0, weight=1, antiquant_scale=2, antiquant_offset=3,
// quant_scale=4, quant_offset=5, bias=6
constexpr int64_t kXPort = 0;
constexpr int64_t kWeightPort = 1;
constexpr int64_t kAntiQuantScalePort = 2;
constexpr int64_t kAntiQuantOffsetPort = 3;
constexpr int64_t kQuantScalePort = 4;
constexpr int64_t kQuantOffsetPort = 5;
constexpr int64_t kBiasPort = 6;

// 平台门槛：仅 1952（NpuArch 5102）。
// 优先读 fe::PlatformInfoManager（图编译上下文已加载，且 UT 可 mock），失败时回退 rtGetSocSpec。
static bool CheckPlatform()
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    if (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) ==
        ge::SUCCESS) {
        if (platformInfo.soc_info.arch_type != static_cast<int32_t>(NpuArch::DAV_RESV)) {
            OP_LOGD(kFusedOpType, "The fusion pass is not supported on arch [%d]", platformInfo.soc_info.arch_type);
            return false;
        }
        return true;
    }
    constexpr uint32_t kMaxLen = 32;
    char npuArchStr[kMaxLen] = {};
    if (rtGetSocSpec("version", "NpuArch", npuArchStr, kMaxLen) == 0) {
        std::string npuArch(npuArchStr);
        if (npuArch != kNpuArch5102) {
            OP_LOGD(kFusedOpType, "The fusion pass is not supported on NpuArch [%s]", npuArch.c_str());
            return false;
        }
        return true;
    }
    OP_LOGW(kFusedOpType, "Failed to get platform info, skip fusion pass");
    return false;
}

static bool GetNodeInputDesc(const ge::GNode& node, int64_t port, ge::TensorDesc& desc)
{
    return node.GetInputDesc(port, desc) == ge::GRAPH_SUCCESS;
}

// 可选输入未接入判定：无上游数据节点即视为未接入
static bool IsOptionalInputAbsent(const ge::GNode& node, int64_t port)
{
    auto peer = node.GetInDataNodesAndPortIndexs(port);
    return peer.first == nullptr;
}

struct FusedCtx {
    ge::GNodePtr nodeWqbmm;
    ge::GNodePtr nodeRelu;
    bool transX = false;
    bool transWeight = false;
    int64_t groupSize = 0;
    int64_t dtype = -1;
};

static bool CheckWqbmmDtype(const ge::GNode& node)
{
    ge::TensorDesc xDesc;
    ge::TensorDesc wDesc;
    ge::TensorDesc scaleDesc;
    ge::TensorDesc yDesc;
    if (!GetNodeInputDesc(node, kXPort, xDesc) || !GetNodeInputDesc(node, kWeightPort, wDesc) ||
        !GetNodeInputDesc(node, kAntiQuantScalePort, scaleDesc)) {
        OP_LOGD(kFusedOpType, "Failed to get input desc of WQBMMV2 node");
        return false;
    }
    if (node.GetOutputDesc(0, yDesc) != ge::GRAPH_SUCCESS) {
        OP_LOGD(kFusedOpType, "Failed to get output desc of WQBMMV2 node");
        return false;
    }
    if (xDesc.GetDataType() != ge::DT_FLOAT16) {
        OP_LOGD(kFusedOpType, "The dtype of x is %d, must be float16", static_cast<int32_t>(xDesc.GetDataType()));
        return false;
    }
    if (wDesc.GetDataType() != ge::DT_INT8) {
        OP_LOGD(kFusedOpType, "The dtype of weight is %d, must be int8",
                static_cast<int32_t>(wDesc.GetDataType()));
        return false;
    }
    if (scaleDesc.GetDataType() != ge::DT_UINT64) {
        OP_LOGD(kFusedOpType, "The dtype of antiquant_scale is %d, must be uint64",
                static_cast<int32_t>(scaleDesc.GetDataType()));
        return false;
    }
    if (yDesc.GetDataType() != ge::DT_FLOAT16) {
        OP_LOGD(kFusedOpType, "The dtype of y is %d, must be float16 (int8 output is not fused)",
                static_cast<int32_t>(yDesc.GetDataType()));
        return false;
    }
    auto wFormat = wDesc.GetFormat();
    if (wFormat != ge::FORMAT_ND && wFormat != ge::FORMAT_NCHW) {
        OP_LOGD(kFusedOpType, "The format of weight is %d, must be ND", static_cast<int32_t>(wFormat));
        return false;
    }
    return true;
}

// antiquant_scale PerChannel 校验：group_size == 0 且 scale shape 为 (n)/(1,n)/(n,1)
static bool CheckAntiQuantScale(const ge::GNode& node, bool transWeight)
{
    int64_t groupSize = 0;
    if (node.GetAttr(ge::AscendString("antiquant_group_size"), groupSize) != ge::GRAPH_SUCCESS) {
        OP_LOGD(kFusedOpType, "Failed to get attr antiquant_group_size of WQBMMV2");
        return false;
    }
    if (groupSize != 0) {
        OP_LOGD(kFusedOpType, "antiquant_group_size is %ld, only per-channel (0) is fused", groupSize);
        return false;
    }
    ge::TensorDesc wDesc;
    if (!GetNodeInputDesc(node, kWeightPort, wDesc)) {
        return false;
    }
    auto wShape = wDesc.GetOriginShape().GetDims();
    if (wShape.size() < 2) {
        OP_LOGD(kFusedOpType, "The dim num of weight is %zu, must be >= 2", wShape.size());
        return false;
    }
    int64_t nDim = transWeight ? wShape[wShape.size() - 2] : wShape[wShape.size() - 1];
    ge::TensorDesc scaleDesc;
    if (!GetNodeInputDesc(node, kAntiQuantScalePort, scaleDesc)) {
        return false;
    }
    auto scaleShape = scaleDesc.GetOriginShape().GetDims();
    int64_t scaleSize = 1;
    for (auto dim : scaleShape) {
        scaleSize *= dim;
    }
    // per-channel：shape (n) / (1,n) / (n,1) / (n,1)与(1,n)均满足 size == n；
    // scaleSize == 1 为 per-tensor（一期不融合）；size != n 为 per-group 或非常规 shape（不融合）
    if (nDim > 0 && scaleSize != nDim) {
        OP_LOGD(kFusedOpType, "antiquant_scale size is %ld, must be per-channel with size n[%ld]", scaleSize, nDim);
        return false;
    }
    return true;
}

static bool MatchAndValidate(const ge::GNode& wqbmmNode, FusedCtx& ctx)
{
    ctx.nodeWqbmm = std::make_shared<ge::GNode>(wqbmmNode);
    // Relu 须为 WQBMMV2 输出的唯一 consumer
    auto consumers = ctx.nodeWqbmm->GetOutDataNodesAndPortIndexs(0);
    if (consumers.size() != 1 || consumers.front().first == nullptr) {
        OP_LOGD(kFusedOpType, "The output of WQBMMV2 has no consumer or more than one consumer");
        return false;
    }
    ge::GNodePtr nextNode = consumers.front().first;
    ge::AscendString nextType;
    if (nextNode->GetType(nextType) != ge::GRAPH_SUCCESS) {
        return false;
    }
    if (std::string(nextType.GetString()) != kOpTypeRelu) {
        OP_LOGD(kFusedOpType, "The only consumer of WQBMMV2 is [%s], not Relu", nextType.GetString());
        return false;
    }
    ctx.nodeRelu = nextNode;

    if (!CheckWqbmmDtype(*ctx.nodeWqbmm)) {
        return false;
    }
    // 可选输入：antiquant_offset/quant_scale/quant_offset 必须未接入
    if (!IsOptionalInputAbsent(*ctx.nodeWqbmm, kAntiQuantOffsetPort) ||
        !IsOptionalInputAbsent(*ctx.nodeWqbmm, kQuantScalePort) ||
        !IsOptionalInputAbsent(*ctx.nodeWqbmm, kQuantOffsetPort)) {
        OP_LOGD(kFusedOpType, "antiquant_offset/quant_scale/quant_offset must be absent for fusion");
        return false;
    }
    // bias：未接入或 FP16/INT32
    auto biasPeer = ctx.nodeWqbmm->GetInDataNodesAndPortIndexs(kBiasPort);
    if (biasPeer.first != nullptr) {
        ge::TensorDesc biasDesc;
        if (!GetNodeInputDesc(*ctx.nodeWqbmm, kBiasPort, biasDesc)) {
            return false;
        }
        auto biasDtype = biasDesc.GetDataType();
        if (biasDtype != ge::DT_FLOAT16 && biasDtype != ge::DT_INT32) {
            OP_LOGD(kFusedOpType, "The dtype of bias is %d, must be float16/int32", static_cast<int32_t>(biasDtype));
            return false;
        }
    }
    // 透传属性
    if (ctx.nodeWqbmm->GetAttr(ge::AscendString("transpose_x"), ctx.transX) != ge::GRAPH_SUCCESS ||
        ctx.nodeWqbmm->GetAttr(ge::AscendString("transpose_weight"), ctx.transWeight) != ge::GRAPH_SUCCESS ||
        ctx.nodeWqbmm->GetAttr(ge::AscendString("antiquant_group_size"), ctx.groupSize) != ge::GRAPH_SUCCESS) {
        OP_LOGD(kFusedOpType, "Failed to get transpose/group attrs of WQBMMV2");
        return false;
    }
    ctx.dtype = -1;
    (void)ctx.nodeWqbmm->GetAttr(ge::AscendString("dtype"), ctx.dtype); // dtype 属性缺省 -1
    if (!CheckAntiQuantScale(*ctx.nodeWqbmm, ctx.transWeight)) {
        return false;
    }
    return true;
}

static void SetTensorDesc(ge::TensorDesc& desc, const ge::DataType& dtype, const ge::Shape& shape,
                          const ge::Format& format)
{
    desc.SetDataType(dtype);
    desc.SetShape(shape);
    desc.SetFormat(format);
    desc.SetOriginShape(shape);
    desc.SetOriginFormat(format);
}

static void SetProducerOutputDesc(ge::GNode* producer, const ge::DataType& dtype, const ge::Shape& shape,
                                  const ge::Format& format)
{
    if (producer == nullptr) {
        return;
    }
    ge::TensorDesc desc;
    producer->GetOutputDesc(0, desc);
    SetTensorDesc(desc, dtype, shape, format);
    producer->UpdateOutputDesc(0, desc);
}

static void SetConsumerInputDesc(ge::GNode* consumer, int64_t port, const ge::DataType& dtype, const ge::Shape& shape,
                                 const ge::Format& format)
{
    if (consumer == nullptr) {
        return;
    }
    ge::TensorDesc desc;
    consumer->GetInputDesc(port, desc);
    SetTensorDesc(desc, dtype, shape, format);
    consumer->UpdateInputDesc(port, desc);
}

// 构建替换子图：FusedWeightQuantMatMul 节点（无 es 生成接口，走 CompliantNodeBuilder 通用建点）
static GraphUniqPtr BuildReplacementGraph(const FusedCtx& ctx)
{
    ge::TensorDesc xDesc;
    if (ctx.nodeWqbmm->GetInputDesc(kXPort, xDesc) != ge::GRAPH_SUCCESS) {
        return nullptr;
    }
    ge::TensorDesc wDesc;
    if (ctx.nodeWqbmm->GetInputDesc(kWeightPort, wDesc) != ge::GRAPH_SUCCESS) {
        return nullptr;
    }
    ge::TensorDesc scaleDesc;
    if (ctx.nodeWqbmm->GetInputDesc(kAntiQuantScalePort, scaleDesc) != ge::GRAPH_SUCCESS) {
        return nullptr;
    }
    ge::TensorDesc outDesc;
    if (ctx.nodeRelu->GetOutputDesc(0, outDesc) != ge::GRAPH_SUCCESS) {
        return nullptr;
    }

    auto builder = ge::es::EsGraphBuilder("replacement");
    auto rX = builder.CreateInput(0, "x", xDesc.GetDataType(), xDesc.GetFormat(), xDesc.GetShape().GetDims());
    auto rW = builder.CreateInput(1, "weight", wDesc.GetDataType(), wDesc.GetFormat(), wDesc.GetShape().GetDims());
    auto rScale = builder.CreateInput(2, "antiquant_scale", scaleDesc.GetDataType(), scaleDesc.GetFormat(),
                                      scaleDesc.GetShape().GetDims());
    ge::es::EsTensorHolder rBias(nullptr);
    auto biasPeer = ctx.nodeWqbmm->GetInDataNodesAndPortIndexs(kBiasPort);
    bool hasBias = biasPeer.first != nullptr;
    if (hasBias) {
        ge::TensorDesc biasDesc;
        if (ctx.nodeWqbmm->GetInputDesc(kBiasPort, biasDesc) != ge::GRAPH_SUCCESS) {
            return nullptr;
        }
        rBias = builder.CreateInput(3, "bias", biasDesc.GetDataType(), biasDesc.GetFormat(),
                                    biasDesc.GetShape().GetDims());
    }

    auto* graph = builder.GetCGraphBuilder()->GetGraph();
    if (graph == nullptr) {
        return nullptr;
    }
    ge::GNode fusedNode = ge::es::CompliantNodeBuilder(graph)
                              .OpType(kFusedOpName)
                              .Name(kFusedOpName)
                              .IrDefInputs({{"x", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                            {"weight", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                            {"antiquant_scale", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                            {"antiquant_offset", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""},
                                            {"quant_scale", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""},
                                            {"quant_offset", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""},
                                            {"bias", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""}})
                              .IrDefOutputs({{"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                              .Build();
    if (ge::es::AddEdgeAndUpdatePeerDesc(*graph, *rX.GetProducer(), rX.GetProducerOutIndex(), fusedNode, kXPort) !=
        ge::GRAPH_SUCCESS) {
        return nullptr;
    }
    if (ge::es::AddEdgeAndUpdatePeerDesc(*graph, *rW.GetProducer(), rW.GetProducerOutIndex(), fusedNode,
                                         kWeightPort) != ge::GRAPH_SUCCESS) {
        return nullptr;
    }
    if (ge::es::AddEdgeAndUpdatePeerDesc(*graph, *rScale.GetProducer(), rScale.GetProducerOutIndex(), fusedNode,
                                         kAntiQuantScalePort) != ge::GRAPH_SUCCESS) {
        return nullptr;
    }
    if (hasBias && ge::es::AddEdgeAndUpdatePeerDesc(*graph, *rBias.GetProducer(), rBias.GetProducerOutIndex(),
                                                    fusedNode, kBiasPort) != ge::GRAPH_SUCCESS) {
        return nullptr;
    }
    // 属性：透传 transpose_x/transpose_weight/antiquant_group_size/dtype（忽略 inner_precise，
    // 融合算子固定高精度模式），fused_op_type 固定 relu
    bool transX = ctx.transX;
    bool transWeight = ctx.transWeight;
    int64_t groupSize = ctx.groupSize;
    int64_t dtype = ctx.dtype;
    ge::AscendString fusedOpType("relu");
    if (fusedNode.SetAttr(ge::AscendString("transpose_x"), transX) != ge::GRAPH_SUCCESS ||
        fusedNode.SetAttr(ge::AscendString("transpose_weight"), transWeight) != ge::GRAPH_SUCCESS ||
        fusedNode.SetAttr(ge::AscendString("antiquant_group_size"), groupSize) != ge::GRAPH_SUCCESS ||
        fusedNode.SetAttr(ge::AscendString("dtype"), dtype) != ge::GRAPH_SUCCESS ||
        fusedNode.SetAttr(ge::AscendString("fused_op_type"), fusedOpType) != ge::GRAPH_SUCCESS) {
        return nullptr;
    }

    SetProducerOutputDesc(rX.GetProducer(), xDesc.GetDataType(), xDesc.GetShape(), xDesc.GetFormat());
    SetProducerOutputDesc(rW.GetProducer(), wDesc.GetDataType(), wDesc.GetShape(), wDesc.GetFormat());
    SetProducerOutputDesc(rScale.GetProducer(), scaleDesc.GetDataType(), scaleDesc.GetShape(), scaleDesc.GetFormat());
    if (hasBias) {
        ge::TensorDesc biasDesc;
        if (ctx.nodeWqbmm->GetInputDesc(kBiasPort, biasDesc) != ge::GRAPH_SUCCESS) {
            return nullptr;
        }
        SetProducerOutputDesc(rBias.GetProducer(), biasDesc.GetDataType(), biasDesc.GetShape(), biasDesc.GetFormat());
    }
    SetProducerOutputDesc(&fusedNode, outDesc.GetDataType(), outDesc.GetShape(), outDesc.GetFormat());
    SetConsumerInputDesc(&fusedNode, kXPort, xDesc.GetDataType(), xDesc.GetShape(), xDesc.GetFormat());
    SetConsumerInputDesc(&fusedNode, kWeightPort, wDesc.GetDataType(), wDesc.GetShape(), wDesc.GetFormat());
    SetConsumerInputDesc(&fusedNode, kAntiQuantScalePort, scaleDesc.GetDataType(), scaleDesc.GetShape(),
                         scaleDesc.GetFormat());
    if (hasBias) {
        ge::TensorDesc biasDesc;
        if (ctx.nodeWqbmm->GetInputDesc(kBiasPort, biasDesc) != ge::GRAPH_SUCCESS) {
            return nullptr;
        }
        SetConsumerInputDesc(&fusedNode, kBiasPort, biasDesc.GetDataType(), biasDesc.GetShape(),
                             biasDesc.GetFormat());
    }

    auto yOut = ge::es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(fusedNode, 0));
    return builder.BuildAndReset({yOut});
}

static std::unique_ptr<SubgraphBoundary> BuildBoundary(const FusedCtx& ctx)
{
    auto boundary = std::make_unique<SubgraphBoundary>();

    ge::fusion::SubgraphInput input0;
    input0.AddInput({*ctx.nodeWqbmm, kXPort});
    if (boundary->AddInput(0, std::move(input0)) != ge::SUCCESS) {
        return nullptr;
    }
    ge::fusion::SubgraphInput input1;
    input1.AddInput({*ctx.nodeWqbmm, kWeightPort});
    if (boundary->AddInput(1, std::move(input1)) != ge::SUCCESS) {
        return nullptr;
    }
    ge::fusion::SubgraphInput input2;
    input2.AddInput({*ctx.nodeWqbmm, kAntiQuantScalePort});
    if (boundary->AddInput(2, std::move(input2)) != ge::SUCCESS) {
        return nullptr;
    }
    auto biasPeer = ctx.nodeWqbmm->GetInDataNodesAndPortIndexs(kBiasPort);
    if (biasPeer.first != nullptr) {
        ge::fusion::SubgraphInput input3;
        input3.AddInput({*ctx.nodeWqbmm, kBiasPort});
        if (boundary->AddInput(3, std::move(input3)) != ge::SUCCESS) {
            return nullptr;
        }
    }
    // 融合算子输出与 Relu 输出一一对应（relu 不改 shape/dtype），边界取 Relu 输出
    ge::fusion::SubgraphOutput output({*ctx.nodeRelu, 0});
    if (boundary->AddOutput(0, std::move(output)) != ge::SUCCESS) {
        return nullptr;
    }
    return boundary;
}

static ge::Status ProcessSingleNodeFusion(const ge::GraphPtr& graph, const ge::GNode& wqbmmNode,
                                          ge::CustomPassContext& passContext)
{
    FusedCtx ctx;
    if (!MatchAndValidate(wqbmmNode, ctx)) {
        return ge::GRAPH_NOT_CHANGED;
    }
    auto replacement = BuildReplacementGraph(ctx);
    if (replacement == nullptr) {
        OP_LOGW(kFusedOpType, "Failed to build replacement graph");
        return ge::GRAPH_NOT_CHANGED;
    }
    auto boundary = BuildBoundary(ctx);
    if (boundary == nullptr) {
        OP_LOGW(kFusedOpType, "Failed to build boundary");
        return ge::GRAPH_NOT_CHANGED;
    }

    passContext.SetPassName(ge::AscendString(kFusedOpType));
#if GE_COMPILER_VERSION_NUM >= 90100000
    // GE 9.1.0+ 运行时存在带 CustomPassContext 的 Replace 强符号，优先使用（对齐
    // anti_quant_matmul_fusion_pass 的版本兼容写法）
    using ReplaceWithCtxFn = ge::Status (*)(const ge::fusion::SubgraphBoundary&, const ge::Graph&,
                                            ge::CustomPassContext&);
    auto replaceWithCtx = static_cast<ReplaceWithCtxFn>(&ge::fusion::SubgraphRewriter::Replace);
    if (replaceWithCtx != nullptr) {
        if (replaceWithCtx(*boundary, *replacement, passContext) != ge::SUCCESS) {
            OP_LOGW(kFusedOpType, "SubgraphRewriter::Replace failed");
            return ge::GRAPH_NOT_CHANGED;
        }
    } else if (ge::fusion::SubgraphRewriter::Replace(*boundary, *replacement) != ge::SUCCESS) {
        OP_LOGW(kFusedOpType, "SubgraphRewriter::Replace failed");
        return ge::GRAPH_NOT_CHANGED;
    }
#else
    if (ge::fusion::SubgraphRewriter::Replace(*boundary, *replacement) != ge::SUCCESS) {
        OP_LOGW(kFusedOpType, "SubgraphRewriter::Replace failed");
        return ge::GRAPH_NOT_CHANGED;
    }
#endif

    // 移除旧节点：Relu 与 WQBMMV2（Replace 成功后二者输出均已被替换）
    if (graph->RemoveNode(*ctx.nodeRelu) != ge::GRAPH_SUCCESS) {
        OP_LOGW(kFusedOpType, "Failed to remove Relu node after fusion");
    }
    if (graph->RemoveNode(*ctx.nodeWqbmm) != ge::GRAPH_SUCCESS) {
        OP_LOGW(kFusedOpType, "Failed to remove WQBMMV2 node after fusion");
    }
    OP_LOGI(kFusedOpType, "Fuse WeightQuantBatchMatmulV2 + Relu into FusedWeightQuantMatMul succeeded");
    return ge::SUCCESS;
}

ge::Status FusedWeightQuantMatMulFusionPass::Run(ge::GraphPtr& graph, ge::CustomPassContext& passContext)
{
    if (!CheckPlatform()) {
        return ge::GRAPH_NOT_CHANGED;
    }
    if (graph == nullptr || !graph->IsValid()) {
        OP_LOGW(kFusedOpType, "Graph is null or invalid, skip fusion pass.");
        return ge::GRAPH_NOT_CHANGED;
    }
    OP_LOGD(kFusedOpType, "Enter FusedWeightQuantMatMulFusionPass");

    std::vector<ge::GNode> wqbmmNodes;
    for (auto& node : graph->GetDirectNode()) {
        ge::AscendString opType;
        if (node.GetType(opType) != ge::GRAPH_SUCCESS) {
            continue;
        }
        if (std::string(opType.GetString()) != kOpTypeWqbmmV2) {
            continue;
        }
        wqbmmNodes.emplace_back(node);
    }
    if (wqbmmNodes.empty()) {
        OP_LOGD(kFusedOpType, "No matched WeightQuantBatchMatmulV2 node found, exit fusion pass");
        return ge::GRAPH_NOT_CHANGED;
    }
    bool changed = false;
    for (auto& node : wqbmmNodes) {
        auto status = ProcessSingleNodeFusion(graph, node, passContext);
        if (status == ge::SUCCESS) {
            changed = true;
            continue;
        }
        if (status != ge::GRAPH_NOT_CHANGED) {
            return status;
        }
    }
    OP_LOGD(kFusedOpType, "FusedWeightQuantMatMulFusionPass completed");
    return changed ? ge::SUCCESS : ge::GRAPH_NOT_CHANGED;
}

#if GE_COMPILER_VERSION_NUM >= 90100000
REG_FUSION_PASS(FusedWeightQuantMatMulFusionPass)
    .Stage(weight_quant::IsGeVersionSupported() ? ge::CustomPassStage::kCompatibleInherited :
                                                  ge::CustomPassStage::kAfterInferShape);
#endif

} // namespace ops
