/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms of
 * the CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file biasadd_conv_fusion_pass.cpp
 * \brief 将 Conv + Add/BiasAdd 融合为带 bias 输入的 Conv。
 *
 * Pattern 阶段描述待融合的输入图，MeetRequirements 阶段只读检查并建立
 * T/C/R/P 分类计划，Replacement 阶段按边界输入重新构造目标图。
 * 普通模式覆盖三种 Conv 与两种 Tail 组合，R 模式覆盖 single/double 两种
 * 输出形式。替换图的输入和输出顺序必须与匹配到的边界顺序保持一致。
 */

#include "biasadd_conv_fusion_pass.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "common/inc/error_util.h"
#include "compliant_node_builder.h"
#include "es_math_ops.h"
#include "es_nn_ops.h"
#include "ge/ge_utils.h"
#include "graph/attr_value.h"
#include "platform/platform_info.h"

using namespace ge;
using namespace fe;
using namespace fusion;

namespace ops {
namespace {

// 融合 Pass 的公共常量和目标属性名。
constexpr char kPassName[] = "BiasaddConvFusionPass";
constexpr char kMatmulHasBiasAttr[] = "matmul_has_bias";
constexpr char kFixPipeIntrinsic[] = "Intrinsic_fix_pipe_l0c2out";

constexpr int32_t kConvCaptureIndex = 0;
constexpr int32_t kTailCaptureIndex = 1;
constexpr int32_t kReshapeCaptureIndex = 2;
constexpr int32_t kBiasInputIndex = 2;

// Pattern 捕获下标按 CaptureTensor 的声明顺序固定：Conv、Tail、Reshape。
// kBiasInputIndex 是目标 Conv 的逻辑 bias 端口，不是 Pattern 的边界输入下标。
const std::vector<std::string> kConvTypes = {"Conv2D", "DepthwiseConv2D", "Conv3D"};
const std::vector<std::string> kTailTypes = {"Add", "BiasAdd"};

// 统一记录一个候选图被拒绝的编号和原因，便于定位具体的检查分支。
bool RejectRequirement(const char *id, const char *reason)
{
    OPS_LOG_D(kPassName, "[%s] Skip fusion: %s", id, reason);
    return false;
}

// BiasMode 表示只读分析得到的 bias 来源：训练 Variable、常量 C、R 模式 Reshape 数据输入，
// 以及 FixPipe 平台上的直接 Data Placeholder。该模式只影响 FusionPlan 和 Replacement 的端口处理。
enum class BiasMode { kVariable, kConst, kReshape, kPlaceholder };

// BoundaryPort 保存一个语义端口与 PatternFusionPass 边界输入下标之间的映射。
// boundaryIndex 用于替换图 CreateInput；matchedPort 用于保留匹配到的原始节点端口。
struct BoundaryPort {
    int32_t boundaryIndex = -1;
    NodeIo matchedPort;
};

// FusionPlan 是 MeetRequirements 阶段建立的只读融合计划，也是 Replacement 阶段
// 重建目标图所需的信息集合。它不持有新的图边，不直接修改原图。
struct FusionPlan {
    // 融合模式和 R single/double 输出形式。
    bool valid = false;
    bool isReshapeMode = false;
    bool exposeReshape = false;
    BiasMode biasMode = BiasMode::kConst;

    // Pattern 捕获到的源节点和最终识别出的 bias 来源节点。
    GNode convNode;
    GNode tailNode;
    GNode reshapeNode;
    GNodePtr biasNode = nullptr;
    int32_t biasOutputIndex = 0;

    // 源算子类型以及 Const bias 规范化后的目标 shape。
    std::string convType;
    std::string tailType;
    std::vector<int64_t> normalizedBiasShape;

    // 语义端口到替换图边界输入的映射。
    BoundaryPort x;
    BoundaryPort filter;
    BoundaryPort bias;
    BoundaryPort shape;

    // Replacement 需要的输入、输出和 R 旁路 TensorDesc。
    TensorDesc xDesc;
    TensorDesc filterDesc;
    TensorDesc biasDesc;
    TensorDesc convOutputDesc;
    TensorDesc shapeDesc;
    TensorDesc reshapeOutputDesc;
};

// 基础节点信息读取和图拓扑查询辅助函数。
bool HasRequiredConvAttrs(const GNode &source);

bool GetNodeType(const GNode &node, std::string &type)
{
    AscendString value;
    if (node.GetType(value) != GRAPH_SUCCESS) {
        return false;
    }
    type = value.GetString();
    return true;
}

bool GetNodeName(const GNode &node, std::string &name)
{
    AscendString value;
    if (node.GetName(value) != GRAPH_SUCCESS) {
        return false;
    }
    name = value.GetString();
    return true;
}

bool SameNode(const GNode &lhs, const GNode &rhs)
{
    std::string lhsName;
    std::string rhsName;
    std::string lhsType;
    std::string rhsType;
    return GetNodeName(lhs, lhsName) && GetNodeName(rhs, rhsName) && GetNodeType(lhs, lhsType) &&
        GetNodeType(rhs, rhsType) && !lhsName.empty() && lhsName == rhsName && lhsType == rhsType;
}

GNodePtr GetInputSourceNode(const GNode &node, int32_t inputIndex, int32_t *outputIndex = nullptr)
{
    const auto source = node.GetInDataNodesAndPortIndexs(inputIndex);
    if (outputIndex != nullptr) {
        *outputIndex = source.second;
    }
    return source.first;
}

bool IsSupportedConv(const std::string &type)
{
    return std::find(kConvTypes.begin(), kConvTypes.end(), type) != kConvTypes.end();
}

bool IsSupportedTail(const std::string &type)
{
    return std::find(kTailTypes.begin(), kTailTypes.end(), type) != kTailTypes.end();
}

bool IsDepthwise(const std::string &type)
{
    return type == "DepthwiseConv2D";
}

// 上述节点查询函数只读取匹配图，不改变节点、边或 TensorDesc；失败时由调用方决定拒绝或继续。

// TensorDesc、常量 Tensor 和边界输入读取辅助函数。
bool IsStaticDesc(const TensorDesc &desc, bool requireNonEmptyShape, bool allowUnknownDims = false)
{
    if (desc.GetDataType() == DT_UNDEFINED || desc.GetFormat() == FORMAT_RESERVED ||
        desc.GetFormat() == FORMAT_NULL || desc.GetOriginFormat() == FORMAT_RESERVED ||
        desc.GetOriginFormat() == FORMAT_NULL) {
        return false;
    }
    const auto shape = desc.GetShape().GetDims();
    const auto originShape = desc.GetOriginShape().GetDims();
    if (requireNonEmptyShape && (shape.empty() || originShape.empty())) {
        return false;
    }
    if (!allowUnknownDims) {
        for (const auto dim : shape) {
            if (dim < 0) {
                return false;
            }
        }
        for (const auto dim : originShape) {
            if (dim < 0) {
                return false;
            }
        }
    }
    return true;
}

bool AddBroadcastCanPreserveOutputRank(const TensorDesc &convOutputDesc, const TensorDesc &biasDesc)
{
    const auto outputDims = convOutputDesc.GetOriginShape().GetDims();
    const auto biasDims = biasDesc.GetOriginShape().GetDims();
    return !outputDims.empty() && !biasDims.empty() && biasDims.size() <= outputDims.size();
}

// ReadDesc 统一读取节点输入或输出描述，并按当前调用场景检查 shape、format、dtype。
bool ReadDesc(const GNode &node, bool input, int32_t index, TensorDesc &desc, bool requireNonEmptyShape = true,
    bool allowUnknownDims = false)
{
    const auto status = input ? node.GetInputDesc(index, desc) : node.GetOutputDesc(index, desc);
    return status == GRAPH_SUCCESS && IsStaticDesc(desc, requireNonEmptyShape, allowUnknownDims);
}

// ReadConstTensor 只尝试读取指定输入的常量 payload；读取失败不改变输入节点。
bool ReadConstTensor(const GNode &consumer, int32_t inputIndex, Tensor &tensor)
{
    if (consumer.GetInputConstData(inputIndex, tensor) != GRAPH_SUCCESS) {
        return false;
    }
    return tensor.GetData() != nullptr && tensor.GetSize() != 0U &&
        IsStaticDesc(tensor.GetTensorDesc(), false);
}

// 判断 Data 是否直接位于图输入，或其父节点是否为 Const。该函数不把普通 Data
// 自动归类为 Const-backed Data，具体分类由 AnalyzeBias 决定。
bool IsDirectConstBackedData(const GNode &dataNode, bool &parentIsConst, bool &hasParent)
{
    parentIsConst = false;
    hasParent = false;
    const auto parent = dataNode.GetInDataNodesAndPortIndexs(0).first;
    if (parent == nullptr) {
        return true;
    }
    hasParent = true;
    std::string parentType;
    if (!GetNodeType(*parent, parentType)) {
        return false;
    }
    parentIsConst = parentType == "Const";
    return true;
}

// 从 Pattern 名称获取 R 模式和 R double 输出标志；这里只解析 Pattern 元信息，
// 不根据名称改变融合条件。
bool GetPatternFlags(const std::unique_ptr<MatchResult> &matchResult, bool &isReshapeMode,
    bool &exposeReshape)
{
    isReshapeMode = false;
    exposeReshape = false;
    AscendString patternName;
    if (matchResult == nullptr || matchResult->GetPatternGraph().GetName(patternName) != GRAPH_SUCCESS) {
        return false;
    }
    const std::string name = patternName.GetString();
    isReshapeMode = name.find("_R_") != std::string::npos;
    exposeReshape = name.find("_R_double") != std::string::npos;
    return true;
}

// 按 CaptureTensor 的固定下标读取匹配节点。
bool GetCapturedNode(const std::unique_ptr<MatchResult> &matchResult, int32_t captureIndex, GNode &node)
{
    NodeIo captured;
    if (matchResult == nullptr || matchResult->GetCapturedTensor(captureIndex, captured) != SUCCESS) {
        return false;
    }
    node = captured.node;
    return true;
}

// 获取匹配子图的边界输入集合。返回的顺序是 PatternFusionPass 的边界顺序，
// 后续替换图必须沿用该顺序创建输入。
bool GetBoundaryInputs(const std::unique_ptr<MatchResult> &matchResult, std::vector<SubgraphInput> &inputs)
{
    if (matchResult == nullptr || matchResult->ToSubgraphBoundary() == nullptr ||
        matchResult->ToSubgraphBoundary()->GetAllInputs(inputs) != GRAPH_SUCCESS || inputs.empty()) {
        return false;
    }
    return true;
}

// 在边界输入集合中查找指定的原图节点端口，并记录其边界输入下标。
bool FindBoundaryPort(const std::vector<SubgraphInput> &inputs, const GNode &node, int32_t inputIndex,
    BoundaryPort &result)
{
    result = BoundaryPort();
    for (size_t boundaryIndex = 0; boundaryIndex < inputs.size(); ++boundaryIndex) {
        const auto matchedInputs = inputs[boundaryIndex].GetAllInputs();
        for (const auto &matched : matchedInputs) {
            if (SameNode(matched.node, node) && matched.index == inputIndex) {
                if (result.boundaryIndex >= 0 && result.boundaryIndex != static_cast<int32_t>(boundaryIndex)) {
                    return false;
                }
                result.boundaryIndex = static_cast<int32_t>(boundaryIndex);
                result.matchedPort = matched;
            }
        }
    }
    return result.boundaryIndex >= 0;
}

// 读取指定边界输入的描述；优先使用匹配节点输入描述，必要时回退到源节点输出描述。
bool GetBoundaryInputDesc(const std::vector<SubgraphInput> &inputs, int32_t index, TensorDesc &desc,
    bool requireNonEmptyShape = true, bool allowUnknownDims = false)
{
    if (index < 0 || static_cast<size_t>(index) >= inputs.size()) {
        return false;
    }
    const auto matchedInputs = inputs[static_cast<size_t>(index)].GetAllInputs();
    if (matchedInputs.empty()) {
        return false;
    }
    if (matchedInputs[0].node.GetInputDesc(matchedInputs[0].index, desc) == GRAPH_SUCCESS &&
        IsStaticDesc(desc, requireNonEmptyShape, allowUnknownDims) &&
        (requireNonEmptyShape || !desc.GetShape().GetDims().empty() || !desc.GetOriginShape().GetDims().empty())) {
        return true;
    }
    int32_t sourceOutputIndex = -1;
    const auto source = GetInputSourceNode(matchedInputs[0].node, matchedInputs[0].index, &sourceOutputIndex);
    return source != nullptr && source->GetOutputDesc(sourceOutputIndex, desc) == GRAPH_SUCCESS &&
        IsStaticDesc(desc, requireNonEmptyShape, allowUnknownDims);
}

// 查询平台信息和 FixPipe 能力。平台能力只作为 bias 来源分类的输入，
// 不改变普通 Pattern 的类型集合。
bool QueryPlatform(PlatformInfo &platformInfo)
{
    OptionalInfo optionalInfo;
    return PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) == SUCCESS;
}

bool SupportsFixPipe(const PlatformInfo &platformInfo)
{
    return platformInfo.ai_core_intrinsic_dtype_map.find(kFixPipeIntrinsic) !=
        platformInfo.ai_core_intrinsic_dtype_map.end();
}

// 将常量 bias 的原始 shape 按旧行为规范化为目标 Conv 使用的 shape。
// 一维 shape 保持原值；高维 shape 按旧行为统计 dim=1 的数量并生成目标一维 shape。
// 该函数只返回规范化结果，不更新共享源节点的 TensorDesc。
bool NormalizeConstShape(const TensorDesc &convOutputDesc, const TensorDesc &biasDesc, const std::string &convType,
    std::vector<int64_t> &normalized)
{
    const auto dims = biasDesc.GetOriginShape().GetDims();
    if (dims.empty()) {
        return RejectRequirement("EXTRA-001", "Const bias origin shape is empty.");
    }
    for (const auto dim : dims) {
        if (dim < 0) {
            // OLD-NC-002 覆盖旧代码对未知维度的拒绝；当前 dim < 0 判断更宽，
            // 由 EXTRA-001 单独追踪。
            return RejectRequirement("OLD-NC-002/EXTRA-001", "Const bias contains a negative dimension.");
        }
    }
    if (dims.size() == 1U) {
        if (dims[0] <= 0) {
            return RejectRequirement("EXTRA-001", "Const bias dimension is not positive.");
        }
        if (convType == "Conv2D" || convType == "DepthwiseConv2D") {
            const auto outputDims = convOutputDesc.GetOriginShape().GetDims();
            size_t channelIndex = 0U;
            if (convOutputDesc.GetOriginFormat() == FORMAT_NCHW) {
                channelIndex = 1U;
            } else if (convOutputDesc.GetOriginFormat() == FORMAT_NHWC) {
                channelIndex = 3U;
            } else if (convOutputDesc.GetOriginFormat() == FORMAT_HWCN) {
                channelIndex = 2U;
            } else {
                // AGGREGATE-NC-014：旧 helper 在此返回 FAILED，GetWeightNode
                // 会将所有非 SUCCESS 结果转换为 NOT_CHANGED。
                return RejectRequirement("AGGREGATE-NC-014", "Conv output origin format is unsupported.");
            }
            if (channelIndex >= outputDims.size() || outputDims[channelIndex] != dims[0]) {
                return RejectRequirement("OLD-NC-004", "One-dimensional bias length does not equal Cout.");
            }
        }
        normalized = dims;
        return true;
    }

    int64_t oneCount = 0;
    int64_t nonOneDim = 1;
    for (const auto dim : dims) {
        if (dim == 1) {
            ++oneCount;
        } else {
            if (dim <= 0) {
                return RejectRequirement("OLD-NC-002/EXTRA-001",
                    "High-rank Const bias contains a non-positive non-one dimension.");
            }
            nonOneDim = dim;
        }
    }
    if (oneCount < 4) {
        return RejectRequirement("OLD-NC-003", "High-rank Const bias has fewer than four dimensions equal to 1.");
    }
    normalized = {nonOneDim};
    return true;
}

// 检查 R 模式 bias 是否为正数长度的一维 TensorDesc。
bool IsPositiveRankOne(const TensorDesc &desc)
{
    const auto dims = desc.GetOriginShape().GetDims();
    return dims.size() == 1U && dims[0] > 0;
}

// 在 ES 图中构造目标 Conv 类型。DepthwiseConv2D 没有 groups IR 属性，不能
// 为它声明该属性，否则替换图不符合对应算子定义。
GNode BuildConvNode(Graph *graph, const std::string &type, const std::string &name)
{
    std::vector<es::CompliantNodeBuilder::IrAttrDef> attrs = {
        {"strides", es::CompliantNodeBuilder::kEsAttrRequired, "ListInt", AttrValue()},
        {"pads", es::CompliantNodeBuilder::kEsAttrRequired, "ListInt", AttrValue()},
        {"dilations", es::CompliantNodeBuilder::kEsAttrOptional, "ListInt", AttrValue()},
        {"data_format", es::CompliantNodeBuilder::kEsAttrOptional, "String", AttrValue()},
        {"offset_x", es::CompliantNodeBuilder::kEsAttrOptional, "Int", AttrValue()},
        {"_op_impl_mode_enum", es::CompliantNodeBuilder::kEsAttrOptional, "Int", AttrValue()},
        {"padding", es::CompliantNodeBuilder::kEsAttrOptional, "String", AttrValue()},
        {"auto_pad", es::CompliantNodeBuilder::kEsAttrOptional, "String", AttrValue()},
        {kMatmulHasBiasAttr, es::CompliantNodeBuilder::kEsAttrOptional, "Bool", AttrValue()}
    };
    if (!IsDepthwise(type)) {
        attrs.push_back({"groups", es::CompliantNodeBuilder::kEsAttrOptional, "Int", AttrValue()});
    }
    es::CompliantNodeBuilder builder(graph);
    builder.OpType(type.c_str())
        .Name(name.c_str())
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"filter", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputOptional, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .IrDefAttrs(std::move(attrs));
    return builder.Build();
}

// 在 Pattern 或 Replacement 图中构造两输入、单输出的 Add/BiasAdd 类节点。
// 具体算子类型由调用方传入，输入端口顺序由 Pattern 连接逻辑固定。
GNode BuildBinaryNode(Graph *graph, const std::string &type, const std::string &name)
{
    return es::CompliantNodeBuilder(graph)
        .OpType(type.c_str())
        .Name(name.c_str())
        .IrDefInputs({
            {"x1", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"x2", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
}

// 构造 R 模式使用的 Reshape 节点。input0 是 bias 数据，input1 是 shape，
// 两个输入都属于 Reshape 的必选输入。
GNode BuildReshapeNode(Graph *graph, const std::string &name)
{
    return es::CompliantNodeBuilder(graph)
        .OpType("Reshape")
        .Name(name.c_str())
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"shape", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .IrDefAttrs({
            {"axis", es::CompliantNodeBuilder::kEsAttrOptional, "Int", AttrValue()},
            {"num_axes", es::CompliantNodeBuilder::kEsAttrOptional, "Int", AttrValue()}
        })
        .Build();
}

// Pattern 构造辅助函数：先构造 Conv，再连接输入，供普通模式和 R 模式复用。
es::EsTensorHolder BuildPatternConv(es::EsGraphBuilder &builder, const es::EsTensorHolder &x,
    const es::EsTensorHolder &filter, const std::string &type)
{
    Graph *graph = builder.GetCGraphBuilder()->GetGraph();
    GNode conv = BuildConvNode(graph, type, type + "_pattern");
    if (es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), conv, 0) != GRAPH_SUCCESS ||
        es::AddEdgeAndUpdatePeerDesc(*graph, *filter.GetProducer(), filter.GetProducerOutIndex(), conv, 1) !=
            GRAPH_SUCCESS) {
        return es::EsTensorHolder();
    }
    return es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(conv, 0));
}

// 构造六种普通 Pattern：三种 Conv 类型分别与 Add、BiasAdd 组合。
// Pattern 的边界输入语义为 x、filter、bias；Conv 输出连接 Tail input0，
// bias 连接 Tail input1，Pattern 输出为 Tail 输出。
PatternUniqPtr MakeOrdinaryPattern(const std::string &convType, const std::string &tailType)
{
    // 构造 Conv + Add/BiasAdd 的普通融合 Pattern。
    const std::string name = std::string(kPassName) + "_" + convType + "_" + tailType;
    es::EsGraphBuilder builder(name.c_str());
    auto x = builder.CreateInput(0);
    auto filter = builder.CreateInput(1);
    auto bias = builder.CreateInput(2);
    const auto convOutput = BuildPatternConv(builder, x, filter, convType);
    if (convOutput.GetProducer() == nullptr) {
        return nullptr;
    }
    Graph *graph = builder.GetCGraphBuilder()->GetGraph();
    GNode tail;
    if (tailType == "Add") {
        tail = BuildBinaryNode(graph, "Add", "Add_pattern");
    } else {
        tail = es::CompliantNodeBuilder(graph)
            .OpType("BiasAdd")
            .Name("BiasAdd_pattern")
            .IrDefInputs({
                {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                {"bias", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
            })
            .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
            .IrDefAttrs({{"data_format", es::CompliantNodeBuilder::kEsAttrOptional, "String", AttrValue()}})
            .Build();
    }
    // PATTERN-NC-005/PATTERN-NC-016/PATTERN-NC-017/PATTERN-NC-018：
    // - Tail.input1 必须存在；
    // - Conv 输出必须在 Pattern 内部连接到 Tail；
    // - Conv 必须有 x/filter 输入；
    // - Conv 的可选 bias 输入在 Pattern 中不连接。
    // 不满足这些前置条件的图不会产生 MatchResult，因此 MeetRequirements
    // 无法为该候选图输出运行时拒绝日志。
    if (es::AddEdgeAndUpdatePeerDesc(*graph, *convOutput.GetProducer(), convOutput.GetProducerOutIndex(), tail, 0) !=
            GRAPH_SUCCESS ||
        es::AddEdgeAndUpdatePeerDesc(*graph, *bias.GetProducer(), bias.GetProducerOutIndex(), tail, 1) != GRAPH_SUCCESS) {
        return nullptr;
    }
    const auto result = es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(tail, 0));
    auto builtGraph = builder.BuildAndReset({result});
    if (builtGraph == nullptr) {
        return nullptr;
    }
    auto pattern = std::make_unique<Pattern>(std::move(*builtGraph));
    pattern->CaptureTensor({*convOutput.GetProducer(), 0});
    pattern->CaptureTensor({*result.GetProducer(), 0});
    return pattern;
}

// 构造 R 模式 Pattern：固定为 Conv3D + Add + Reshape。
// Reshape input0 为 bias 数据，input1 为 shape；Add input0 为 Conv 输出，
// Add input1 为 Reshape 输出。exposeReshape=false 表示 R single，
// 只暴露 Add 输出；exposeReshape=true 表示 R double，同时暴露 Add 和 Reshape 输出。
PatternUniqPtr MakeReshapePattern(bool exposeReshape)
{
    // 构造 Conv3D + Add + Reshape 的 R Pattern。
    // Reshape.input0 是 bias 数据，Reshape.input1 是 shape；double 版本
    // 额外暴露 Reshape 输出，以保留其匹配子图之外的消费者。
    const std::string name = std::string(kPassName) + "_Conv3D_Add_R_" + (exposeReshape ? "double" : "single");
    es::EsGraphBuilder builder(name.c_str());
    auto x = builder.CreateInput(0);
    auto filter = builder.CreateInput(1);
    auto biasData = builder.CreateInput(2);
    auto shape = builder.CreateInput(3);
    const auto convOutput = BuildPatternConv(builder, x, filter, "Conv3D");
    Graph *graph = builder.GetCGraphBuilder()->GetGraph();
    GNode reshape = BuildReshapeNode(graph, "Reshape_pattern");
    GNode add = BuildBinaryNode(graph, "Add", "Add_pattern");
    // PATTERN-NC-005/PATTERN-NC-007/PATTERN-NC-016/PATTERN-NC-017：
    // R 拓扑固定为 Conv(x, filter)、Reshape(bias, shape) 和
    // Add.input1 = Reshape.output。Conv 输出也必须在 Pattern 内部连接；
    // 缺少必要连接或存在额外 Conv 消费者时由匹配阶段拒绝。
    if (es::AddEdgeAndUpdatePeerDesc(*graph, *biasData.GetProducer(), biasData.GetProducerOutIndex(), reshape, 0) !=
            GRAPH_SUCCESS ||
        es::AddEdgeAndUpdatePeerDesc(*graph, *shape.GetProducer(), shape.GetProducerOutIndex(), reshape, 1) !=
            GRAPH_SUCCESS ||
        es::AddEdgeAndUpdatePeerDesc(*graph, *convOutput.GetProducer(), convOutput.GetProducerOutIndex(), add, 0) !=
            GRAPH_SUCCESS ||
        es::AddEdgeAndUpdatePeerDesc(*graph, reshape, 0, add, 1) != GRAPH_SUCCESS) {
        return nullptr;
    }
    const auto reshapeOutput = es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(reshape, 0));
    const auto addOutput = es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(add, 0));
    std::vector<es::EsTensorHolder> outputs = {addOutput};
    if (exposeReshape) {
        outputs.emplace_back(reshapeOutput);
    }
    auto builtGraph = builder.BuildAndReset(outputs);
    if (builtGraph == nullptr) {
        return nullptr;
    }
    auto pattern = std::make_unique<Pattern>(std::move(*builtGraph));
    pattern->CaptureTensor({*convOutput.GetProducer(), 0});
    pattern->CaptureTensor({add, 0});
    pattern->CaptureTensor({reshape, 0});
    return pattern;
}

// 按旧行为的外部语义识别 bias 来源并填充 FusionPlan 所需的描述。
// 该函数只读原图：Variable 进入 T，Const/Const-backed Data 进入 C，
// R 的 Reshape 数据输入进入 R，满足 FixPipe 条件的直接 Data 进入 P。
// 未满足对应路径条件时返回 false，不修改原图。
bool AnalyzeBias(const TensorDesc &convOutputDesc, const GNode &tailNode, const GNode &reshapeNode,
    const std::string &convType, const std::string &tailType, bool isReshapeMode,
    bool isFixPipe, BiasMode &mode, GNodePtr &biasNode, TensorDesc &biasDesc,
    std::vector<int64_t> &normalizedShape, TensorDesc &shapeDesc)
{
    // 根据匹配到的图和平台信息识别 T/C/R/P bias 来源，并生成替换所需的
    // bias 描述和规范化 shape。该函数只读原图，不修改节点或边。
    const GNode *biasConsumer = &tailNode;
    int32_t biasInputIndex = 1;
    // R 模式的 bias 来自 Reshape.input0，shape 来自 Reshape.input1；
    // shape 只参与替换图旁路，不作为 bias 候选。
    if (isReshapeMode) {
        if (convType != "Conv3D" || tailType != "Add") {
            return RejectRequirement("FW-002", "R pattern capture is not Conv3D + Add.");
        }
        biasConsumer = &reshapeNode;
        biasInputIndex = 0;
        const auto shapeSource = GetInputSourceNode(reshapeNode, 1);
        if (shapeSource == nullptr) {
            return RejectRequirement("PATTERN-NC-007", "R Reshape shape input is missing.");
        }
        std::string shapeType;
        if (!GetNodeType(*shapeSource, shapeType) || shapeType == "Const") {
            return RejectRequirement("EXTRA-002", "R shape source type is unavailable or is direct Const.");
        }
        if (shapeType == "Data") {
            bool shapeParentConst = false;
            bool shapeHasParent = false;
            if (!IsDirectConstBackedData(*shapeSource, shapeParentConst, shapeHasParent) || shapeParentConst) {
                return RejectRequirement("EXTRA-002", "R shape Data source is backed by Const or cannot be resolved.");
            }
        }
        Tensor shapeInputDesc;
        TensorDesc nodeShapeDesc;
        if (reshapeNode.GetInputDesc(1, nodeShapeDesc) == GRAPH_SUCCESS && IsStaticDesc(nodeShapeDesc, true, true)) {
            shapeDesc = nodeShapeDesc;
        }
        if (!IsStaticDesc(shapeDesc, true, true) ||
            (shapeDesc.GetDataType() != DT_INT32 && shapeDesc.GetDataType() != DT_INT64)) {
            return RejectRequirement("EXTRA-001/EXTRA-002", "R shape descriptor is incomplete or has invalid dtype.");
        }
        if (ReadConstTensor(reshapeNode, 1, shapeInputDesc)) {
            return RejectRequirement("EXTRA-002", "R shape input is readable Const data.");
        }
    }

    biasNode = GetInputSourceNode(*biasConsumer, biasInputIndex);
    if (biasNode == nullptr) {
        return RejectRequirement("OLD-NC-015", "No usable bias source node was found.");
    }
    std::string biasType;
    if (!GetNodeType(*biasNode, biasType)) {
        return RejectRequirement("FW-002", "Failed to read bias source node type.");
    }
    TensorDesc nodeBiasDesc;
    if (biasConsumer->GetInputDesc(biasInputIndex, nodeBiasDesc) == GRAPH_SUCCESS &&
        IsStaticDesc(nodeBiasDesc, false, true) &&
        (!nodeBiasDesc.GetShape().GetDims().empty() || !nodeBiasDesc.GetOriginShape().GetDims().empty())) {
        biasDesc = nodeBiasDesc;
    }
    if (!IsStaticDesc(biasDesc, false, true)) {
        return RejectRequirement("EXTRA-001", "Bias descriptor does not satisfy the unified descriptor gate.");
    }

    if (isReshapeMode) {
        // OLD-NC-013 对应：新框架直接从 Reshape.input0 解析语义 bias，
        // 不复刻旧代码 GetWeights 的接口实现。
        bool parentConst = false;
        bool biasHasParent = false;
        if (biasType == "Data") {
            if (!IsDirectConstBackedData(*biasNode, parentConst, biasHasParent)) {
                return RejectRequirement("EXTRA-004", "R Data bias parent cannot be resolved.");
            }
            if (biasHasParent && !parentConst) {
                return RejectRequirement("EXTRA-004", "R Data bias has a non-Const parent.");
            }
        } else if (biasType != "Const") {
            return RejectRequirement("OLD-NC-013/OLD-NC-015", "R bias source is neither Const nor supported Data.");
        }
        Tensor biasTensor;
        if (!ReadConstTensor(*biasConsumer, biasInputIndex, biasTensor)) {
            return RejectRequirement("OLD-NC-001/EXTRA-004", "R bias Const tensor is unavailable or incomplete.");
        }
        const auto tensorDesc = biasTensor.GetTensorDesc();
        if (!IsStaticDesc(tensorDesc, true)) {
            return RejectRequirement("EXTRA-001", "R bias tensor descriptor does not satisfy the static gate.");
        }
        if (!IsPositiveRankOne(tensorDesc)) {
            return RejectRequirement("OLD-NC-009/EXTRA-001", "R bias is not a positive one-dimensional tensor.");
        }
        if (tensorDesc.GetDataType() != DT_FLOAT16 && tensorDesc.GetDataType() != DT_FLOAT) {
            return RejectRequirement("OLD-NC-010", "R bias dtype is neither fp16 nor fp32.");
        }
        normalizedShape = tensorDesc.GetOriginShape().GetDims();
        mode = BiasMode::kReshape;
        return true;
    }

    // T 模式：训练模型的 Variable bias 只允许连接 BiasAdd，不接受 Add。
    if (biasType == "Variable") {
        if (tailType != "BiasAdd") {
            return RejectRequirement("OLD-NC-006", "Variable bias is only supported with BiasAdd.");
        }
        mode = BiasMode::kVariable;
        normalizedShape = biasDesc.GetOriginShape().GetDims();
        return true;
    }

    // C 模式：直接 Const bias 使用旧规则规范化 shape。
    if (biasType == "Const") {
        // OLD-NC-013 对应：固定的 Tail.input1 来源在新框架中表示唯一的
        // 语义 bias 候选。
        Tensor biasTensor;
        if (!ReadConstTensor(*biasConsumer, biasInputIndex, biasTensor)) {
            return RejectRequirement("OLD-NC-001/EXTRA-004", "Const bias tensor is unavailable or incomplete.");
        }
        if (!NormalizeConstShape(convOutputDesc, biasDesc, convType, normalizedShape)) {
            // AGGREGATE-NC-014：NormalizeConstShape 已在返回前记录具体的
            // 旧行为或扩展条件，此处只汇总返回失败结果。
            return RejectRequirement("AGGREGATE-NC-014", "Const bias shape normalization failed.");
        }
        mode = BiasMode::kConst;
        return true;
    }

    if (biasType != "Data") {
        return RejectRequirement("OLD-NC-015", "Bias source type is unsupported.");
    }
    bool parentConst = false;
    bool biasHasParent = false;
    if (!IsDirectConstBackedData(*biasNode, parentConst, biasHasParent)) {
        return RejectRequirement("EXTRA-004", "Data bias parent cannot be resolved.");
    }
    (void)parentConst;
    (void)biasHasParent;
    Tensor biasTensor;
    const graphStatus constStatus = biasConsumer->GetInputConstData(biasInputIndex, biasTensor);
    // C 模式：可解析常量 payload 的 Data 按 Const-backed Data 处理；
    // 解析到一半失败时不降级为 P，避免改变来源分类。
    if (constStatus == GRAPH_SUCCESS) {
        // 可读取常量数据的 Data 归入 C 模式。源 Tensor 仍必须完整；
        // payload 异常时在后续分支拒绝，不能降级为直接 P 占位符。
        if (!ReadConstTensor(*biasConsumer, biasInputIndex, biasTensor) ||
            !NormalizeConstShape(convOutputDesc, biasDesc, convType, normalizedShape)) {
            return RejectRequirement("OLD-NC-001/AGGREGATE-NC-014/EXTRA-004",
                "Const-backed Data bias is incomplete or has invalid shape.");
        }
        mode = BiasMode::kConst;
        return true;
    }

    // ES API 使用 GRAPH_NODE_WITHOUT_CONST_INPUT 表示普通 Data 来源，
    // 包括父节点不是 Const 的 Data。其他读取失败表示发现了 Const 来源，
    // 但其 payload 或描述不可用；此时拒绝，避免从 C 模式错误降级到 P 模式。
    if (constStatus != GRAPH_NODE_WITHOUT_CONST_INPUT) {
        return RejectRequirement("EXTRA-004", "Const data lookup failed with an unexpected status.");
    }
    // P 模式：只有 FixPipe 平台、非 Conv3D 且为普通直接 Data 时才进入。
    if (!isFixPipe || convType == "Conv3D") {
        return RejectRequirement("OLD-NC-013/OLD-NC-015", "Direct Data bias is outside the old P path.");
    }
    const auto placeholderDims = biasDesc.GetOriginShape().GetDims();
    if (placeholderDims.size() != 1U) {
        return RejectRequirement("OLD-NC-011", "P bias is not one-dimensional.");
    }
    if (placeholderDims[0] < 0) {
        return RejectRequirement("OLD-NC-012", "P bias dimension is unknown.");
    }
    if (placeholderDims[0] == 0) {
        return RejectRequirement("EXTRA-004", "P bias dimension is zero.");
    }
    normalizedShape = placeholderDims;
    mode = BiasMode::kPlaceholder;
    return true;
}

// 按固定顺序把 MatchResult 转换为只读 FusionPlan：
// 1. 读取 Capture 节点和 Pattern 模式；2. 检查 Conv/Tail 拓扑；
// 3. 映射边界输入和输出；4. 查询描述与平台；5. 完成 T/C/R/P bias 分类。
// MeetRequirements 和 Replacement 都调用本函数，但本函数不直接改动原图。
bool BuildPlan(const std::unique_ptr<MatchResult> &matchResult, FusionPlan &plan)
{
    // 按固定顺序读取捕获节点、边界端口、图描述和 bias 分类，建立一次
    // 只读的 FusionPlan。MeetRequirements 和 Replacement 共用该计划逻辑。
    plan = FusionPlan();
    if (!GetCapturedNode(matchResult, kConvCaptureIndex, plan.convNode) ||
        !GetCapturedNode(matchResult, kTailCaptureIndex, plan.tailNode)) {
        return RejectRequirement("FW-002", "Failed to read captured Conv or Tail node.");
    }
    NodeIo reshapeCapture;
    const bool hasReshapeCapture = matchResult->GetCapturedTensor(kReshapeCaptureIndex, reshapeCapture) == SUCCESS;
    if (hasReshapeCapture) {
        plan.reshapeNode = reshapeCapture.node;
    }
    bool patternIsReshape = false;
    bool patternExposesReshape = false;
    if (!GetPatternFlags(matchResult, patternIsReshape, patternExposesReshape)) {
        return RejectRequirement("FW-002", "Failed to read Pattern flags.");
    }
    if (patternIsReshape != hasReshapeCapture) {
        return RejectRequirement("FW-002", "R Pattern flag and Reshape capture are inconsistent.");
    }
    if (!GetNodeType(plan.convNode, plan.convType) || !GetNodeType(plan.tailNode, plan.tailType) ||
        !IsSupportedConv(plan.convType) || !IsSupportedTail(plan.tailType)) {
        return RejectRequirement("FW-002", "Captured operator type is unavailable or unsupported by the Pattern.");
    }
    if (patternIsReshape && (plan.convType != "Conv3D" || plan.tailType != "Add")) {
        return RejectRequirement("FW-002", "R Pattern is not Conv3D + Add.");
    }
    if (!HasRequiredConvAttrs(plan.convNode)) {
        return RejectRequirement("FW-001", "Target Conv required strides or pads attribute is unavailable.");
    }
    if (!patternIsReshape && hasReshapeCapture) {
        return RejectRequirement("FW-002", "Ordinary Pattern unexpectedly captured Reshape.");
    }

    // 第一阶段：检查 Conv 输出是否只连接到匹配的 Tail，并确认 Conv 尚未带 bias。
    const auto convConsumers = plan.convNode.GetOutDataNodesAndPortIndexs(0);
    if (convConsumers.size() > 1U) {
        // OLD-NC-016 通常由 Pattern 的自包含拓扑保证；此处额外检查，
        // 用于防止 MatchResult 与 Pattern 拓扑不一致。
        return RejectRequirement("OLD-NC-016", "Conv output has more than one data consumer.");
    }
    if (convConsumers.size() != 1U || convConsumers[0].first == nullptr || convConsumers[0].second != 0 ||
        !SameNode(*convConsumers[0].first, plan.tailNode)) {
        return RejectRequirement("FW-002", "Conv output is not connected only to the captured Tail.");
    }
    const auto tailConvSource = GetInputSourceNode(plan.tailNode, 0);
    const auto tailBiasSource = GetInputSourceNode(plan.tailNode, 1);
    if (tailBiasSource == nullptr) {
        return RejectRequirement("PATTERN-NC-005", "Tail input1 has no bias source.");
    }
    if (tailConvSource == nullptr || !SameNode(*tailConvSource, plan.convNode)) {
        return RejectRequirement("FW-002", "Tail input0 is not connected to the captured Conv.");
    }
    const auto convXSource = GetInputSourceNode(plan.convNode, 0);
    const auto convFilterSource = GetInputSourceNode(plan.convNode, 1);
    if (convXSource == nullptr && convFilterSource == nullptr) {
        return RejectRequirement("OLD-NC-017", "Conv has no data input.");
    }
    if (convXSource == nullptr || convFilterSource == nullptr) {
        return RejectRequirement("FW-004", "Target Conv requires both x and filter inputs.");
    }
    if (GetInputSourceNode(plan.convNode, kBiasInputIndex) != nullptr) {
        return RejectRequirement("OLD-NC-018", "Conv bias input2 is already connected.");
    }

    if (!ReadDesc(plan.convNode, false, 0, plan.convOutputDesc, true, true)) {
        return RejectRequirement("EXTRA-001/FW-002", "Conv output descriptor is unavailable or incomplete.");
    }

    // 第二阶段：获取匹配子图的边界输入和边界输出，后续由语义端口映射到替换图输入。
    std::vector<SubgraphInput> inputs;
    if (!GetBoundaryInputs(matchResult, inputs)) {
        return RejectRequirement("FW-002", "Failed to read replacement boundary inputs.");
    }
    std::vector<SubgraphOutput> outputs;
    if (matchResult->ToSubgraphBoundary()->GetAllOutputs(outputs) != GRAPH_SUCCESS) {
        return RejectRequirement("FW-002", "Failed to read replacement boundary outputs.");
    }
    for (const auto &output : outputs) {
        NodeIo outputIo;
        if (output.GetOutput(outputIo) != GRAPH_SUCCESS) {
            return RejectRequirement("FW-002", "Failed to resolve a boundary output.");
        }
        if (SameNode(outputIo.node, plan.convNode) && outputIo.index == 0) {
            // 原 Conv 输出位于将被删除的匹配路径上；如果同时保留它作为
            // 直接图输出，就需要额外的替换输出，这不属于当前合同范围。
            return RejectRequirement("EXTRA-005", "Original Conv output is also an external graph output.");
        }
    }
    if (!FindBoundaryPort(inputs, plan.convNode, 0, plan.x) ||
        !FindBoundaryPort(inputs, plan.convNode, 1, plan.filter)) {
        return RejectRequirement("FW-002", "Failed to map Conv x/filter boundary ports.");
    }
    // 第三阶段：R 模式额外校验 Reshape 的 bias/shape 输入，以及 single/double 输出形式。
    if (patternIsReshape) {
        std::string reshapeType;
        if (!GetNodeType(plan.reshapeNode, reshapeType) || reshapeType != "Reshape") {
            return RejectRequirement("OLD-NC-008/FW-002", "Captured R node is not a readable Reshape.");
        }
        if (GetInputSourceNode(plan.tailNode, 1) == nullptr ||
            !SameNode(*GetInputSourceNode(plan.tailNode, 1), plan.reshapeNode) ||
            !FindBoundaryPort(inputs, plan.reshapeNode, 0, plan.bias) ||
            !FindBoundaryPort(inputs, plan.reshapeNode, 1, plan.shape)) {
            return RejectRequirement("PATTERN-NC-007/FW-002", "R bias/shape boundary mapping is incomplete.");
        }
        if (!GetBoundaryInputDesc(inputs, plan.shape.boundaryIndex, plan.shapeDesc, true, true)) {
            return RejectRequirement("EXTRA-001/FW-002", "R shape boundary descriptor is unavailable.");
        }
        const bool hasReshapeOutputDesc = ReadDesc(plan.reshapeNode, false, 0, plan.reshapeOutputDesc, true, true);
        if (patternExposesReshape && !hasReshapeOutputDesc) {
            return RejectRequirement("FW-003", "R double Pattern cannot preserve the Reshape output descriptor.");
        }
        if (!patternExposesReshape && !hasReshapeOutputDesc &&
            !ReadDesc(plan.tailNode, true, 1, plan.reshapeOutputDesc, true, true)) {
            return RejectRequirement("FW-003", "R single Pattern cannot determine the Reshape output descriptor.");
        }
        const auto reshapeConsumers = plan.reshapeNode.GetOutDataNodesAndPortIndexs(0);
        if (outputs.size() != (patternExposesReshape ? 2U : 1U)) {
            return RejectRequirement("FW-003", "R Pattern boundary output count does not match Replacement outputs.");
        }
        bool reshapeIsExternalOutput = false;
        for (const auto &output : outputs) {
            NodeIo outputIo;
            if (output.GetOutput(outputIo) != GRAPH_SUCCESS) {
                return RejectRequirement("FW-003", "Failed to resolve an R boundary output.");
            }
            if (SameNode(outputIo.node, plan.reshapeNode) && outputIo.index == 0) {
                reshapeIsExternalOutput = true;
            }
        }
        if ((!patternExposesReshape && (reshapeConsumers.size() != 1U || reshapeIsExternalOutput)) ||
            (patternExposesReshape && reshapeConsumers.size() < 1U && !reshapeIsExternalOutput) ||
            (patternExposesReshape && !reshapeIsExternalOutput && reshapeConsumers.size() < 2U)) {
            return RejectRequirement("FW-003", "R single/double Pattern does not match Reshape external uses.");
        }
        plan.isReshapeMode = true;
        plan.exposeReshape = patternExposesReshape;
    } else {
        if (!FindBoundaryPort(inputs, plan.tailNode, 1, plan.bias)) {
            return RejectRequirement("PATTERN-NC-005/FW-002", "Failed to map ordinary bias boundary port.");
        }
    }
    // 第四阶段：读取所有替换图边界输入的描述，再执行平台和 bias 分类检查。
    const bool boundaryX = GetBoundaryInputDesc(inputs, plan.x.boundaryIndex, plan.xDesc, true, true);
    const bool boundaryFilter = GetBoundaryInputDesc(inputs, plan.filter.boundaryIndex, plan.filterDesc, true, true);
    const bool boundaryBias = GetBoundaryInputDesc(inputs, plan.bias.boundaryIndex, plan.biasDesc, false, true);
    if (!boundaryX || !boundaryFilter || !boundaryBias) {
        return RejectRequirement("EXTRA-001/FW-002", "A required boundary descriptor is unavailable.");
    }
    PlatformInfo platformInfo;
    if (!QueryPlatform(platformInfo)) {
        return RejectRequirement("EXTRA-006", "Platform information query failed.");
    }
    const bool fixPipe = SupportsFixPipe(platformInfo);
    if (!AnalyzeBias(plan.convOutputDesc, plan.tailNode, plan.reshapeNode, plan.convType, plan.tailType,
        patternIsReshape, fixPipe, plan.biasMode, plan.biasNode, plan.biasDesc,
        plan.normalizedBiasShape, plan.shapeDesc)) {
        // AnalyzeBias 已记录具体的 OLD-NC、EXTRA 或 FW 编号。
        return false;
    }
    const TensorDesc &addBiasDesc = patternIsReshape ? plan.reshapeOutputDesc : plan.biasDesc;
    if (plan.tailType == "Add" && !AddBroadcastCanPreserveOutputRank(plan.convOutputDesc, addBiasDesc)) {
        return RejectRequirement("EXTRA-003", "Add broadcast cannot preserve the current output rank proof.");
    }
    if (patternIsReshape) {
        TensorDesc reshapeBiasDesc;
        if (ReadDesc(plan.reshapeNode, true, 0, reshapeBiasDesc)) {
            plan.biasDesc = reshapeBiasDesc;
        }
        if (!IsStaticDesc(plan.biasDesc, false)) {
            return RejectRequirement("EXTRA-001", "R bias descriptor does not satisfy the final static gate.");
        }
        if (plan.biasMode != BiasMode::kReshape) {
            return RejectRequirement("FW-002", "R Pattern did not produce an R bias plan.");
        }
    }
    plan.valid = true;
    return true;
}

// 从原 Conv/Reshape 读取一个属性并写入替换图节点；required 决定属性缺失时是否失败。
// 该函数只操作替换图中的 target，不修改原图 source。
bool CopyAttr(const GNode &source, GNode &target, const std::string &name, bool required)
{
    AttrValue value;
    const auto status = source.GetAttr(AscendString(name.c_str()), value);
    if (status != GRAPH_SUCCESS) {
        return !required;
    }
    return target.SetAttr(AscendString(name.c_str()), value) == GRAPH_SUCCESS;
}

// 复制目标 Conv 所需属性，并设置融合后的带 bias 语义。
bool CopyConvAttrs(const GNode &source, GNode &target, const std::string &convType)
{
    if (!CopyAttr(source, target, "strides", true) || !CopyAttr(source, target, "pads", true) ||
        !CopyAttr(source, target, "dilations", false) || !CopyAttr(source, target, "data_format", false) ||
        !CopyAttr(source, target, "offset_x", false) || (!IsDepthwise(convType) && !CopyAttr(source, target, "groups", false)) ||
        !CopyAttr(source, target, "_op_impl_mode_enum", false) || !CopyAttr(source, target, "padding", false) ||
        !CopyAttr(source, target, "auto_pad", false)) {
        return false;
    }
    bool hasBias = true;
    return target.SetAttr(AscendString(kMatmulHasBiasAttr), hasBias) == GRAPH_SUCCESS;
}

// MeetRequirements 的最小 Conv 属性检查；Replacement 再由 CopyConvAttrs 完成属性复制。
bool HasRequiredConvAttrs(const GNode &source)
{
    AttrValue strides;
    AttrValue pads;
    return source.GetAttr(AscendString("strides"), strides) == GRAPH_SUCCESS &&
        source.GetAttr(AscendString("pads"), pads) == GRAPH_SUCCESS;
}

// 复制 R double 旁路 Reshape 的可选属性，不负责连接输入或恢复输出描述。
bool CopyReshapeAttrs(const GNode &source, GNode &target)
{
    return CopyAttr(source, target, "axis", false) && CopyAttr(source, target, "num_axes", false);
}

// 连接替换图中的边界输入和新建节点，并同步对应的输入描述。
bool Connect(Graph &graph, const es::EsTensorHolder &source, GNode &target, int32_t inputIndex)
{
    return es::AddEdgeAndUpdatePeerDesc(graph, *source.GetProducer(), source.GetProducerOutIndex(), target,
        inputIndex) == GRAPH_SUCCESS;
}

// InferShape 前后都需要保留的目标 Conv 描述由 FusionPlan 提供；
// C bias 的规范化 shape 只写入替换图的 input2，不修改共享 bias 源节点。
bool RestoreConvDescs(GNode &target, const FusionPlan &plan)
{
    TensorDesc biasDesc = plan.biasDesc;
    if (plan.biasMode == BiasMode::kConst && !plan.normalizedBiasShape.empty()) {
        biasDesc.SetShape(Shape(plan.normalizedBiasShape));
        biasDesc.SetOriginShape(Shape(plan.normalizedBiasShape));
    }
    // Conv bias 输入沿用生产 IR 中 Conv/Tail 输出的 format 约定。这里只
    // 调整替换图中的描述，不修改共享的 Const/Data/Variable 源节点描述。
    biasDesc.SetFormat(static_cast<Format>(GetPrimaryFormat(plan.convOutputDesc.GetFormat())));
    biasDesc.SetOriginFormat(plan.convOutputDesc.GetOriginFormat());
    return target.UpdateInputDesc(0, plan.xDesc) == GRAPH_SUCCESS &&
        target.UpdateInputDesc(1, plan.filterDesc) == GRAPH_SUCCESS &&
        target.UpdateInputDesc(kBiasInputIndex, biasDesc) == GRAPH_SUCCESS &&
        target.UpdateOutputDesc(0, plan.convOutputDesc) == GRAPH_SUCCESS;
}

} // 匿名命名空间

std::vector<PatternUniqPtr> BiasaddConvFusionPass::Patterns()
{
    // 生成六个普通 Pattern 和两个 R Pattern：R single 与 R double。
    std::vector<PatternUniqPtr> patterns;
    for (const auto &convType : kConvTypes) {
        for (const auto &tailType : kTailTypes) {
            patterns.emplace_back(MakeOrdinaryPattern(convType, tailType));
        }
    }
    patterns.emplace_back(MakeReshapePattern(false));
    patterns.emplace_back(MakeReshapePattern(true));
    patterns.erase(std::remove(patterns.begin(), patterns.end(), nullptr), patterns.end());
    return patterns;
}

bool BiasaddConvFusionPass::MeetRequirements(const std::unique_ptr<MatchResult> &matchResult)
{
    // 只读检查匹配图并建立 FusionPlan；返回 true 才允许框架进入 Replacement。
    OPS_LOG_D(kPassName, "Enter MeetRequirements.");
    FusionPlan plan;
    if (!BuildPlan(matchResult, plan)) {
        // BuildPlan 或 AnalyzeBias 已记录具体的 OLD-NC、PATTERN-NC、
        // FW 或 EXTRA 编号。
        return false;
    }
    OPS_LOG_D(kPassName, "MeetRequirements accepted the matched graph.");
    return true;
}

GraphUniqPtr BiasaddConvFusionPass::Replacement(const std::unique_ptr<MatchResult> &matchResult)
{
    // 根据 FusionPlan 构造并返回替换图。原图的边界重连和匹配子图移除由
    // PatternFusionPass 框架完成，本函数不直接操作原图。
    FusionPlan plan;
    if (!BuildPlan(matchResult, plan)) {
        return nullptr;
    }
    // 读取所有边界输入，并按原边界顺序创建替换图输入占位符。
    std::vector<SubgraphInput> subgraphInputs;
    if (!GetBoundaryInputs(matchResult, subgraphInputs)) {
        return nullptr;
    }

    es::EsGraphBuilder builder("BiasaddConvFusionReplacement");
    std::vector<es::EsTensorHolder> boundaryTensors;
    boundaryTensors.reserve(subgraphInputs.size());
    std::vector<Shape> inputShapes;
    for (size_t index = 0; index < subgraphInputs.size(); ++index) {
        TensorDesc desc;
        const bool isVariableBias = static_cast<int32_t>(index) == plan.bias.boundaryIndex &&
            plan.biasMode == BiasMode::kVariable;
        const bool requireNonEmptyShape = !isVariableBias;
        if (!GetBoundaryInputDesc(subgraphInputs, static_cast<int32_t>(index), desc, requireNonEmptyShape, true)) {
            return nullptr;
        }
        inputShapes.emplace_back(desc.GetShape());
        const std::string inputName = "input_" + std::to_string(index);
        boundaryTensors.emplace_back(builder.CreateInput(static_cast<int64_t>(index),
            inputName.c_str(), desc.GetDataType(), desc.GetFormat(),
            desc.GetShape().GetDims()));
    }
    // 创建目标 Conv，按 FusionPlan 将 x、filter 和 bias 映射到目标端口。
    Graph *graph = builder.GetCGraphBuilder()->GetGraph();
    std::string sourceName;
    if (!GetNodeName(plan.convNode, sourceName)) {
        sourceName = "BiasaddConvFusionConv";
    }
    GNode targetConv = BuildConvNode(graph, plan.convType, sourceName);
    if (!Connect(*graph, boundaryTensors[plan.x.boundaryIndex], targetConv, 0) ||
        !Connect(*graph, boundaryTensors[plan.filter.boundaryIndex], targetConv, 1) ||
        !Connect(*graph, boundaryTensors[plan.bias.boundaryIndex], targetConv, kBiasInputIndex) ||
        !CopyConvAttrs(plan.convNode, targetConv, plan.convType) ||
        !RestoreConvDescs(targetConv, plan)) {
        return nullptr;
    }

    // R double 需要重新构造 Reshape 旁路，以保留 Reshape 的其他消费者。
    es::EsTensorHolder reshapeOutput;
    GNode targetReshape;
    if (plan.isReshapeMode && plan.exposeReshape) {
        targetReshape = BuildReshapeNode(graph, "BiasaddConvFusionReshape");
        if (!Connect(*graph, boundaryTensors[plan.bias.boundaryIndex], targetReshape, 0) ||
            !Connect(*graph, boundaryTensors[plan.shape.boundaryIndex], targetReshape, 1) ||
            !CopyReshapeAttrs(plan.reshapeNode, targetReshape) ||
            targetReshape.UpdateInputDesc(0, plan.biasDesc) != GRAPH_SUCCESS ||
            targetReshape.UpdateInputDesc(1, plan.shapeDesc) != GRAPH_SUCCESS ||
            targetReshape.UpdateOutputDesc(0, plan.reshapeOutputDesc) != GRAPH_SUCCESS) {
            return nullptr;
        }
        reshapeOutput = es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(targetReshape, 0));
    }

    // 按 Pattern 声明的顺序组织替换图输出：普通/R single 只有 Conv，
    // R double 依次输出 Conv 和 Reshape。
    const auto convOutput = es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(targetConv, 0));
    std::vector<es::EsTensorHolder> outputs = {convOutput};
    if (plan.isReshapeMode && plan.exposeReshape) {
        outputs.emplace_back(reshapeOutput);
    }
    // 先构造替换图并执行 InferShape，再恢复规范化 bias 和 R 输出描述。
    auto replacement = builder.BuildAndReset(outputs);
    if (replacement == nullptr || GeUtils::InferShape(*replacement, inputShapes) != SUCCESS) {
        return nullptr;
    }

    // InferShape 是替换图构造的必要步骤，但不是规范化 C bias 或外部可见
    // R 描述的最终依据。推导完成后，在返回替换图前恢复权威描述。
    if (!RestoreConvDescs(targetConv, plan)) {
        return nullptr;
    }
    if (plan.isReshapeMode && plan.exposeReshape &&
        (targetReshape.UpdateInputDesc(0, plan.biasDesc) != GRAPH_SUCCESS ||
         targetReshape.UpdateInputDesc(1, plan.shapeDesc) != GRAPH_SUCCESS ||
         targetReshape.UpdateOutputDesc(0, plan.reshapeOutputDesc) != GRAPH_SUCCESS)) {
        return nullptr;
    }
    return replacement;
}

REG_FUSION_PASS(BiasaddConvFusionPass).Stage(CustomPassStage::kCompatibleInherited);

} // ops 命名空间
