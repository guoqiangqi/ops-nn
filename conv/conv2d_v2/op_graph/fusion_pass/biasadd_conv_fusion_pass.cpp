/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms of
 * the CANN Open Software License Agreement Version 2.0.
 */

/*! \file biasadd_conv_fusion_pass.cpp
 *  \brief Fuse Conv + Add/BiasAdd into a Conv with a bias input.
 */
#include "biasadd_conv_fusion_pass.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "common/inc/error_util.h"
#include "compliant_node_builder.h"
#include "conv/common/op_graph/fusion_pass/conv_fusion_utils_pass.h"
#include "es_math_ops.h"
#include "es_nn_ops.h"
#include "ge/ge_utils.h"
#include "graph/attr_value.h"
#include "platform/platform_info.h"

using namespace ge;
using namespace fe;
using namespace fusion;

namespace Ops {
using namespace NN;
using namespace Conv;
using namespace BiasaddConvFusion;

namespace {

/**
 * @brief 判断节点的指定输入是否为 Const 候选。
 * @details 依次检查源节点类型：Const 直接返回 true；Data 类型再查看其父节点是否为 Const，
 *          或尝试读取 Const 数据。其余类型返回 false。
 * @param[in] consumer     被检查的消费者节点。
 * @param[in] inputIndex   输入端口索引。
 * @return 是 Const 候选返回 true，否则返回 false。
 */
bool IsConstCandidate(const GNode &consumer, int32_t inputIndex)
{
    const auto source = consumer.GetInDataNodesAndPortIndexs(inputIndex).first;
    AscendString sourceType;
    source->GetType(sourceType);
    if (sourceType == "Const") {
        return true;
    }
    if (sourceType != "Data") {
        return false;
    }
    const auto parent = source->GetInDataNodesAndPortIndexs(0).first;
    if (parent != nullptr) {
        AscendString parentType;
        parent->GetType(parentType);
        return parentType == "Const";
    }
    Tensor tensor;
    const auto status = consumer.GetInputConstData(inputIndex, tensor);
    return status != GRAPH_NODE_WITHOUT_CONST_INPUT;
}

/**
 * @brief 将 Const bias 的原始 shape 归一化为一维。
 * @details 分两种情况处理：
 *          - 一维 shape：对 Conv2D/DepthwiseConv2D 校验通道维度与 Conv 输出 Cout 是否匹配。
 *          - 多维 shape：要求至少 4 个维度为 1，取最后一个非 1 维度作为归一化结果。
 * @param[in] convOutputDesc  Conv 输出的 TensorDesc，用于获取输出 shape 和 format。
 * @param[in] biasDesc        bias 的 TensorDesc，包含待归一化的原始 shape。
 * @param[in] convType        Conv 算子类型字符串。
 * @param[out] normalizedShape 归一化后的一维 shape。
 * @return 归一化成功返回 true，shape 不满足融合要求返回 false。
 */
bool NormalizeConstShape(const TensorDesc &convOutputDesc, const TensorDesc &biasDesc,
    const AscendString &convType, std::vector<int64_t> &normalizedShape)
{
    const auto dims = biasDesc.GetShape().GetDims();
    if (dims.empty()) {
        return false;
    }
    if (dims.size() == 1U) {
        const auto outputDims = convOutputDesc.GetOriginShape().GetDims();
        if (convType == "Conv2D" || convType == "DepthwiseConv2D") {
            size_t channelIndex = 0U;
            if (convOutputDesc.GetOriginFormat() == FORMAT_NCHW) {
                channelIndex = 1U;
            } else if (convOutputDesc.GetOriginFormat() == FORMAT_NHWC) {
                channelIndex = 3U;
            } else if (convOutputDesc.GetOriginFormat() == FORMAT_HWCN) {
                channelIndex = 2U;
            } else {
                return false;
            }
            if (channelIndex >= outputDims.size() || dims[0] != outputDims[channelIndex]) {
                return false;
            }
        }
        normalizedShape = dims;
        return true;
    }
    int64_t oneCount = 0;
    int64_t lastNonOne = 1;
    for (const auto dim : dims) {
        if (dim == -1 || dim == -2) {
            return false;
        }
        if (dim == 1) {
            ++oneCount;
        } else {
            lastNonOne = dim;
        }
    }
    if (oneCount < 4) {
        return false;
    }
    normalizedShape = {lastNonOne};
    return true;
}

/**
 * @brief 检查 Conv 是否已有 bias 输入。
 * @param[in] conv  待检查的 Conv 节点。
 * @return Conv 无 bias（可融合）返回 true，已有 bias 返回 false。
 */
bool CheckExistingConvBias(const GNode &conv)
{
    return conv.GetInDataNodesAndPortIndexs(BIAS_INPUT).first == nullptr;
}

/**
 * @brief 检查 Variable 类型 bias 是否满足融合条件。
 * @details Variable bias 仅在 Add 节点类型为 BiasAdd 时允许融合。
 * @param[in] addNode  Add/BiasAdd 节点。
 * @return 满足融合条件返回 true，否则返回 false。
 */
bool CheckVariableBias(const GNode &addNode)
{
    const auto source = addNode.GetInDataNodesAndPortIndexs(1).first;
    AscendString sourceType;
    AscendString addType;
    source->GetType(sourceType);
    addNode.GetType(addType);
    FUSION_PASS_CHECK(sourceType != "Variable" || addType != "BiasAdd",
        OP_LOGD(FUSION_NAME, "Variable bias only supports BiasAdd, no fusion."), return false);
    return true;
}

/**
 * @brief 检查 Const 类型 bias 是否满足融合条件。
 * @details 验证 bias 是 Const 候选，读取 Const 数据，并通过 NormalizeConstShape
 *          校验 shape、Cout 和 format 是否符合融合要求。
 * @param[in] conv      Conv 节点，用于获取输出 desc。
 * @param[in] addNode   Add/BiasAdd 节点，bias 的消费者。
 * @param[in] convType  Conv 算子类型字符串。
 * @return 满足融合条件返回 true，否则返回 false。
 */
bool CheckConstBias(const GNode &conv, const GNode &addNode, const AscendString &convType)
{
    FUSION_PASS_CHECK(!IsConstCandidate(addNode, 1),
        OP_LOGD(FUSION_NAME, "Bias is not a Const candidate, no fusion."), return false);
    Tensor tensor;
    TensorDesc convOutputDesc;
    FUSION_PASS_CHECK(addNode.GetInputConstData(1, tensor) != GRAPH_SUCCESS,
        OP_LOGE(FUSION_NAME, "Get Const bias data failed."), return false);
    FUSION_PASS_CHECK(conv.GetOutputDesc(0, convOutputDesc) != GRAPH_SUCCESS,
        OP_LOGE(FUSION_NAME, "Get Conv output desc for Const bias failed."), return false);
    std::vector<int64_t> normalizedShape;
    FUSION_PASS_CHECK(!NormalizeConstShape(convOutputDesc, tensor.GetTensorDesc(), convType, normalizedShape),
        OP_LOGD(FUSION_NAME, "Const bias shape, Cout or format does not meet fusion requirements."), return false);
    return true;
}

/**
 * @brief 检查 Placeholder（Data 类型非 Const）bias 是否满足融合条件。
 * @details 依次检查：FixPipe 支持、非 Conv3D、非 Const 候选、直接 Data 类型、
 *          一维 shape 且维度已知。全部通过才允许融合。
 * @param[in] conv           Conv 节点。
 * @param[in] addNode        Add/BiasAdd 节点。
 * @param[in] convType       Conv 算子类型字符串。
 * @param[in] supportsFixPipe 当前平台是否支持 FixPipe。
 * @return 满足融合条件返回 true，否则返回 false。
 */
bool CheckPlaceholderBias(const GNode &conv, const GNode &addNode, const AscendString &convType,
    bool supportsFixPipe)
{
    const auto source = addNode.GetInDataNodesAndPortIndexs(1).first;
    FUSION_PASS_CHECK(!supportsFixPipe, OP_LOGD(FUSION_NAME, "FixPipe is not supported, no Placeholder fusion."),
        return false);
    FUSION_PASS_CHECK(convType == "Conv3D", OP_LOGD(FUSION_NAME, "Conv3D does not support Placeholder fusion."),
        return false);
    FUSION_PASS_CHECK(IsConstCandidate(addNode, 1),
        OP_LOGD(FUSION_NAME, "Placeholder bias is a Const candidate, no fusion."), return false);
    AscendString sourceType;
    TensorDesc desc;
    source->GetType(sourceType);
    FUSION_PASS_CHECK(sourceType != "Data",
        OP_LOGD(FUSION_NAME, "Placeholder bias is not direct Data, no fusion."), return false);
    FUSION_PASS_CHECK(source->GetOutputDesc(0, desc) != GRAPH_SUCCESS,
        OP_LOGE(FUSION_NAME, "Get Placeholder bias output desc failed."), return false);
    const auto dims = desc.GetShape().GetDims();
    FUSION_PASS_CHECK(dims.size() != 1U,
        OP_LOGD(FUSION_NAME, "Placeholder bias rank is not one, no fusion."), return false);
    FUSION_PASS_CHECK(dims[0] == -1 || dims[0] == -2,
        OP_LOGD(FUSION_NAME, "Placeholder bias has unknown dimension, no fusion."), return false);
    return true;
}

/**
 * @brief 检查 R 模式下 Reshape 路径的 bias 是否满足融合条件。
 * @details 验证 bias 输入（index 0）是 Const 候选、shape 输入（index 1）不是 Const 候选，
 *          读取 Const 数据，并检查 bias 维度为一维、dtype 为 FP16 或 FP32。
 * @param[in] reshape  Reshape 节点。
 * @return 满足融合条件返回 true，否则返回 false。
 */
bool CheckReshapeBias(const GNode &reshape)
{
    FUSION_PASS_CHECK(!IsConstCandidate(reshape, 0),
        OP_LOGD(FUSION_NAME, "Reshape bias is not a Const candidate, no fusion."), return false);
    FUSION_PASS_CHECK(IsConstCandidate(reshape, 1),
        OP_LOGD(FUSION_NAME, "Reshape shape is an additional Const candidate, no fusion."), return false);
    Tensor tensor;
    TensorDesc reshapeInputDesc;
    FUSION_PASS_CHECK(reshape.GetInputConstData(0, tensor) != GRAPH_SUCCESS,
        OP_LOGE(FUSION_NAME, "Get Reshape bias Const data failed."), return false);
    if (reshape.GetInputDesc(0, reshapeInputDesc) != GRAPH_SUCCESS ||
        reshapeInputDesc.GetShape().GetDims().empty()) {
        const auto source = reshape.GetInDataNodesAndPortIndexs(0).first;
        FUSION_PASS_CHECK(source->GetOutputDesc(0, reshapeInputDesc) != GRAPH_SUCCESS,
            OP_LOGE(FUSION_NAME, "Get Reshape bias input desc failed."), return false);
    }
    const auto dims = reshapeInputDesc.GetShape().GetDims();
    TensorDesc biasOutputDesc;
    const auto biasSource = reshape.GetInDataNodesAndPortIndexs(0).first;
    FUSION_PASS_CHECK(biasSource->GetOutputDesc(0, biasOutputDesc) != GRAPH_SUCCESS,
        OP_LOGE(FUSION_NAME, "Get Reshape bias source output desc failed."), return false);
    const auto dtype = biasOutputDesc.GetDataType();
    FUSION_PASS_CHECK(dims.size() != 1U,
        OP_LOGD(FUSION_NAME, "Reshape bias rank is not one, no fusion."), return false);
    FUSION_PASS_CHECK(dtype != DT_FLOAT16 && dtype != DT_FLOAT,
        OP_LOGD(FUSION_NAME, "Reshape bias dtype is not FP16 or FP32, no fusion."), return false);
    return true;
}

/**
 * @brief 查询当前平台信息。
 * @param[out] platformInfo  输出的平台信息。
 * @return 查询成功返回 true，失败返回 false。
 */
bool QueryPlatform(PlatformInfo &platformInfo)
{
    OptionalInfo optionalInfo;
    FUSION_PASS_CHECK(
        PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS,
        OP_LOGE(FUSION_NAME, "Get platform info failed."), return false);
    return true;
}

/**
 * @brief 判断当前平台是否支持 FixPipe（Intrinsic_fix_pipe_l0c2out）。
 * @param[in] platformInfo  平台信息。
 * @return 支持 FixPipe 返回 true，否则返回 false。
 */
bool SupportsFixPipe(const PlatformInfo &platformInfo)
{
    return platformInfo.ai_core_intrinsic_dtype_map.find(INTRINSIC_FIX_PIPE_L0C2OUT) !=
        platformInfo.ai_core_intrinsic_dtype_map.end();
}

/**
 * @brief 构建一个 Conv 类型的图节点（Pattern 和 Replacement 共用）。
 * @details 通过 CompliantNodeBuilder 定义 Conv 的 IR：2 个必需输入（x, filter）、
 *          1 个可选输入（bias）、1 个输出（y），以及 strides/pads 等属性。
 *          DepthwiseConv2D 不包含 groups 属性。
 * @param[in] graph  目标图指针。
 * @param[in] type   算子类型字符串（如 "Conv2D"、"Conv3D"）。
 * @param[in] name   节点名称。
 * @return 构建完成的 GNode。
 */
GNode BuildConvNode(Graph *graph, const char_t *type, const char_t *name)
{
    std::vector<es::CompliantNodeBuilder::IrAttrDef> attrs = {
        {"strides", es::CompliantNodeBuilder::kEsAttrRequired, "ListInt", AttrValue()},
        {"pads", es::CompliantNodeBuilder::kEsAttrRequired, "ListInt", AttrValue()},
        {"dilations", es::CompliantNodeBuilder::kEsAttrOptional, "ListInt", AttrValue()},
        {"data_format", es::CompliantNodeBuilder::kEsAttrOptional, "String", AttrValue()},
        {"offset_x", es::CompliantNodeBuilder::kEsAttrOptional, "Int", AttrValue()},
        {"_op_impl_mode_enum", es::CompliantNodeBuilder::kEsAttrOptional, "Int", AttrValue()},
        {"padding", es::CompliantNodeBuilder::kEsAttrOptional, "String", AttrValue()},
        {"auto_pad", es::CompliantNodeBuilder::kEsAttrOptional, "String", AttrValue()}
    };
    if (AscendString(type) != "DepthwiseConv2D") {
        attrs.push_back({"groups", es::CompliantNodeBuilder::kEsAttrOptional, "Int", AttrValue()});
    }
    return es::CompliantNodeBuilder(graph)
        .OpType(type).Name(name)
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"filter", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputOptional, ""}})
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .IrDefAttrs(std::move(attrs)).Build();
}

/**
 * @brief 构建一个 Add 或 BiasAdd 类型的图节点（Pattern 用）。
 * @param[in] graph  目标图指针。
 * @param[in] type   "BiasAdd" 构建 BiasAdd 节点，其他构建 Add 节点。
 * @return 构建完成的 GNode。
 */
GNode BuildAddNode(Graph *graph, const std::string &type)
{
    if (type == "BiasAdd") {
        return es::CompliantNodeBuilder(graph)
            .OpType("BiasAdd").Name("BiasAdd_pattern")
            .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                {"bias", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
            .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
            .IrDefAttrs({{"data_format", es::CompliantNodeBuilder::kEsAttrOptional, "String", AttrValue()}})
            .Build();
    }
    return es::CompliantNodeBuilder(graph)
        .OpType("Add").Name("Add_pattern")
        .IrDefInputs({{"x1", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"x2", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
}

/**
 * @brief 构建一个 Reshape 类型的图节点（Pattern 和 Replacement 共用）。
 * @param[in] graph  目标图指针。
 * @param[in] name   节点名称。
 * @return 构建完成的 GNode。
 */
GNode BuildReshapeNode(Graph *graph, const std::string &name)
{
    return es::CompliantNodeBuilder(graph)
        .OpType("Reshape").Name(name.c_str())
        .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"shape", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .IrDefAttrs({{"axis", es::CompliantNodeBuilder::kEsAttrOptional, "Int", AttrValue()},
            {"num_axes", es::CompliantNodeBuilder::kEsAttrOptional, "Int", AttrValue()}}).Build();
}

/**
 * @brief 在 Pattern 图中构建 Conv 节点并连接 x、filter 输入边。
 * @param[in,out] builder  ES 图构建器，用于获取底层 Graph。
 * @param[in] x            x 输入的 TensorHolder。
 * @param[in] filter       filter 输入的 TensorHolder。
 * @param[in] type         Conv 算子类型字符串。
 * @return Conv 输出端口的 TensorHolder。
 */
es::EsTensorHolder BuildPatternConv(es::EsGraphBuilder &builder, const es::EsTensorHolder &x,
    const es::EsTensorHolder &filter, const std::string &type)
{
    Graph *graph = builder.GetCGraphBuilder()->GetGraph();
    const std::string convName = type + "_pattern";
    GNode conv = BuildConvNode(graph, type.c_str(), convName.c_str());
    es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), conv, 0);
    es::AddEdgeAndUpdatePeerDesc(*graph, *filter.GetProducer(), filter.GetProducerOutIndex(), conv, 1);
    return es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(conv, 0));
}

/**
 * @brief 构建普通模式（Conv + Add/BiasAdd）的匹配 Pattern。
 * @details 创建 x、filter、bias 三个输入，构建 Conv 节点连接 x 和 filter，
 *          构建 Add/BiasAdd 节点连接 Conv 输出和 bias，最终捕获 Conv 和 Add 输出节点。
 * @param[in] convType  Conv 算子类型字符串。
 * @param[in] addType   "Add" 或 "BiasAdd"。
 * @return 构建完成的 Pattern。
 */
PatternUniqPtr MakeOrdinaryPattern(const std::string &convType, const std::string &addType)
{
    es::EsGraphBuilder builder((std::string(FUSION_NAME) + "_" + convType + "_" + addType).c_str());
    auto x = builder.CreateInput(0);
    auto filter = builder.CreateInput(1);
    auto bias = builder.CreateInput(2);
    auto convOutput = BuildPatternConv(builder, x, filter, convType);
    Graph *graph = builder.GetCGraphBuilder()->GetGraph();
    GNode addNode = BuildAddNode(graph, addType);
    es::AddEdgeAndUpdatePeerDesc(*graph, *convOutput.GetProducer(), convOutput.GetProducerOutIndex(), addNode, 0);
    es::AddEdgeAndUpdatePeerDesc(*graph, *bias.GetProducer(), bias.GetProducerOutIndex(), addNode, 1);
    auto output = es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(addNode, 0));
    auto patternGraph = builder.BuildAndReset({output});
    auto pattern = std::make_unique<Pattern>(std::move(*patternGraph));
    pattern->CaptureTensor({*convOutput.GetProducer(), 0});
    pattern->CaptureTensor({*output.GetProducer(), 0});
    return pattern;
}

/**
 * @brief 构建 R 模式（Conv3D + Reshape + Add）的匹配 Pattern。
 * @details 创建 x、filter、bias、shape 四个输入，构建 Conv3D → Reshape → Add 拓扑。
 *          - 单输出模式：仅捕获 Add 输出。
 *          - 双输出模式：额外捕获 Reshape 输出，用于旁路场景。
 * @param[in] hasDualOutputs  是否为双输出模式。
 * @return 构建完成的 Pattern。
 */
PatternUniqPtr MakeReshapePattern(bool hasDualOutputs)
{
    const std::string name = std::string(FUSION_NAME) + "_Conv3D_Add_R_" +
        (hasDualOutputs ? "dual_output" : "single_output");
    es::EsGraphBuilder builder(name.c_str());
    auto x = builder.CreateInput(0);
    auto filter = builder.CreateInput(1);
    auto bias = builder.CreateInput(2);
    auto shape = builder.CreateInput(3);
    auto convOutput = BuildPatternConv(builder, x, filter, "Conv3D");
    Graph *graph = builder.GetCGraphBuilder()->GetGraph();
    GNode reshape = BuildReshapeNode(graph, "Reshape_pattern");
    GNode addNode = BuildAddNode(graph, "Add");
    es::AddEdgeAndUpdatePeerDesc(*graph, *bias.GetProducer(), bias.GetProducerOutIndex(), reshape, 0);
    es::AddEdgeAndUpdatePeerDesc(*graph, *shape.GetProducer(), shape.GetProducerOutIndex(), reshape, 1);
    es::AddEdgeAndUpdatePeerDesc(*graph, *convOutput.GetProducer(), convOutput.GetProducerOutIndex(), addNode, 0);
    es::AddEdgeAndUpdatePeerDesc(*graph, reshape, 0, addNode, 1);
    auto reshapeOutput = es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(reshape, 0));
    auto addOutput = es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(addNode, 0));
    std::vector<es::EsTensorHolder> outputs = {addOutput};
    if (hasDualOutputs) {
        outputs.emplace_back(reshapeOutput);
    }
    auto patternGraph = builder.BuildAndReset(outputs);
    auto pattern = std::make_unique<Pattern>(std::move(*patternGraph));
    pattern->CaptureTensor({*convOutput.GetProducer(), 0});
    pattern->CaptureTensor({addNode, 0});
    pattern->CaptureTensor({reshape, 0});
    return pattern;
}

/**
 * @brief 从源节点拷贝单个属性到目标节点。
 * @param[in] source    源节点。
 * @param[out] target   目标节点。
 * @param[in] name      属性名称。
 * @param[in] required  是否为必需属性；必需属性缺失时报错并返回 false。
 * @return 拷贝成功返回 true，必需属性缺失或设置失败返回 false。
 */
bool CopyAttr(const GNode &source, GNode &target, const char *name, bool required)
{
    AttrValue value;
    const auto status = source.GetAttr(AscendString(name), value);
    if (status != GRAPH_SUCCESS) {
        if (required) {
            OP_LOGE(FUSION_NAME, "Get required attribute %s failed.", name);
        }
        return !required;
    }
    FUSION_PASS_CHECK(target.SetAttr(AscendString(name), value) != GRAPH_SUCCESS,
        OP_LOGE(FUSION_NAME, "Set attribute %s failed.", name), return false);
    return true;
}

/**
 * @brief 从源 Conv 节点拷贝全部 Conv 属性到目标节点。
 * @details 必需属性：strides、pads；可选属性：dilations、data_format、offset_x、
 *          _op_impl_mode_enum、padding、auto_pad；DepthwiseConv2D 不拷贝 groups。
 * @param[in] source    源 Conv 节点。
 * @param[out] target   目标节点。
 * @param[in] convType  Conv 算子类型，用于判断是否跳过 groups。
 * @return 全部拷贝成功返回 true，否则返回 false。
 */
bool CopyConvAttrs(const GNode &source, GNode &target, const AscendString &convType)
{
    FUSION_PASS_CHECK_NOLOG(!CopyAttr(source, target, "strides", true), return false);
    FUSION_PASS_CHECK_NOLOG(!CopyAttr(source, target, "pads", true), return false);
    const std::vector<const char *> optionalAttrs = {"dilations", "data_format", "offset_x",
        "_op_impl_mode_enum", "padding", "auto_pad"};
    for (const auto *attr : optionalAttrs) {
        FUSION_PASS_CHECK_NOLOG(!CopyAttr(source, target, attr, false), return false);
    }
    FUSION_PASS_CHECK_NOLOG(convType != "DepthwiseConv2D" && !CopyAttr(source, target, "groups", false),
        return false);
    return true;
}

/**
 * @brief 从源 Reshape 节点拷贝 axis 和 num_axes 属性到目标节点。
 * @param[in] source   源 Reshape 节点。
 * @param[out] target  目标节点。
 * @return 拷贝成功返回 true，否则返回 false。
 */
bool CopyReshapeAttrs(const GNode &source, GNode &target)
{
    FUSION_PASS_CHECK_NOLOG(!CopyAttr(source, target, "axis", false), return false);
    FUSION_PASS_CHECK_NOLOG(!CopyAttr(source, target, "num_axes", false), return false);
    return true;
}

/**
 * @brief 在替换图中构建旁路 Reshape 节点（R 双输出模式）。
 * @details 获取源 Reshape 输出 desc，构建目标 Reshape 节点，连接 bias 和 shape 边，
 *          拷贝属性，设置输出 desc，并将输出加入替换图输出列表。
 * @param[in,out] builder          ES 图构建器。
 * @param[in] source               源 Reshape 节点。
 * @param[in] boundaryTensors      边界输入 TensorHolder 列表（index 2=bias, 3=shape）。
 * @param[in,out] outputs          替换图输出列表，追加 Reshape 输出。
 * @param[out] target              构建的目标 Reshape 节点。
 * @return 构建成功返回 true，否则返回 false。
 */
bool BuildReshapeReplacement(es::EsGraphBuilder &builder, const GNode &source,
    const std::vector<es::EsTensorHolder> &boundaryTensors, std::vector<es::EsTensorHolder> &outputs,
    GNode &target)
{
    TensorDesc outputDesc;
    FUSION_PASS_CHECK(source.GetOutputDesc(0, outputDesc) != GRAPH_SUCCESS,
        OP_LOGE(FUSION_NAME, "Get source Reshape output desc failed."), return false);
    Graph *graph = builder.GetCGraphBuilder()->GetGraph();
    target = BuildReshapeNode(graph, "BiasaddConvFusionReshape");
    es::AddEdgeAndUpdatePeerDesc(*graph, *boundaryTensors[2].GetProducer(),
        boundaryTensors[2].GetProducerOutIndex(), target, 0);
    es::AddEdgeAndUpdatePeerDesc(*graph, *boundaryTensors[3].GetProducer(),
        boundaryTensors[3].GetProducerOutIndex(), target, 1);
    FUSION_PASS_CHECK_NOLOG(!CopyReshapeAttrs(source, target), return false);
    FUSION_PASS_CHECK(target.UpdateOutputDesc(0, outputDesc) != GRAPH_SUCCESS,
        OP_LOGE(FUSION_NAME, "Update replacement Reshape output desc failed."), return false);
    outputs.emplace_back(builder.GetCGraphBuilder()->GetTensorHolderFromNode(target, 0));
    return true;
}

/**
 * @brief 恢复目标 Conv 节点的输入和输出 TensorDesc（InferShape 前调用）。
 * @details 使用原始 desc 设置 target 的 input0(x)、input1(filter)、input2(bias) 和 output0。
 *          bias desc 根据 normalizedShape 调整 shape，format 取 x 的主格式。
 * @param[out] target           目标 Conv 节点。
 * @param[in] inputDescs        边界输入 desc 列表。
 * @param[in] outputDesc        Conv 输出 desc。
 * @param[in] normalizedShape   归一化的 bias shape，为空时不调整。
 * @return 全部设置成功返回 true，否则返回 false。
 */
bool RestoreConvDescs(GNode &target, const std::vector<TensorDesc> &inputDescs, const TensorDesc &outputDesc,
    const std::vector<int64_t> &normalizedShape)
{
    TensorDesc biasDesc = inputDescs[2];
    if (!normalizedShape.empty()) {
        biasDesc.SetShape(Shape(normalizedShape));
        biasDesc.SetOriginShape(Shape(normalizedShape));
    }
    biasDesc.SetFormat(static_cast<Format>(GetPrimaryFormat(inputDescs[0].GetFormat())));
    biasDesc.SetOriginFormat(inputDescs[0].GetOriginFormat());
    FUSION_PASS_CHECK(target.UpdateInputDesc(0, inputDescs[0]) != GRAPH_SUCCESS,
        OP_LOGE(FUSION_NAME, "Update target Conv input0 desc failed."), return false);
    FUSION_PASS_CHECK(target.UpdateInputDesc(1, inputDescs[1]) != GRAPH_SUCCESS,
        OP_LOGE(FUSION_NAME, "Update target Conv input1 desc failed."), return false);
    FUSION_PASS_CHECK(target.UpdateInputDesc(BIAS_INPUT, biasDesc) != GRAPH_SUCCESS,
        OP_LOGE(FUSION_NAME, "Update target Conv input2 desc failed."), return false);
    FUSION_PASS_CHECK(target.UpdateOutputDesc(0, outputDesc) != GRAPH_SUCCESS,
        OP_LOGE(FUSION_NAME, "Update target Conv output desc failed."), return false);
    return true;
}

/**
 * @brief 从匹配结果创建替换图的边界输入。
 * @details 遍历 SubgraphInput 列表，逐个读取匹配节点的输入 desc，
 *         并通过 builder.CreateInput 创建替换图对应的输入 TensorHolder。
 * @param[in] matchResult     匹配结果。
 * @param[in,out] builder     ES 图构建器。
 * @param[out] inputTensors   创建的输入 TensorHolder 列表。
 * @param[out] inputDescs     对应的 TensorDesc 列表。
 * @return 创建成功返回 true，否则返回 false。
 */
bool CreateReplacementInputs(const std::unique_ptr<MatchResult> &matchResult,
    es::EsGraphBuilder &builder, std::vector<es::EsTensorHolder> &inputTensors,
    std::vector<TensorDesc> &inputDescs)
{
    std::vector<SubgraphInput> boundaryInputs;
    FUSION_PASS_CHECK(matchResult->ToSubgraphBoundary()->GetAllInputs(boundaryInputs) != GRAPH_SUCCESS,
        OP_LOGE(FUSION_NAME, "Get replacement boundary inputs failed."), return false);
    for (size_t index = 0; index < boundaryInputs.size(); ++index) {
        const auto matchedInput = boundaryInputs[index].GetAllInputs().at(0);
        TensorDesc desc;
        FUSION_PASS_CHECK(matchedInput.node.GetInputDesc(matchedInput.index, desc) != GRAPH_SUCCESS,
            OP_LOGE(FUSION_NAME, "Get replacement boundary input desc failed."), return false);
        inputDescs.emplace_back(desc);
        inputTensors.emplace_back(builder.CreateInput(static_cast<int64_t>(index),
            (std::string("input_") + std::to_string(index)).c_str(), desc.GetDataType(), desc.GetFormat(),
            desc.GetShape().GetDims()));
    }
    return true;
}

/**
 * @brief 获取替换阶段 bias 的归一化 shape。
 * @details 若 bias 不是 Const 候选则直接返回（normalizedShape 为空）；
 *          否则读取 Const 数据，通过 NormalizeConstShape 计算归一化 shape。
 * @param[in] conv           Conv 节点。
 * @param[in] biasConsumer   bias 的消费者节点（Add 或 Reshape）。
 * @param[in] biasInputIndex bias 在消费者中的输入索引。
 * @param[in] convType       Conv 算子类型。
 * @param[out] normalizedShape 归一化的 bias shape。
 * @return 成功返回 true，否则返回 false。
 */
bool GetReplacementBiasShape(const GNode &conv, const GNode &biasConsumer, int32_t biasInputIndex,
    const AscendString &convType, std::vector<int64_t> &normalizedShape)
{
    if (!IsConstCandidate(biasConsumer, biasInputIndex)) {
        return true;
    }
    Tensor tensor;
    TensorDesc outputDesc;
    FUSION_PASS_CHECK(biasConsumer.GetInputConstData(biasInputIndex, tensor) != GRAPH_SUCCESS,
        OP_LOGE(FUSION_NAME, "Get replacement Const bias data failed."), return false);
    FUSION_PASS_CHECK(conv.GetOutputDesc(0, outputDesc) != GRAPH_SUCCESS,
        OP_LOGE(FUSION_NAME, "Get original Conv output desc for replacement bias failed."), return false);
    FUSION_PASS_CHECK(!NormalizeConstShape(outputDesc, tensor.GetTensorDesc(), convType, normalizedShape),
        OP_LOGE(FUSION_NAME, "Normalize replacement bias shape failed."), return false);
    return true;
}

/**
 * @brief 在替换图中构建目标 Conv 节点并连接边界输入边。
 * @details 从源 Conv 获取类型和名称，构建目标 Conv 节点，
 *          连接 boundaryTensors[0](x)、[1](filter)、[2](bias) 三条输入边，
 *          并拷贝全部 Conv 属性。
 * @param[in,out] graph          目标图。
 * @param[in] source             源 Conv 节点。
 * @param[in] boundaryTensors    边界输入 TensorHolder 列表。
 * @param[out] target            构建的目标 Conv 节点。
 * @return 构建成功返回 true，否则返回 false。
 */
bool BuildTargetConv(Graph &graph, const GNode &source, const std::vector<es::EsTensorHolder> &boundaryTensors,
    GNode &target)
{
    AscendString convType;
    AscendString convName;
    source.GetType(convType);
    source.GetName(convName);
    target = BuildConvNode(&graph, convType.GetString(), convName.GetString());
    es::AddEdgeAndUpdatePeerDesc(graph, *boundaryTensors[0].GetProducer(),
        boundaryTensors[0].GetProducerOutIndex(), target, 0);
    es::AddEdgeAndUpdatePeerDesc(graph, *boundaryTensors[1].GetProducer(),
        boundaryTensors[1].GetProducerOutIndex(), target, 1);
    es::AddEdgeAndUpdatePeerDesc(graph, *boundaryTensors[2].GetProducer(),
        boundaryTensors[2].GetProducerOutIndex(), target, BIAS_INPUT);
    FUSION_PASS_CHECK_NOLOG(!CopyConvAttrs(source, target, convType), return false);
    return true;
}

/**
 * @brief 恢复目标 Conv 的 TensorDesc（InferShape 前调用）。
 * @details 获取 Conv 类型和输出 desc，计算 bias 归一化 shape，
 *          调用 RestoreConvDescs 设置 target 的全部输入和输出 desc。
 * @param[in] conv            源 Conv 节点。
 * @param[in] biasConsumer    bias 消费者节点。
 * @param[in] biasInputIndex  bias 输入索引。
 * @param[in] inputDescs      边界输入 desc 列表。
 * @param[out] target         目标 Conv 节点。
 * @return 恢复成功返回 true，否则返回 false。
 */
bool RestoreReplacementDescs(const GNode &conv, const GNode &biasConsumer, int32_t biasInputIndex,
    const std::vector<TensorDesc> &inputDescs, GNode &target)
{
    AscendString convType;
    TensorDesc outputDesc;
    std::vector<int64_t> normalizedShape;
    conv.GetType(convType);
    FUSION_PASS_CHECK(conv.GetOutputDesc(0, outputDesc) != GRAPH_SUCCESS,
        OP_LOGE(FUSION_NAME, "Get original Conv output desc failed."), return false);
    FUSION_PASS_CHECK_NOLOG(!GetReplacementBiasShape(conv, biasConsumer, biasInputIndex, convType, normalizedShape),
        return false);
    FUSION_PASS_CHECK_NOLOG(!RestoreConvDescs(target, inputDescs, outputDesc, normalizedShape), return false);
    return true;
}

/**
 * @brief InferShape 后恢复普通模式下目标 Conv 和 bias 源节点的 TensorDesc。
 * @details 获取 Conv 输出 desc 和 Add 输入 desc，计算 bias 归一化 shape（为空时回退到源 desc shape），
 *          更新 bias 源节点输出 desc（shape + format），再设置 target Conv 的全部输入和输出 desc。
 * @param[in] conv        源 Conv 节点。
 * @param[in] addNode     Add/BiasAdd 节点。
 * @param[out] biasSource bias 源节点，更新其输出 desc。
 * @param[in] inputDescs  边界输入 desc 列表。
 * @param[out] target     目标 Conv 节点。
 * @return 恢复成功返回 true，否则返回 false。
 */
bool RestoreOrdinaryDescs(const GNode &conv, const GNode &addNode, GNode &biasSource,
    const std::vector<TensorDesc> &inputDescs, GNode &target)
{
    AscendString convType;
    TensorDesc outputDesc;
    TensorDesc addInputDesc;
    TensorDesc sourceDesc;
    std::vector<int64_t> biasShape;
    conv.GetType(convType);
    FUSION_PASS_CHECK(conv.GetOutputDesc(0, outputDesc) != GRAPH_SUCCESS,
        OP_LOGE(FUSION_NAME, "Get original Conv output desc failed."), return false);
    FUSION_PASS_CHECK(addNode.GetInputDesc(0, addInputDesc) != GRAPH_SUCCESS,
        OP_LOGE(FUSION_NAME, "Get original Add input desc failed."), return false);
    FUSION_PASS_CHECK(biasSource.GetOutputDesc(0, sourceDesc) != GRAPH_SUCCESS,
        OP_LOGE(FUSION_NAME, "Get original bias output desc failed."), return false);
    FUSION_PASS_CHECK_NOLOG(!GetReplacementBiasShape(conv, addNode, 1, convType, biasShape), return false);
    if (biasShape.empty()) {
        biasShape = sourceDesc.GetShape().GetDims();
    }
    FUSION_PASS_CHECK(biasShape.empty(), OP_LOGE(FUSION_NAME, "Replacement bias shape is empty."), return false);
    sourceDesc.SetShape(Shape(biasShape));
    sourceDesc.SetOriginShape(Shape(biasShape));
    sourceDesc.SetFormat(static_cast<Format>(GetPrimaryFormat(addInputDesc.GetFormat())));
    sourceDesc.SetOriginFormat(addInputDesc.GetOriginFormat());
    FUSION_PASS_CHECK(biasSource.UpdateOutputDesc(0, sourceDesc) != GRAPH_SUCCESS,
        OP_LOGE(FUSION_NAME, "Update bias source output desc failed."), return false);
    TensorDesc targetBiasDesc = sourceDesc;
    targetBiasDesc.SetOriginFormat(inputDescs[0].GetOriginFormat());
    FUSION_PASS_CHECK(target.UpdateInputDesc(0, inputDescs[0]) != GRAPH_SUCCESS,
        OP_LOGE(FUSION_NAME, "Update target Conv input0 desc failed."), return false);
    FUSION_PASS_CHECK(target.UpdateInputDesc(1, inputDescs[1]) != GRAPH_SUCCESS,
        OP_LOGE(FUSION_NAME, "Update target Conv input1 desc failed."), return false);
    FUSION_PASS_CHECK(target.UpdateInputDesc(BIAS_INPUT, targetBiasDesc) != GRAPH_SUCCESS,
        OP_LOGE(FUSION_NAME, "Update target Conv input2 desc failed."), return false);
    FUSION_PASS_CHECK(target.UpdateOutputDesc(0, outputDesc) != GRAPH_SUCCESS,
        OP_LOGE(FUSION_NAME, "Update target Conv output desc failed."), return false);
    return true;
}

/**
 * @brief InferShape 后恢复 R 模式下目标 Conv 和 bias 源节点的 TensorDesc。
 * @details 与 RestoreOrdinaryDescs 逻辑一致，区别在于 bias 源来自 Reshape 的 input0 而非 Add 的 input1，
 *          且 GetReplacementBiasShape 的输入索引为 0。
 * @param[in] conv       源 Conv 节点。
 * @param[in] addNode    Add 节点。
 * @param[in] reshape    源 Reshape 节点。
 * @param[in] inputDescs 边界输入 desc 列表。
 * @param[out] target    目标 Conv 节点。
 * @return 恢复成功返回 true，否则返回 false。
 */
bool RestoreReshapeDescs(const GNode &conv, const GNode &addNode, const GNode &reshape,
    const std::vector<TensorDesc> &inputDescs, GNode &target)
{
    const auto biasSource = reshape.GetInDataNodesAndPortIndexs(0).first;
    AscendString convType;
    TensorDesc outputDesc;
    TensorDesc addInputDesc;
    TensorDesc sourceDesc;
    std::vector<int64_t> biasShape;
    conv.GetType(convType);
    FUSION_PASS_CHECK(conv.GetOutputDesc(0, outputDesc) != GRAPH_SUCCESS,
        OP_LOGE(FUSION_NAME, "Get original Conv output desc failed."), return false);
    FUSION_PASS_CHECK(addNode.GetInputDesc(0, addInputDesc) != GRAPH_SUCCESS,
        OP_LOGE(FUSION_NAME, "Get original Add input desc failed."), return false);
    FUSION_PASS_CHECK(biasSource->GetOutputDesc(0, sourceDesc) != GRAPH_SUCCESS,
        OP_LOGE(FUSION_NAME, "Get original Reshape bias output desc failed."), return false);
    FUSION_PASS_CHECK_NOLOG(!GetReplacementBiasShape(conv, reshape, 0, convType, biasShape), return false);
    if (biasShape.empty()) {
        biasShape = sourceDesc.GetShape().GetDims();
    }
    FUSION_PASS_CHECK(biasShape.empty(), OP_LOGE(FUSION_NAME, "Replacement bias shape is empty."), return false);
    sourceDesc.SetShape(Shape(biasShape));
    sourceDesc.SetOriginShape(Shape(biasShape));
    sourceDesc.SetFormat(static_cast<Format>(GetPrimaryFormat(addInputDesc.GetFormat())));
    sourceDesc.SetOriginFormat(addInputDesc.GetOriginFormat());
    FUSION_PASS_CHECK(biasSource->UpdateOutputDesc(0, sourceDesc) != GRAPH_SUCCESS,
        OP_LOGE(FUSION_NAME, "Update bias source output desc failed."), return false);
    TensorDesc targetBiasDesc = sourceDesc;
    targetBiasDesc.SetOriginFormat(inputDescs[0].GetOriginFormat());
    FUSION_PASS_CHECK(target.UpdateInputDesc(0, inputDescs[0]) != GRAPH_SUCCESS,
        OP_LOGE(FUSION_NAME, "Update target Conv input0 desc failed."), return false);
    FUSION_PASS_CHECK(target.UpdateInputDesc(1, inputDescs[1]) != GRAPH_SUCCESS,
        OP_LOGE(FUSION_NAME, "Update target Conv input1 desc failed."), return false);
    FUSION_PASS_CHECK(target.UpdateInputDesc(BIAS_INPUT, targetBiasDesc) != GRAPH_SUCCESS,
        OP_LOGE(FUSION_NAME, "Update target Conv input2 desc failed."), return false);
    FUSION_PASS_CHECK(target.UpdateOutputDesc(0, outputDesc) != GRAPH_SUCCESS,
        OP_LOGE(FUSION_NAME, "Update target Conv output desc failed."), return false);
    return true;
}

/**
 * @brief 从匹配结果中读取模式信息和关键节点。
 * @details 根据 pattern 名称判断是否为 R 双输出/单输出模式，
 *          并通过 capture 索引获取 Conv 和 Add 节点。
 * @param[in] matchResult    匹配结果。
 * @param[out] hasDualOutputs 是否为 R 双输出模式。
 * @param[out] isReshapeMode  是否为 R 模式（含单输出和双输出）。
 * @param[out] conv           捕获的 Conv 节点。
 * @param[out] addNode        捕获的 Add 节点。
 */
void ReadMatchInfo(const std::unique_ptr<MatchResult> &matchResult,
    bool &hasDualOutputs, bool &isReshapeMode, GNode &conv, GNode &addNode)
{
    AscendString patternName;
    matchResult->GetPatternGraph().GetName(patternName);
    hasDualOutputs = patternName == RESHAPE_DUAL_OUTPUT_PATTERN.c_str();
    isReshapeMode = hasDualOutputs || patternName == RESHAPE_SINGLE_OUTPUT_PATTERN.c_str();
    NodeIo convOutput;
    NodeIo addOutput;
    matchResult->GetCapturedTensor(CONV_CAPTURE, convOutput);
    matchResult->GetCapturedTensor(ADD_CAPTURE, addOutput);
    conv = convOutput.node;
    addNode = addOutput.node;
}

} // namespace

/**
 * @brief 构建全部融合匹配 Pattern。
 * @details 分两部分构建：
 *          - 普通模式：遍历 CONV_TYPES × ADD_TYPES 的笛卡尔积，每个组合构建一个 Conv+Add/BiasAdd pattern。
 *          - R 模式：构建单输出和双输出两个 Conv3D+Reshape+Add pattern。
 * @return Pattern 列表。
 */
std::vector<PatternUniqPtr> BiasaddConvFusionPass::Patterns()
{
    OP_LOGD(FUSION_NAME, "Begin to build BiasaddConv fusion patterns.");
    std::vector<PatternUniqPtr> patterns;
    for (const auto &convType : CONV_TYPES) {
        for (const auto &addType : ADD_TYPES) {
            patterns.emplace_back(MakeOrdinaryPattern(convType, addType));
        }
    }
    patterns.emplace_back(MakeReshapePattern(false));
    patterns.emplace_back(MakeReshapePattern(true));
    OP_LOGD(FUSION_NAME, "Build BiasaddConv fusion patterns success, pattern count is %zu.", patterns.size());
    return patterns;
}

/**
 * @brief 检查匹配结果是否满足融合条件。
 * @details 按以下顺序检查：
 *          - 1. Conv 不应已有 bias 输入；
 *          - 2. 查询平台信息；
 *          - 3. R 模式：调用 CheckReshapeBias 检查 Reshape 路径的 bias；
 *          - 4. 普通模式：根据 bias 类型分发到 CheckVariableBias / CheckConstBias / CheckPlaceholderBias。
 * @param[in] matchResult  匹配结果。
 * @return 满足融合条件返回 true，不满足返回 false（保留原图）。
 */
bool BiasaddConvFusionPass::MeetRequirements(const std::unique_ptr<MatchResult> &matchResult)
{
    OP_LOGD(FUSION_NAME, "Begin to check BiasaddConv fusion requirements.");
    bool hasDualOutputs = false;
    bool isReshapeMode = false;
    GNode conv;
    GNode addNode;
    ReadMatchInfo(matchResult, hasDualOutputs, isReshapeMode, conv, addNode);
    const char *candidateType = hasDualOutputs ? "R dual-output" : (isReshapeMode ? "R single-output" : "ordinary");
    OP_LOGD(FUSION_NAME, "Current candidate is %s.", candidateType);
    FUSION_PASS_CHECK(!CheckExistingConvBias(conv), OP_LOGD(FUSION_NAME, "Conv already has bias, no fusion."),
        return false);
    PlatformInfo platformInfo;
    FUSION_PASS_CHECK_NOLOG(!QueryPlatform(platformInfo), return false);
    if (isReshapeMode) {
        NodeIo reshapeOutput;
        matchResult->GetCapturedTensor(RESHAPE_CAPTURE, reshapeOutput);
        return CheckReshapeBias(reshapeOutput.node);
    }
    AscendString convType;
    conv.GetType(convType);
    const auto bias = addNode.GetInDataNodesAndPortIndexs(1).first;
    AscendString biasType;
    bias->GetType(biasType);
    if (biasType == "Variable") {
        return CheckVariableBias(addNode);
    }
    if (biasType == "Const" || (biasType == "Data" && IsConstCandidate(addNode, 1))) {
        return CheckConstBias(conv, addNode, convType);
    }
    return CheckPlaceholderBias(conv, addNode, convType, SupportsFixPipe(platformInfo));
}

/**
 * @brief 构建融合替换图。
 * @details 执行流程分为五个阶段：
 *          - 1. 读取匹配信息，确定模式（普通/R 单输出/R 双输出），获取 Conv、Add、Reshape 节点；
 *          - 2. 创建替换图边界输入，构建目标 Conv 节点并连接输入边，拷贝属性，设置初始 desc；
 *          - 3. R 双输出模式下额外构建旁路 Reshape 节点；
 *          - 4. 调用 InferShape 对替换图执行 shape 推导；
 *          - 5. InferShape 后恢复目标 Conv 和 bias 源节点的最终 TensorDesc。
 * @param[in] matchResult  匹配结果。
 * @return 成功返回替换图，失败返回 nullptr。
 */
GraphUniqPtr BiasaddConvFusionPass::Replacement(const std::unique_ptr<MatchResult> &matchResult)
{
    OP_LOGD(FUSION_NAME, "Begin to build BiasaddConv replacement.");
    bool hasDualOutputs = false;
    bool isReshapeMode = false;
    GNode conv;
    GNode addNode;
    ReadMatchInfo(matchResult, hasDualOutputs, isReshapeMode, conv, addNode);
    GNode biasSource;
    if (!isReshapeMode) {
        const auto source = addNode.GetInDataNodesAndPortIndexs(1).first;
        biasSource = *source;
    }
    es::EsGraphBuilder builder(FUSION_NAME.c_str());
    std::vector<es::EsTensorHolder> boundaryTensors;
    std::vector<TensorDesc> inputDescs;
    FUSION_PASS_CHECK_NOLOG(!CreateReplacementInputs(matchResult, builder, boundaryTensors, inputDescs),
        return nullptr);
    Graph *graph = builder.GetCGraphBuilder()->GetGraph();
    GNode targetConv;
    GNode sourceReshape;
    if (isReshapeMode) {
        NodeIo reshapeOutput;
        matchResult->GetCapturedTensor(RESHAPE_CAPTURE, reshapeOutput);
        sourceReshape = reshapeOutput.node;
    }
    const GNode &biasConsumer = isReshapeMode ? sourceReshape : addNode;
    const int32_t biasInputIndex = isReshapeMode ? 0 : 1;
    FUSION_PASS_CHECK_NOLOG(!BuildTargetConv(*graph, conv, boundaryTensors, targetConv), return nullptr);
    FUSION_PASS_CHECK_NOLOG(
        !RestoreReplacementDescs(conv, biasConsumer, biasInputIndex, inputDescs, targetConv), return nullptr);
    std::vector<Shape> inputShapes;
    for (const auto &desc : inputDescs) {
        inputShapes.emplace_back(desc.GetShape());
    }
    std::vector<es::EsTensorHolder> outputs;
    outputs.emplace_back(builder.GetCGraphBuilder()->GetTensorHolderFromNode(targetConv, 0));
    GNode targetReshape;
    if (isReshapeMode && hasDualOutputs) {
        FUSION_PASS_CHECK_NOLOG(
            !BuildReshapeReplacement(builder, sourceReshape, boundaryTensors, outputs, targetReshape), return nullptr);
    }
    auto replacement = builder.BuildAndReset(outputs);
    FUSION_PASS_CHECK(GeUtils::InferShape(*replacement, inputShapes) != SUCCESS,
        OP_LOGE(FUSION_NAME, "InferShape for BiasaddConv replacement failed."), return nullptr);
    if (isReshapeMode) {
        FUSION_PASS_CHECK_NOLOG(
            !RestoreReshapeDescs(conv, addNode, sourceReshape, inputDescs, targetConv), return nullptr);
    } else {
        FUSION_PASS_CHECK_NOLOG(
            !RestoreOrdinaryDescs(conv, addNode, biasSource, inputDescs, targetConv), return nullptr);
    }
    OP_LOGD(FUSION_NAME, "Build BiasaddConv replacement success.");
    return replacement;
}

REG_FUSION_PASS(BiasaddConvFusionPass).Stage(CustomPassStage::kCompatibleInherited);

} // namespace Ops
