/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "matmul_quant_to_fixpipe_fusion_pass.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <set>
#include <type_traits>
#include <utility>
#include "acl/acl_rt.h"
#include "ge/compliant_node_builder.h"
#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "graph/utils/type_utils.h"
#include "platform/platform_info.h"

#include "version/ge-compiler_version.h"

// Match the existing public fusion passes: old runtimes need not export ReportFuse.
namespace ge {
namespace fusion {
class GraphFuseInspectorUtils {
public:
    static Status ReportFuse(const std::vector<GNode>& before, const std::vector<GNode>& after,
                             CustomPassContext& context) __attribute__((weak));
};
} // namespace fusion
} // namespace ge

// Import the two public TensorDesc APIs weakly so this plugin can still load
// with pre-API runtimes. The GE component version is unchanged in some weekly
// packages, so its version number alone cannot establish this dependency.
// These are public SDK methods; no GE classes or internal accessors are redeclared.
namespace ops {
namespace fixpipe_public_api {
extern void GetOriginDataType() __asm__("_ZNK2ge10TensorDesc17GetOriginDataTypeEv") __attribute__((weak));
extern void SetOriginDataType() __asm__("_ZN2ge10TensorDesc17SetOriginDataTypeENS_8DataTypeE") __attribute__((weak));
} // namespace fixpipe_public_api
} // namespace ops

namespace ops {
namespace {
using namespace ge;
using Builder = ge::es::CompliantNodeBuilder;
constexpr char PASS_NAME[] = "MatmulQuantToFixpipeFusionPass";
// The supported takeover baseline is the SDK version verified with FE dispatch.
constexpr int32_t TARGET_VERSION = 90200000;
constexpr int64_t BIAS_INPUT = 2;
constexpr int64_t SCALE_INPUT = 1;
constexpr uint32_t SCALE_MASK = 0xffffe000U;
constexpr uint64_t OFFSET_MASK = 0x00001fe000000000ULL;
constexpr uint64_t OFFSET_SIGN = 0x0000200000000000ULL;
constexpr uint64_t SIGN_FLAG = 0x0000400000000000ULL;
constexpr uint32_t OFFSET_SHIFT = 37;

// All state belongs to one match. Failed matches and subsequent graphs cannot reuse it.
struct Match {
    Match(const GNode& source, const GNode& quant, const GNode& last, bool three)
        : matmul(source), quantize(quant), tail(last), threeNodes(three)
    {}
    GNode matmul;
    GNode quantize;
    GNode tail;
    bool threeNodes = false;
    bool weightOnly = false;
    bool transposeA = false;
    bool transposeB = false;
    TensorDesc a;
    TensorDesc b;
    TensorDesc scale;
    TensorDesc bias;
    TensorDesc output;
    std::vector<uint64_t> encodedScale;
};

template <typename T, typename = void>
struct HasOriginDataType : std::false_type {};

template <typename T>
struct HasOriginDataType<T, std::void_t<decltype(std::declval<const T&>().GetOriginDataType()),
                                        decltype(std::declval<T&>().SetOriginDataType(DT_UNDEFINED))>>
    : std::true_type {};

bool PublicOriginApiAvailable()
{
    return HasOriginDataType<TensorDesc>::value && fixpipe_public_api::GetOriginDataType != nullptr &&
           fixpipe_public_api::SetOriginDataType != nullptr;
}

template <typename T>
bool SetOriginDataType(T& desc, DataType type)
{
    if constexpr (HasOriginDataType<T>::value) {
        desc.SetOriginDataType(type);
        return true;
    }
    return false;
}

template <typename T>
DataType GetOriginDataType(const T& desc)
{
    if constexpr (HasOriginDataType<T>::value) {
        return desc.GetOriginDataType();
    }
    return DT_UNDEFINED;
}

bool IsTargetVersion()
{
    int32_t version = 0;
    char component[] = "ge-compiler";
    return aclsysGetVersionNum(component, &version) == 0 && version >= TARGET_VERSION && PublicOriginApiAvailable();
}

bool IsType(const GNode& node, const char* type)
{
    AscendString actual;
    return node.GetType(actual) == GRAPH_SUCCESS && actual == type;
}

std::string Name(const GNode& node)
{
    AscendString name;
    (void)node.GetName(name);
    return name.GetString() == nullptr ? "" : name.GetString();
}

std::pair<GNodePtr, int32_t> Input(const GNode& node, int64_t port)
{
    if (port < 0) {
        return {nullptr, 0};
    }
    const auto input = node.GetInDataNodesAndPortIndexs(port);
    return {input.first, static_cast<int32_t>(input.second)};
}

bool PlatformSupport(bool extended)
{
    fe::PlatformInfo platform;
    fe::OptionalInfo optional;
    // Legacy continues checking the returned capability table even when the query fails.
    (void)fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform, optional);
    const auto& caps = platform.ai_core_intrinsic_dtype_map;
    const auto contains = [&caps](const char* key, const char* dtype) {
        const auto it = caps.find(key);
        return it != caps.end() && std::find(it->second.begin(), it->second.end(), dtype) != it->second.end();
    };
    return caps.count("Intrinsic_fix_pipe_l0c2out") != 0 && caps.count("Intrinsic_data_move_l0c2ub") == 0 &&
           (caps.count("Intrinsic_fix_pipe_l0c2ub") == 0 || contains("Intrinsic_data_move_l12bt", "bf16")) &&
           (!extended || contains("Intrinsic_mmad", "s8s4"));
}

bool OrdinaryFormat(Format format)
{
    const std::set<Format> formats = {FORMAT_ND,    FORMAT_NCHW,  FORMAT_NHWC,  FORMAT_HWCN, FORMAT_CHWN,
                                      FORMAT_NDHWC, FORMAT_NCDHW, FORMAT_DHWCN, FORMAT_DHWNC};
    return formats.count(format) != 0;
}

std::set<int32_t> ConnectedInputPorts(const GraphPtr& graph, const GNode& node)
{
    std::set<int32_t> ports;
    const auto inputCount = node.GetInputsSize();
    for (size_t port = 0; port < inputCount; ++port) {
        if (!Input(node, port).first) {
            break;
        }
        ports.insert(static_cast<int32_t>(port));
    }
    if (inputCount != 0 && ports.size() == inputCount) {
        return ports;
    }
    // GetInputsSize counts valid descriptors, not input slots. Recover sparse
    // ports from actual edges without probing absent slots or using private APIs.
    ports.clear();
    const auto nodeName = Name(node);
    for (const auto& producer : graph->GetDirectNode()) {
        for (size_t output = 0; output < producer.GetOutputsSize(); ++output) {
            for (const auto& consumer : producer.GetOutDataNodesAndPortIndexs(output)) {
                if (consumer.first && Name(*consumer.first) == nodeName) {
                    ports.insert(consumer.second);
                }
            }
        }
    }
    return ports;
}

// Match the legacy lookup depth: ordinary producers contribute their direct
// Const inputs; an Identity chain is not recursively evaluated.
bool ReadScaleWeights(const GraphPtr& graph, const GNode& quantize, Tensor& weights)
{
    const auto source = Input(quantize, SCALE_INPUT).first;
    if (!source) {
        return false;
    }
    if (IsType(*source, "Const") || IsType(*source, "Constant") || IsType(*source, "PlaceHolder")) {
        return source->GetAttr("value", weights) == GRAPH_SUCCESS && weights.GetData() != nullptr;
    }
    const auto parent = graph->GetParentNode();
    const bool whileBody = parent &&
                           (IsType(*parent, "While") || IsType(*parent, "StatelessWhile") || IsType(*parent, "_While"));
    if (IsType(*source, "Data")) {
        return !whileBody && quantize.GetInputConstData(SCALE_INPUT, weights) == GRAPH_SUCCESS &&
               weights.GetData() != nullptr;
    }
    // The legacy getter validates all Const inputs and returns the first one.
    bool found = false;
    for (const auto port : ConnectedInputPorts(graph, *source)) {
        const auto input = Input(*source, port).first;
        if (!input) {
            continue;
        }
        Tensor current;
        if (IsType(*input, "Const")) {
            if (input->GetAttr("value", current) != GRAPH_SUCCESS || current.GetData() == nullptr) {
                return false;
            }
        } else if (!IsType(*input, "Data") || source->GetInputConstData(port, current) != GRAPH_SUCCESS) {
            continue;
        }
        if (!found) {
            weights = current;
            found = true;
        }
    }
    return found && weights.GetData() != nullptr;
}

// Preserve the legacy dump mapping using only public descriptor APIs.
Status CopyDumpOutputMapping(const GNode& source, GNode& target)
{
    const auto readText = [&source](const char* key, AscendString& text) {
        AttrValue value;
        return source.GetOutputAttr(key, 0, value) == GRAPH_SUCCESS && value.GetAttrValue(text) == GRAPH_SUCCESS &&
               text.GetString() != nullptr;
    };
    const auto writeText = [&target](const char* key, const AscendString& text) {
        return target.SetOutputAttr(key, 0, ge::es::CreateFrom(text));
    };
    AscendString name;
    if (!readText("_datadump_origin_name", name) || name.GetString()[0] == '\0') {
        std::vector<AscendString> names;
        if (source.GetAttr("_datadump_original_op_names", names) == GRAPH_SUCCESS && !names.empty()) {
            name = names.front();
        } else if (source.GetName(name) != GRAPH_SUCCESS) {
            return GRAPH_FAILED;
        }
    }
    AttrValue value;
    int64_t index = 0;
    if (source.GetOutputAttr("_datadump_origin_output_index", 0, value) == GRAPH_SUCCESS) {
        (void)value.GetAttrValue(index);
    }
    TensorDesc desc;
    if (source.GetOutputDesc(0, desc) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    AscendString format;
    if (!readText("_datadump_origin_format", format) ||
        TypeUtils::SerialStringToFormat(format.GetString()) == FORMAT_RESERVED) {
        format = AscendString(TypeUtils::FormatToSerialString(desc.GetOriginFormat()).c_str());
    }
    AscendString dtype;
    if (!readText("_datadump_origin_data_type", dtype) ||
        TypeUtils::SerialStringToDataType(dtype.GetString()) == DT_UNDEFINED) {
        const auto originType = GetOriginDataType(desc);
        dtype = AscendString(originType == DT_UNDEFINED ? "RESERVED" :
                                                          TypeUtils::DataTypeToSerialString(originType).c_str());
    }
    if (writeText("_datadump_origin_name", name) != GRAPH_SUCCESS ||
        target.SetOutputAttr("_datadump_origin_output_index", 0, ge::es::CreateFrom(index)) != GRAPH_SUCCESS ||
        writeText("_datadump_origin_data_type", dtype) != GRAPH_SUCCESS ||
        writeText("_datadump_origin_format", format) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}

bool EncodeScale(const GraphPtr& graph, Match& match)
{
    Tensor weights;
    float factor = 0;
    float offset = 0;
    if (!ReadScaleWeights(graph, match.quantize, weights) || weights.GetData() == nullptr ||
        match.tail.GetAttr("scale", factor) != GRAPH_SUCCESS || match.tail.GetAttr("offset", offset) != GRAPH_SUCCESS) {
        return false;
    }
    // Non-finite/out-of-range float-to-integer conversion has no portable legacy result.
    const double rounded = std::round(static_cast<double>(offset));
    if (!std::isfinite(rounded) || rounded < -0x1p63 || rounded >= 0x1p63) {
        return false;
    }
    const auto integerOffset = static_cast<int64_t>(rounded);
    // Convert to unsigned before shifting: preserve the legacy bits without signed-shift UB.
    const auto offsetBits = (static_cast<uint64_t>(integerOffset) << OFFSET_SHIFT) & OFFSET_MASK;
    const size_t count = weights.GetSize() / sizeof(uint64_t);
    match.encodedScale.resize(count);
    for (size_t i = 0; i < count; ++i) {
        uint64_t original = 0;
        std::memcpy(&original, weights.GetData() + i * sizeof(uint64_t), sizeof(original));
        uint32_t bits = static_cast<uint32_t>(original) & SCALE_MASK;
        float decoded = 0;
        std::memcpy(&decoded, &bits, sizeof(decoded));
        const float product = decoded * factor;
        std::memcpy(&bits, &product, sizeof(bits));
        match.encodedScale[i] = static_cast<uint64_t>(bits & SCALE_MASK) | offsetBits | (offset < 0 ? OFFSET_SIGN : 0) |
                                SIGN_FLAG;
    }
    match.scale = TensorDesc(Shape({static_cast<int64_t>(count)}), FORMAT_ND, DT_UINT64);
    match.scale.SetOriginShape(match.scale.GetShape());
    match.scale.SetOriginFormat(FORMAT_ND);
    return SetOriginDataType(match.scale, DT_UINT64);
}

bool CheckMatch(const GraphPtr& graph, Match& match)
{
    if (match.matmul.GetInputsSize() > 3 || match.matmul.GetInputDesc(0, match.a) != GRAPH_SUCCESS ||
        match.matmul.GetInputDesc(1, match.b) != GRAPH_SUCCESS ||
        match.matmul.GetOutputDesc(0, match.output) != GRAPH_SUCCESS) {
        return false;
    }
    const auto dtype = match.a.GetDataType();
    if ((dtype != DT_INT8 && dtype != DT_FLOAT16 && dtype != DT_FLOAT) || match.b.GetDataType() != DT_INT8) {
        return false;
    }
    match.weightOnly = dtype != DT_INT8;
    if (match.weightOnly ? (match.a.GetFormat() != FORMAT_ND || match.b.GetFormat() != FORMAT_ND) :
                           (!OrdinaryFormat(match.a.GetFormat()) ||
                            (!OrdinaryFormat(match.b.GetFormat()) && match.b.GetFormat() != FORMAT_FRACTAL_NZ))) {
        return false;
    }
    TensorDesc tailDesc;
    if (!PlatformSupport(match.weightOnly || match.threeNodes) ||
        match.tail.GetOutputDesc(0, tailDesc) != GRAPH_SUCCESS) {
        return false;
    }
    auto outputType = tailDesc.GetDataType();
    if (match.threeNodes ? outputType != DT_INT8 :
                           (outputType != DT_INT8 && outputType != DT_FLOAT16 && outputType != DT_FLOAT)) {
        return false;
    }
    const bool batch = IsType(match.matmul, "BatchMatMul") || IsType(match.matmul, "BatchMatMulV2");
    if (match.matmul.GetAttr(batch ? "adj_x1" : "transpose_x1", match.transposeA) != GRAPH_SUCCESS ||
        match.matmul.GetAttr(batch ? "adj_x2" : "transpose_x2", match.transposeB) != GRAPH_SUCCESS) {
        return false;
    }
    if (match.threeNodes) {
        if (!EncodeScale(graph, match)) {
            return false;
        }
    } else if (match.quantize.GetInputDesc(SCALE_INPUT, match.scale) != GRAPH_SUCCESS) {
        return false;
    }
    if (!match.threeNodes && IsType(match.quantize, "AscendDequant")) {
        outputType = DT_FLOAT16;
    }
    // Legacy uses the MatMul output shape, not the terminal quantization node's shape.
    match.output = TensorDesc(match.output.GetShape(), FORMAT_ND, outputType);
    match.output.SetOriginShape(match.output.GetShape());
    match.output.SetOriginFormat(FORMAT_ND);
    if (!SetOriginDataType(match.output, outputType)) {
        return false;
    }
    match.a.SetFormat(FORMAT_ND);
    match.a.SetOriginFormat(FORMAT_ND);
    if (match.b.GetFormat() != FORMAT_FRACTAL_NZ) {
        match.b.SetFormat(FORMAT_ND);
        match.b.SetOriginFormat(FORMAT_ND);
    }
    return !Input(match.matmul, BIAS_INPUT).first || match.matmul.GetInputDesc(BIAS_INPUT, match.bias) == GRAPH_SUCCESS;
}

Status Link(const GraphPtr& graph, GNode& source, int64_t sourcePort, GNode& target, int64_t targetPort,
            const TensorDesc& desc)
{
    if (target.UpdateInputDesc(targetPort, desc) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    return graph->AddDataEdge(source, sourcePort, target, targetPort);
}

// ComputeGraph::RemoveNode first removes dead Const inputs, then bypasses data
// outputs through the first non-Const input. Graph::RemoveNode alone only unlinks.
Status RemoveLegacyNode(const GraphPtr& graph, GNode& node, int32_t inputSlots)
{
    std::pair<GNodePtr, int32_t> bypass{nullptr, 0};
    for (int32_t port = 0; port < inputSlots; ++port) {
        const auto input = Input(node, port);
        if (!input.first) {
            continue;
        }
        if (!IsType(*input.first, "Const") && !IsType(*input.first, "Constant")) {
            if (!bypass.first) {
                bypass = input;
            }
            continue;
        }
        if (graph->RemoveEdge(*input.first, input.second, node, port) != GRAPH_SUCCESS) {
            return GRAPH_FAILED;
        }
        bool used = !input.first->GetOutControlNodes().empty();
        for (size_t output = 0; output < input.first->GetOutputsSize(); ++output) {
            used = used || !input.first->GetOutDataNodesAndPortIndexs(output).empty();
        }
        if (!used && graph->RemoveNode(*input.first) != GRAPH_SUCCESS) {
            return GRAPH_FAILED;
        }
    }
    if (bypass.first) {
        for (size_t output = 0; output < node.GetOutputsSize(); ++output) {
            for (const auto& user : node.GetOutDataNodesAndPortIndexs(output)) {
                if (!user.first || graph->RemoveEdge(node, output, *user.first, user.second) != GRAPH_SUCCESS ||
                    graph->AddDataEdge(*bypass.first, bypass.second, *user.first, user.second) != GRAPH_SUCCESS) {
                    return GRAPH_FAILED;
                }
            }
        }
    }
    // The legacy isolator forwards outgoing control edges through its first
    // non-Const data input, or through the first incoming control node otherwise.
    auto controlSource = bypass.first;
    const auto controls = node.GetInControlNodes();
    if (!controlSource && !controls.empty()) {
        controlSource = controls.front();
    }
    if (controlSource) {
        for (const auto& user : node.GetOutControlNodes()) {
            if (!user || graph->RemoveEdge(node, -1, *user, -1) != GRAPH_SUCCESS ||
                graph->AddControlEdge(*controlSource, *user) != GRAPH_SUCCESS) {
                return GRAPH_FAILED;
            }
        }
    }
    return graph->RemoveNode(node);
}

std::vector<GNode> OriginalNodes(const Match& match)
{
    std::vector<GNode> nodes = {match.quantize, match.matmul};
    if (match.threeNodes) {
        nodes.push_back(match.tail);
    }
    return nodes;
}

Status InheritAttributes(const std::vector<GNode>& originals, std::vector<GNode>& replacements)
{
    AscendString stream;
    const bool hasStream = originals.front().GetAttr("_stream_label", stream) == GRAPH_SUCCESS;
    AscendString strategy("");
    int64_t keepDtype = 0;
    for (const auto& node : originals) {
        if (strategy == "") {
            (void)node.GetAttr("_op_compile_strategy", strategy);
        }
        if (keepDtype == 0) {
            (void)node.GetAttr("_keep_dtype", keepDtype);
        }
    }
    for (auto& node : replacements) {
        if ((hasStream && node.SetAttr("_stream_label", stream) != GRAPH_SUCCESS) ||
            (strategy != "" && node.SetAttr("_op_compile_strategy", strategy) != GRAPH_SUCCESS) ||
            (keepDtype != 0 && node.SetAttr("_keep_dtype", keepDtype) != GRAPH_SUCCESS)) {
            return GRAPH_FAILED;
        }
    }
    for (const char* key : {"_recompute", "_optimizer", "_op_debug_compile"}) {
        bool enabled = false;
        for (const auto& node : originals) {
            bool value = false;
            (void)node.GetAttr(key, value);
            enabled = enabled || value;
        }
        if (enabled) {
            for (auto& node : replacements) {
                if (node.SetAttr(key, enabled) != GRAPH_SUCCESS) {
                    return GRAPH_FAILED;
                }
            }
        }
    }
    // Legacy inherits backward only when a backward node has a backward input.
    // Evaluate this before rewiring/removing the matched nodes.
    bool backward = false;
    for (const auto& node : originals) {
        bool value = false;
        (void)node.GetAttr("_backward", value);
        if (!value) {
            continue;
        }
        for (size_t port = 0; port < node.GetInputsSize(); ++port) {
            const auto input = Input(node, port).first;
            bool inputBackward = false;
            if (input && input->GetAttr("_backward", inputBackward) == GRAPH_SUCCESS && inputBackward) {
                backward = true;
                break;
            }
        }
        if (!backward) {
            for (const auto& input : node.GetInControlNodes()) {
                bool inputBackward = false;
                if (input && input->GetAttr("_backward", inputBackward) == GRAPH_SUCCESS && inputBackward) {
                    backward = true;
                    break;
                }
            }
        }
        if (backward) {
            break;
        }
    }
    if (backward) {
        for (auto& node : replacements) {
            if (node.SetAttr("_backward", backward) != GRAPH_SUCCESS) {
                return GRAPH_FAILED;
            }
        }
    }
    for (int64_t mode : {0x40, 0x20, 0x4, 0x2, 0x10, 0x8}) {
        for (const auto& source : originals) {
            int64_t value = 0;
            if (source.GetAttr("_op_custom_impl_mode_enum", value) != GRAPH_SUCCESS || value != mode) {
                continue;
            }
            for (auto& node : replacements) {
                if (node.SetAttr("_op_custom_impl_mode_enum", mode) != GRAPH_SUCCESS) {
                    return GRAPH_FAILED;
                }
            }
            return GRAPH_SUCCESS;
        }
    }
    return GRAPH_SUCCESS;
}

Status Rewrite(const GraphPtr& graph, Match& match, CustomPassContext& context)
{
    const auto a = Input(match.matmul, 0);
    const auto b = Input(match.matmul, 1);
    const auto bias = Input(match.matmul, BIAS_INPUT);
    auto scale = Input(match.quantize, SCALE_INPUT);
    // A missing bias slot differs from a present but unconnected optional input in legacy.
    int32_t biasIndex = -1;
    const bool hasBiasSlot = match.matmul.GetInputIndexByName("bias", biasIndex) == GRAPH_SUCCESS &&
                             biasIndex == BIAS_INPUT;
    if (!a.first || !b.first || !scale.first || (!hasBiasSlot && !bias.first)) {
        return GRAPH_FAILED;
    }
    Builder builder(graph.get());
    builder.OpType(match.weightOnly ? "WeightQuantBatchMatmulV2" : "QuantBatchMatmulV3")
        .Name((Name(match.matmul) + (match.weightOnly ? "weightQuantBatchmatmulv2_" : "quantBatchmatmulv3_")).c_str());
    // Keep the legacy named-input layout, including bias at port 4 for weight-only.
    if (match.weightOnly) {
        builder.IrDefInputs({{"x", Builder::kEsIrInputRequired, ""},
                             {"weight", Builder::kEsIrInputRequired, ""},
                             {"antiquant_scale", Builder::kEsIrInputRequired, ""},
                             {"antiquant_offset", Builder::kEsIrInputOptional, ""},
                             {"bias", Builder::kEsIrInputOptional, ""},
                             {"pertoken_scale", Builder::kEsIrInputOptional, ""}});
    } else {
        builder.IrDefInputs({{"x1", Builder::kEsIrInputRequired, ""},
                             {"x2", Builder::kEsIrInputRequired, ""},
                             {"scale", Builder::kEsIrInputRequired, ""},
                             {"offset", Builder::kEsIrInputOptional, ""},
                             {"bias", Builder::kEsIrInputOptional, ""},
                             {"pertoken_scale", Builder::kEsIrInputOptional, ""}});
    }
    auto target = builder.IrDefOutputs({{"y", Builder::kEsIrOutputRequired, ""}})
                      .InstanceOutputDataType("y", match.output.GetDataType())
                      .InstanceOutputShape("y", match.output.GetShape().GetDims())
                      .InstanceOutputFormat("y", FORMAT_ND)
                      .Build();
    std::vector<GNode> replacements = {target};
    int64_t outputType = static_cast<int64_t>(match.output.GetDataType());
    int64_t groupSize = 0;
    if (target.UpdateOutputDesc(0, match.output) != GRAPH_SUCCESS ||
        target.SetAttr(match.weightOnly ? "transpose_x" : "transpose_x1", match.transposeA) != GRAPH_SUCCESS ||
        target.SetAttr(match.weightOnly ? "transpose_weight" : "transpose_x2", match.transposeB) != GRAPH_SUCCESS ||
        target.SetAttr("dtype", outputType) != GRAPH_SUCCESS ||
        target.SetAttr("group_size", groupSize) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    int64_t enableUncache = 0;
    if (match.matmul.GetAttr("enable_uncache", enableUncache) == GRAPH_SUCCESS &&
        target.SetAttr("enable_uncache", enableUncache) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    if (match.threeNodes) {
        auto constant = Builder(graph.get())
                            .OpType("Const")
                            .Name((Name(match.matmul) + "_qbmm_scale").c_str())
                            .IrDefOutputs({{"y", Builder::kEsIrOutputRequired, ""}})
                            .InstanceOutputDataType("y", DT_UINT64)
                            .InstanceOutputShape("y", match.scale.GetShape().GetDims())
                            .InstanceOutputFormat("y", FORMAT_ND)
                            .Build();
        Tensor value(match.scale, reinterpret_cast<const uint8_t*>(match.encodedScale.data()),
                     match.encodedScale.size() * sizeof(uint64_t));
        if (constant.SetAttr("value", value) != GRAPH_SUCCESS ||
            constant.UpdateOutputDesc(0, match.scale) != GRAPH_SUCCESS) {
            return GRAPH_FAILED;
        }
        scale = {std::make_shared<GNode>(constant), 0};
        replacements.push_back(constant);
    }
    if (Link(graph, *a.first, a.second, target, 0, match.a) != GRAPH_SUCCESS ||
        Link(graph, *b.first, b.second, target, 1, match.b) != GRAPH_SUCCESS ||
        Link(graph, *scale.first, scale.second, target, 2, match.scale) != GRAPH_SUCCESS ||
        (bias.first && Link(graph, *bias.first, bias.second, target, 4, match.bias) != GRAPH_SUCCESS)) {
        return GRAPH_FAILED;
    }
    if (InheritAttributes(OriginalNodes(match), replacements) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    const auto consumers = match.tail.GetOutDataNodesAndPortIndexs(0);
    for (const auto& consumer : consumers) {
        if (!consumer.first || graph->RemoveEdge(match.tail, 0, *consumer.first, consumer.second) != GRAPH_SUCCESS ||
            graph->AddDataEdge(target, 0, *consumer.first, consumer.second) != GRAPH_SUCCESS) {
            return GRAPH_FAILED;
        }
    }
    // Legacy records output dump mappings only for outputs with data consumers.
    if (!consumers.empty() && CopyDumpOutputMapping(match.tail, target) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    if (match.threeNodes) {
        bool multiOp = true;
        for (auto& node : replacements) {
            if (node.SetAttr("_datadump_is_multiop", multiOp) != GRAPH_SUCCESS) {
                return GRAPH_FAILED;
            }
        }
    }
    // Report while original nodes still retain their owner graph.
    if (ge::fusion::GraphFuseInspectorUtils::ReportFuse != nullptr &&
        ge::fusion::GraphFuseInspectorUtils::ReportFuse(OriginalNodes(match), replacements, context) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    if (RemoveLegacyNode(graph, match.matmul, 3) != GRAPH_SUCCESS ||
        RemoveLegacyNode(graph, match.quantize, 2) != GRAPH_SUCCESS ||
        (match.threeNodes && RemoveLegacyNode(graph, match.tail, 1) != GRAPH_SUCCESS)) {
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}

bool CheckIntAttribute(const std::vector<GNode>& nodes, const char* key, int32_t maximum)
{
    std::set<int32_t> values;
    for (auto node : nodes) {
        if (!node.HasAttr(key)) {
            continue;
        }
        AscendString text;
        if (node.GetAttr(key, text) != GRAPH_SUCCESS) {
            return false;
        }
        try {
            size_t end = 0;
            const std::string value(text.GetString());
            const auto number = std::stoi(value, &end);
            if (end != value.size() || number < 0 || number > maximum) {
                return false;
            }
            values.insert(number);
        } catch (const std::exception&) {
            return false;
        }
    }
    return values.size() <= 1;
}

bool SupportsFusionAttributes(const std::vector<GNode>& nodes)
{
    // Preserve the common legacy matcher checks without adding contraction restrictions.
    for (const auto* key : {"_user_stream_label", "_super_kernel_scope", "_super_kernel_options", "_op_aicore_num",
                            "_op_vectorcore_num"}) {
        std::set<std::string> values;
        for (const auto& node : nodes) {
            AscendString value;
            if (node.GetAttr(key, value) == GRAPH_SUCCESS) {
                values.insert(value.GetString());
            }
        }
        if (values.size() > 1) {
            return false;
        }
    }
    return CheckIntAttribute(nodes, "_deterministic", 1) && CheckIntAttribute(nodes, "_deterministic_level", 3);
}

std::vector<Match> Matches(const GraphPtr& graph, bool threeNodes)
{
    std::vector<Match> result;
    for (auto node : graph->GetDirectNode()) {
        if (!IsType(node, "MatMul") && !IsType(node, "MatMulV2") && !IsType(node, "BatchMatMul") &&
            !IsType(node, "BatchMatMulV2")) {
            continue;
        }
        const auto users = node.GetOutDataNodesAndPortIndexs(0);
        if (users.size() != 1 || !users[0].first) {
            continue;
        }
        const auto& next = *users[0].first;
        if (threeNodes) {
            if (!IsType(next, "AscendDequant")) {
                continue;
            }
            for (const auto& user : next.GetOutDataNodesAndPortIndexs(0)) {
                if (user.first && IsType(*user.first, "AscendQuant")) {
                    result.push_back({node, next, *user.first, true});
                }
            }
        } else if (IsType(next, "AscendDequant") || IsType(next, "AscendRequant")) {
            result.push_back({node, next, next, false});
        }
    }
    std::vector<Match> filtered;
    for (const auto& match : result) {
        // Legacy mapping keys sort as dequant, matmul, quant (or dequant_requant, matmul).
        const auto nodes = OriginalNodes(match);
        AscendString first("");
        for (const auto& node : nodes) {
            AscendString label("null");
            (void)node.GetAttr("_stream_label", label);
            if (first == "") {
                first = label;
            } else if (first != label) {
                return {};
            }
        }
        if (SupportsFusionAttributes(nodes)) {
            filtered.push_back(match);
        }
    }
    return filtered;
}
} // namespace

bool MatmulQuantToFixpipeFusionPass::HasRequiredPublicApis() { return PublicOriginApiAvailable(); }

ge::Status MatmulQuantToFixpipeFusionPass::Run(ge::GraphPtr& graph, ge::CustomPassContext& context)
{
    if (!IsTargetVersion()) {
        return ge::GRAPH_NOT_CHANGED;
    }
    return Fuse(graph, context);
}

ge::Status MatmulQuantToFixpipeFusionPass::Fuse(ge::GraphPtr& graph, ge::CustomPassContext& context)
{
    if (!graph || !graph->IsValid() || !PublicOriginApiAvailable()) {
        return ge::GRAPH_NOT_CHANGED;
    }
    context.SetPassName(PASS_NAME);
    bool changed = false;
    std::set<std::string> rewritten;
    // Preserve legacy pattern priority, including falling back to the two-node pattern.
    for (const bool threeNodes : {true, false}) {
        for (auto match : Matches(graph, threeNodes)) {
            if (rewritten.count(Name(match.matmul)) != 0 || !CheckMatch(graph, match)) {
                continue;
            }
            const auto status = Rewrite(graph, match, context);
            if (status != ge::GRAPH_SUCCESS) {
                return status;
            }
            rewritten.insert(Name(match.matmul));
            changed = true;
        }
    }
    return changed ? ge::GRAPH_SUCCESS : ge::GRAPH_NOT_CHANGED;
}

#if defined(GE_COMPILER_VERSION_NUM) && GE_COMPILER_VERSION_NUM >= 90200000
REG_FUSION_PASS(MatmulQuantToFixpipeFusionPass)
    .Stage(IsTargetVersion() ? ge::CustomPassStage::kCompatibleInherited : ge::CustomPassStage::kAfterInferShape);
#endif
} // namespace ops
