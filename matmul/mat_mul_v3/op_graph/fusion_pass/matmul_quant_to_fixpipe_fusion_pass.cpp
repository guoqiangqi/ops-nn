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

// Make fusion reporting optional so runtimes without ReportFuse can load this plugin.
namespace ge {
namespace fusion {
class GraphFuseInspectorUtils {
public:
    static Status ReportFuse(const std::vector<GNode>& before, const std::vector<GNode>& after,
                             CustomPassContext& context) __attribute__((weak));
};
} // namespace fusion
} // namespace ge

// Weakly import the public TensorDesc methods so pre-API runtimes can load this plugin.
// CANN package and GE component versions are independent: the verified CANN
// 9.3.0 weekly.20261014.01 package reports GE 9.2.0 and provides these methods,
// while the tested older CANN 9.2.0 package also reports GE 9.2.0 but lacks them.
// The GE version alone therefore cannot establish public API availability.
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
// Minimum GE component version for "ge-compiler", not the CANN package version.
// The verified CANN 9.3 weekly package still reports GE 9.2; also check the APIs.
constexpr int32_t TARGET_VERSION = 90200000;
constexpr int64_t BIAS_INPUT = 2;
constexpr int64_t SCALE_INPUT = 1;
constexpr uint32_t SCALE_MASK = 0xffffe000U;
constexpr uint64_t OFFSET_MASK = 0x00001fe000000000ULL;
constexpr uint64_t OFFSET_SIGN = 0x0000200000000000ULL;
constexpr uint64_t SIGN_FLAG = 0x0000400000000000ULL;
constexpr uint32_t OFFSET_SHIFT = 37;

// Matched nodes and prepared descriptors belong to one candidate. Failed matches and subsequent graphs cannot reuse it.
struct FusionMatch {
    FusionMatch(const GNode& source, const GNode& quant, const GNode& last, bool three)
        : matmul(source), dequantOrRequant(quant), outputNode(last), isThreeNodePattern(three)
    {}
    // Two-node: outputNode == dequantOrRequant; three-node: outputNode is AscendQuant.
    GNode matmul;
    GNode dequantOrRequant;
    GNode outputNode;
    bool isThreeNodePattern = false;
    bool isWeightOnly = false;
    bool transposeA = false;
    bool transposeB = false;
    // Descriptors are normalized by PrepareFusionMatch before any graph mutation.
    TensorDesc x1Desc;
    TensorDesc x2Desc;
    TensorDesc scaleDesc;
    TensorDesc biasDesc;
    TensorDesc outputDesc;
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
    // Probe public declarations and runtime exports, not the CANN package version.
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
    // Query the GE component; a CANN 9.3 package need not report GE 9.3 here.
    return aclsysGetVersionNum(component, &version) == 0 && version >= TARGET_VERSION && PublicOriginApiAvailable();
}

bool IsNodeType(const GNode& node, const char* type)
{
    AscendString actual;
    return node.GetType(actual) == GRAPH_SUCCESS && actual == type;
}

std::string GetNodeName(const GNode& node)
{
    AscendString name;
    (void)node.GetName(name);
    return name.GetString() == nullptr ? "" : name.GetString();
}

std::pair<GNodePtr, int32_t> GetInputSource(const GNode& node, int64_t port)
{
    if (port < 0) {
        return {nullptr, 0};
    }
    const auto input = node.GetInDataNodesAndPortIndexs(port);
    return {input.first, static_cast<int32_t>(input.second)};
}

// Attribute inheritance checks Dequant/Requant first, MatMul second, and Quant last when present.
std::vector<GNode> GetMatchedNodes(const FusionMatch& match)
{
    std::vector<GNode> nodes = {match.dequantOrRequant, match.matmul};
    if (match.isThreeNodePattern) {
        nodes.push_back(match.outputNode);
    }
    return nodes;
}

bool PlatformSupportsFusion(bool requiresExtendedSupport)
{
    fe::PlatformInfo platform;
    fe::OptionalInfo optional;
    // Evaluate the returned capability entries even if the platform query reports failure.
    (void)fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform, optional);
    const auto& caps = platform.ai_core_intrinsic_dtype_map;
    const auto supportsDtype = [&caps](const char* key, const char* dtype) {
        const auto it = caps.find(key);
        return it != caps.end() && std::find(it->second.begin(), it->second.end(), dtype) != it->second.end();
    };
    return caps.count("Intrinsic_fix_pipe_l0c2out") != 0 && caps.count("Intrinsic_data_move_l0c2ub") == 0 &&
           (caps.count("Intrinsic_fix_pipe_l0c2ub") == 0 || supportsDtype("Intrinsic_data_move_l12bt", "bf16")) &&
           (!requiresExtendedSupport || supportsDtype("Intrinsic_mmad", "s8s4"));
}

bool IsSupportedDataFormat(Format format)
{
    const std::set<Format> formats = {FORMAT_ND,    FORMAT_NCHW,  FORMAT_NHWC,  FORMAT_HWCN, FORMAT_CHWN,
                                      FORMAT_NDHWC, FORMAT_NCDHW, FORMAT_DHWCN, FORMAT_DHWNC};
    return formats.count(format) != 0;
}

// Candidate matching and attribute admission.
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
    // Reject conflicting explicitly set execution attributes; unspecified values do not participate.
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

std::vector<FusionMatch> CollectFusionCandidates(const GraphPtr& graph, bool isThreeNodePattern)
{
    std::vector<FusionMatch> result;
    for (auto node : graph->GetDirectNode()) {
        if (!IsNodeType(node, "MatMul") && !IsNodeType(node, "MatMulV2") && !IsNodeType(node, "BatchMatMul") &&
            !IsNodeType(node, "BatchMatMulV2")) {
            continue;
        }
        const auto users = node.GetOutDataNodesAndPortIndexs(0);
        if (users.size() != 1 || !users[0].first) {
            continue;
        }
        const auto& next = *users[0].first;
        if (isThreeNodePattern) {
            if (!IsNodeType(next, "AscendDequant")) {
                continue;
            }
            for (const auto& user : next.GetOutDataNodesAndPortIndexs(0)) {
                if (user.first && IsNodeType(*user.first, "AscendQuant")) {
                    result.push_back({node, next, *user.first, true});
                }
            }
        } else if (IsNodeType(next, "AscendDequant") || IsNodeType(next, "AscendRequant")) {
            result.push_back({node, next, next, false});
        }
    }
    return result;
}

bool HaveSameStreamLabel(const std::vector<GNode>& nodes)
{
    AscendString first("");
    for (const auto& node : nodes) {
        AscendString label("null");
        (void)node.GetAttr("_stream_label", label);
        if (first == "") {
            first = label;
        } else if (first != label) {
            return false;
        }
    }
    return true;
}

std::vector<FusionMatch> FindFusionMatches(const GraphPtr& graph, bool isThreeNodePattern)
{
    std::vector<FusionMatch> matches;
    for (const auto& candidate : CollectFusionCandidates(graph, isThreeNodePattern)) {
        const auto nodes = GetMatchedNodes(candidate);
        // A stream-label conflict cancels all candidates for this pattern, not just this candidate.
        if (!HaveSameStreamLabel(nodes)) {
            return {};
        }
        if (SupportsFusionAttributes(nodes)) {
            matches.push_back(candidate);
        }
    }
    return matches;
}

// Scale lookup and descriptor preparation.
std::set<int32_t> GetConnectedInputPorts(const GraphPtr& graph, const GNode& node)
{
    std::set<int32_t> ports;
    const auto inputCount = node.GetInputsSize();
    for (size_t port = 0; port < inputCount; ++port) {
        if (!GetInputSource(node, port).first) {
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
    const auto nodeName = GetNodeName(node);
    for (const auto& producer : graph->GetDirectNode()) {
        for (size_t output = 0; output < producer.GetOutputsSize(); ++output) {
            for (const auto& consumer : producer.GetOutDataNodesAndPortIndexs(output)) {
                if (consumer.first && GetNodeName(*consumer.first) == nodeName) {
                    ports.insert(consumer.second);
                }
            }
        }
    }
    return ports;
}

// Read direct constant values or constants on the scale producer's input ports.
// Do not recursively evaluate an Identity chain.
bool ReadScaleWeights(const GraphPtr& graph, const GNode& dequantOrRequant, Tensor& weights)
{
    const auto source = GetInputSource(dequantOrRequant, SCALE_INPUT).first;
    if (!source) {
        return false;
    }
    if (IsNodeType(*source, "Const") || IsNodeType(*source, "Constant") || IsNodeType(*source, "PlaceHolder")) {
        return source->GetAttr("value", weights) == GRAPH_SUCCESS && weights.GetData() != nullptr;
    }
    const auto parent = graph->GetParentNode();
    const bool whileBody = parent && (IsNodeType(*parent, "While") || IsNodeType(*parent, "StatelessWhile") ||
                                      IsNodeType(*parent, "_While"));
    if (IsNodeType(*source, "Data")) {
        return !whileBody && dequantOrRequant.GetInputConstData(SCALE_INPUT, weights) == GRAPH_SUCCESS &&
               weights.GetData() != nullptr;
    }
    // Validate every direct Const input; retain the first resolved constant in input-port order.
    bool found = false;
    for (const auto port : GetConnectedInputPorts(graph, *source)) {
        const auto input = GetInputSource(*source, port).first;
        if (!input) {
            continue;
        }
        Tensor current;
        if (IsNodeType(*input, "Const")) {
            if (input->GetAttr("value", current) != GRAPH_SUCCESS || current.GetData() == nullptr) {
                return false;
            }
        } else if (!IsNodeType(*input, "Data") || source->GetInputConstData(port, current) != GRAPH_SUCCESS) {
            continue;
        }
        if (!found) {
            weights = current;
            found = true;
        }
    }
    return found && weights.GetData() != nullptr;
}

bool EncodeScale(const GraphPtr& graph, FusionMatch& match)
{
    Tensor weights;
    float factor = 0;
    float offset = 0;
    if (!ReadScaleWeights(graph, match.dequantOrRequant, weights) || weights.GetData() == nullptr ||
        match.outputNode.GetAttr("scale", factor) != GRAPH_SUCCESS ||
        match.outputNode.GetAttr("offset", offset) != GRAPH_SUCCESS) {
        return false;
    }
    // Reject offsets that cannot be rounded and converted to int64_t safely.
    const double rounded = std::round(static_cast<double>(offset));
    if (!std::isfinite(rounded) || rounded < -0x1p63 || rounded >= 0x1p63) {
        return false;
    }
    const auto integerOffset = static_cast<int64_t>(rounded);
    // Shift an unsigned offset to preserve the packed bits without signed-shift undefined behavior.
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
    match.scaleDesc = TensorDesc(Shape({static_cast<int64_t>(count)}), FORMAT_ND, DT_UINT64);
    match.scaleDesc.SetOriginShape(match.scaleDesc.GetShape());
    match.scaleDesc.SetOriginFormat(FORMAT_ND);
    return SetOriginDataType(match.scaleDesc, DT_UINT64);
}

bool ReadMatmulDescriptors(FusionMatch& match)
{
    if (match.matmul.GetInputsSize() > 3 || match.matmul.GetInputDesc(0, match.x1Desc) != GRAPH_SUCCESS ||
        match.matmul.GetInputDesc(1, match.x2Desc) != GRAPH_SUCCESS ||
        match.matmul.GetOutputDesc(0, match.outputDesc) != GRAPH_SUCCESS) {
        return false;
    }
    const auto x1Type = match.x1Desc.GetDataType();
    if ((x1Type != DT_INT8 && x1Type != DT_FLOAT16 && x1Type != DT_FLOAT) || match.x2Desc.GetDataType() != DT_INT8) {
        return false;
    }
    match.isWeightOnly = x1Type != DT_INT8;
    if (match.isWeightOnly) {
        return match.x1Desc.GetFormat() == FORMAT_ND && match.x2Desc.GetFormat() == FORMAT_ND;
    }
    return IsSupportedDataFormat(match.x1Desc.GetFormat()) &&
           (IsSupportedDataFormat(match.x2Desc.GetFormat()) || match.x2Desc.GetFormat() == FORMAT_FRACTAL_NZ);
}

bool ReadOutputDataType(const FusionMatch& match, DataType& outputType)
{
    TensorDesc outputDesc;
    if (match.outputNode.GetOutputDesc(0, outputDesc) != GRAPH_SUCCESS) {
        return false;
    }
    outputType = outputDesc.GetDataType();
    if (match.isThreeNodePattern) {
        return outputType == DT_INT8;
    }
    return outputType == DT_INT8 || outputType == DT_FLOAT16 || outputType == DT_FLOAT;
}

bool ReadTransposeAttributes(FusionMatch& match)
{
    const bool isBatchMatmul = IsNodeType(match.matmul, "BatchMatMul") || IsNodeType(match.matmul, "BatchMatMulV2");
    return match.matmul.GetAttr(isBatchMatmul ? "adj_x1" : "transpose_x1", match.transposeA) == GRAPH_SUCCESS &&
           match.matmul.GetAttr(isBatchMatmul ? "adj_x2" : "transpose_x2", match.transposeB) == GRAPH_SUCCESS;
}

bool PrepareFusionDescriptors(FusionMatch& match, DataType outputType)
{
    if (!match.isThreeNodePattern && IsNodeType(match.dequantOrRequant, "AscendDequant")) {
        // The fused operator uses FP16 output for the two-node AscendDequant pattern.
        outputType = DT_FLOAT16;
    }
    // Take the output shape from MatMul and the dtype from the selected quantization pattern.
    match.outputDesc = TensorDesc(match.outputDesc.GetShape(), FORMAT_ND, outputType);
    match.outputDesc.SetOriginShape(match.outputDesc.GetShape());
    match.outputDesc.SetOriginFormat(FORMAT_ND);
    if (!SetOriginDataType(match.outputDesc, outputType)) {
        return false;
    }
    match.x1Desc.SetFormat(FORMAT_ND);
    match.x1Desc.SetOriginFormat(FORMAT_ND);
    if (match.x2Desc.GetFormat() != FORMAT_FRACTAL_NZ) {
        match.x2Desc.SetFormat(FORMAT_ND);
        match.x2Desc.SetOriginFormat(FORMAT_ND);
    }
    return !GetInputSource(match.matmul, BIAS_INPUT).first ||
           match.matmul.GetInputDesc(BIAS_INPUT, match.biasDesc) == GRAPH_SUCCESS;
}

bool PrepareFusionMatch(const GraphPtr& graph, FusionMatch& match)
{
    if (!ReadMatmulDescriptors(match) || !PlatformSupportsFusion(match.isWeightOnly || match.isThreeNodePattern)) {
        return false;
    }
    DataType outputType = DT_UNDEFINED;
    if (!ReadOutputDataType(match, outputType) || !ReadTransposeAttributes(match)) {
        return false;
    }
    if (match.isThreeNodePattern) {
        if (!EncodeScale(graph, match)) {
            return false;
        }
    } else if (match.dequantOrRequant.GetInputDesc(SCALE_INPUT, match.scaleDesc) != GRAPH_SUCCESS) {
        return false;
    }
    return PrepareFusionDescriptors(match, outputType);
}

// Output dump metadata and compilation-attribute inheritance.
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

Status InheritCompilationAttributes(const std::vector<GNode>& originals, std::vector<GNode>& replacements)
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
    return GRAPH_SUCCESS;
}

Status InheritEnabledBoolAttributes(const std::vector<GNode>& originals, std::vector<GNode>& replacements)
{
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
    return GRAPH_SUCCESS;
}

// Set _backward only when a matched backward node has a backward data or control input.
// Inspect the original graph before connecting outputs or removing matched nodes.
bool HasBackwardDependency(const std::vector<GNode>& originals)
{
    bool backward = false;
    for (const auto& node : originals) {
        bool value = false;
        (void)node.GetAttr("_backward", value);
        if (!value) {
            continue;
        }
        for (size_t port = 0; port < node.GetInputsSize(); ++port) {
            const auto input = GetInputSource(node, port).first;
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
    return backward;
}

Status InheritCustomImplementation(const std::vector<GNode>& originals, std::vector<GNode>& replacements)
{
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

Status InheritAttributes(const std::vector<GNode>& originals, std::vector<GNode>& replacements)
{
    if (InheritCompilationAttributes(originals, replacements) != GRAPH_SUCCESS ||
        InheritEnabledBoolAttributes(originals, replacements) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    bool backward = HasBackwardDependency(originals);
    if (backward) {
        for (auto& node : replacements) {
            if (node.SetAttr("_backward", backward) != GRAPH_SUCCESS) {
                return GRAPH_FAILED;
            }
        }
    }
    return InheritCustomImplementation(originals, replacements);
}

// Graph mutation: build replacements, connect edges, report, then remove originals.
Status ConnectInput(const GraphPtr& graph, GNode& source, int64_t sourcePort, GNode& target, int64_t targetPort,
                    const TensorDesc& desc)
{
    if (target.UpdateInputDesc(targetPort, desc) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    return graph->AddDataEdge(source, sourcePort, target, targetPort);
}

// Clean up unused constant inputs and bypass surviving consumers when removing the node.
// Snapshot consumers before RemoveNode unlinks their edges.
Status RemoveNodeWithBypass(const GraphPtr& graph, GNode& node, int32_t inputSlots)
{
    std::pair<GNodePtr, int32_t> bypass{nullptr, 0};
    for (int32_t port = 0; port < inputSlots; ++port) {
        const auto input = GetInputSource(node, port);
        if (!input.first) {
            continue;
        }
        if (!IsNodeType(*input.first, "Const") && !IsNodeType(*input.first, "Constant")) {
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
    std::vector<std::pair<GNodePtr, int32_t>> dataUsers;
    for (size_t output = 0; output < node.GetOutputsSize(); ++output) {
        const auto users = node.GetOutDataNodesAndPortIndexs(output);
        dataUsers.insert(dataUsers.end(), users.begin(), users.end());
    }
    // Forward outgoing control edges through the first non-constant data input,
    // or through the first incoming control node when there is no such data input.
    auto controlSource = bypass.first;
    const auto controls = node.GetInControlNodes();
    if (!controlSource && !controls.empty()) {
        controlSource = controls.front();
    }
    const auto controlUsers = node.GetOutControlNodes();
    if (graph->RemoveNode(node) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    if (bypass.first) {
        for (const auto& user : dataUsers) {
            if (!user.first ||
                graph->AddDataEdge(*bypass.first, bypass.second, *user.first, user.second) != GRAPH_SUCCESS) {
                return GRAPH_FAILED;
            }
        }
    }
    if (controlSource) {
        for (const auto& user : controlUsers) {
            if (!user || graph->AddControlEdge(*controlSource, *user) != GRAPH_SUCCESS) {
                return GRAPH_FAILED;
            }
        }
    }
    return GRAPH_SUCCESS;
}

struct FusionInputs {
    std::pair<GNodePtr, int32_t> x1;
    std::pair<GNodePtr, int32_t> x2;
    std::pair<GNodePtr, int32_t> scale;
    std::pair<GNodePtr, int32_t> bias;
};

bool ReadFusionInputs(FusionMatch& match, FusionInputs& inputs)
{
    inputs.x1 = GetInputSource(match.matmul, 0);
    inputs.x2 = GetInputSource(match.matmul, 1);
    inputs.bias = GetInputSource(match.matmul, BIAS_INPUT);
    inputs.scale = GetInputSource(match.dequantOrRequant, SCALE_INPUT);
    // Accept an unconnected optional bias only when the named bias IR slot exists at port 2.
    int32_t biasIndex = -1;
    const bool hasBiasSlot = match.matmul.GetInputIndexByName("bias", biasIndex) == GRAPH_SUCCESS &&
                             biasIndex == BIAS_INPUT;
    return inputs.x1.first && inputs.x2.first && inputs.scale.first && (hasBiasSlot || inputs.bias.first);
}

GNode CreateFusedMatmul(const GraphPtr& graph, const FusionMatch& match)
{
    Builder builder(graph.get());
    builder.OpType(match.isWeightOnly ? "WeightQuantBatchMatmulV2" : "QuantBatchMatmulV3")
        .Name((GetNodeName(match.matmul) + (match.isWeightOnly ? "weightQuantBatchmatmulv2_" : "quantBatchmatmulv3_"))
                  .c_str());
    // Both target operators declare optional bias at port 4.
    if (match.isWeightOnly) {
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
    return builder.IrDefOutputs({{"y", Builder::kEsIrOutputRequired, ""}})
        .InstanceOutputDataType("y", match.outputDesc.GetDataType())
        .InstanceOutputShape("y", match.outputDesc.GetShape().GetDims())
        .InstanceOutputFormat("y", FORMAT_ND)
        .Build();
}

Status SetFusedMatmulAttributes(const FusionMatch& match, GNode& target)
{
    int64_t outputType = static_cast<int64_t>(match.outputDesc.GetDataType());
    int64_t groupSize = 0;
    // GNode::SetAttr takes mutable references in older public SDK headers.
    bool transposeA = match.transposeA;
    bool transposeB = match.transposeB;
    if (target.UpdateOutputDesc(0, match.outputDesc) != GRAPH_SUCCESS ||
        target.SetAttr(match.isWeightOnly ? "transpose_x" : "transpose_x1", transposeA) != GRAPH_SUCCESS ||
        target.SetAttr(match.isWeightOnly ? "transpose_weight" : "transpose_x2", transposeB) != GRAPH_SUCCESS ||
        target.SetAttr("dtype", outputType) != GRAPH_SUCCESS ||
        target.SetAttr("group_size", groupSize) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    int64_t enableUncache = 0;
    if (match.matmul.GetAttr("enable_uncache", enableUncache) == GRAPH_SUCCESS &&
        target.SetAttr("enable_uncache", enableUncache) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}

Status CreateEncodedScale(const GraphPtr& graph, const FusionMatch& match, GNode& constant)
{
    constant = Builder(graph.get())
                   .OpType("Const")
                   .Name((GetNodeName(match.matmul) + "_qbmm_scale").c_str())
                   .IrDefOutputs({{"y", Builder::kEsIrOutputRequired, ""}})
                   .InstanceOutputDataType("y", DT_UINT64)
                   .InstanceOutputShape("y", match.scaleDesc.GetShape().GetDims())
                   .InstanceOutputFormat("y", FORMAT_ND)
                   .Build();
    Tensor value(match.scaleDesc, reinterpret_cast<const uint8_t*>(match.encodedScale.data()),
                 match.encodedScale.size() * sizeof(uint64_t));
    if (constant.SetAttr("value", value) != GRAPH_SUCCESS ||
        constant.UpdateOutputDesc(0, match.scaleDesc) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}

Status ConnectFusionInputs(const GraphPtr& graph, const FusionMatch& match, const FusionInputs& inputs, GNode& target)
{
    if (ConnectInput(graph, *inputs.x1.first, inputs.x1.second, target, 0, match.x1Desc) != GRAPH_SUCCESS ||
        ConnectInput(graph, *inputs.x2.first, inputs.x2.second, target, 1, match.x2Desc) != GRAPH_SUCCESS ||
        ConnectInput(graph, *inputs.scale.first, inputs.scale.second, target, 2, match.scaleDesc) != GRAPH_SUCCESS ||
        (inputs.bias.first &&
         ConnectInput(graph, *inputs.bias.first, inputs.bias.second, target, 4, match.biasDesc) != GRAPH_SUCCESS)) {
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}

Status RedirectFusionOutputs(const GraphPtr& graph, FusionMatch& match, GNode& target)
{
    const auto consumers = match.outputNode.GetOutDataNodesAndPortIndexs(0);
    for (const auto& consumer : consumers) {
        if (!consumer.first ||
            graph->RemoveEdge(match.outputNode, 0, *consumer.first, consumer.second) != GRAPH_SUCCESS ||
            graph->AddDataEdge(target, 0, *consumer.first, consumer.second) != GRAPH_SUCCESS) {
            return GRAPH_FAILED;
        }
    }
    // Copy output dump mappings only when the replaced output has data consumers.
    if (!consumers.empty()) {
        return CopyDumpOutputMapping(match.outputNode, target);
    }
    return GRAPH_SUCCESS;
}

Status ReportFusion(const FusionMatch& match, std::vector<GNode>& replacements, CustomPassContext& context)
{
    if (match.isThreeNodePattern) {
        bool multiOp = true;
        for (auto& node : replacements) {
            if (node.SetAttr("_datadump_is_multiop", multiOp) != GRAPH_SUCCESS) {
                return GRAPH_FAILED;
            }
        }
    }
    // Reporting must run before deletion, while every original node still has an owner graph.
    if (ge::fusion::GraphFuseInspectorUtils::ReportFuse != nullptr) {
        return ge::fusion::GraphFuseInspectorUtils::ReportFuse(GetMatchedNodes(match), replacements, context);
    }
    return GRAPH_SUCCESS;
}

Status RemoveMatchedNodes(const GraphPtr& graph, FusionMatch& match)
{
    if (RemoveNodeWithBypass(graph, match.matmul, 3) != GRAPH_SUCCESS ||
        RemoveNodeWithBypass(graph, match.dequantOrRequant, 2) != GRAPH_SUCCESS ||
        (match.isThreeNodePattern && RemoveNodeWithBypass(graph, match.outputNode, 1) != GRAPH_SUCCESS)) {
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}

Status RewriteFusionMatch(const GraphPtr& graph, FusionMatch& match, CustomPassContext& context)
{
    FusionInputs inputs;
    if (!ReadFusionInputs(match, inputs)) {
        return GRAPH_FAILED;
    }
    auto target = CreateFusedMatmul(graph, match);
    std::vector<GNode> replacements = {target};
    if (SetFusedMatmulAttributes(match, target) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    if (match.isThreeNodePattern) {
        GNode constant;
        if (CreateEncodedScale(graph, match, constant) != GRAPH_SUCCESS) {
            return GRAPH_FAILED;
        }
        inputs.scale = {std::make_shared<GNode>(constant), 0};
        replacements.push_back(constant);
    }
    if (ConnectFusionInputs(graph, match, inputs, target) != GRAPH_SUCCESS ||
        InheritAttributes(GetMatchedNodes(match), replacements) != GRAPH_SUCCESS ||
        RedirectFusionOutputs(graph, match, target) != GRAPH_SUCCESS ||
        ReportFusion(match, replacements, context) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    return RemoveMatchedNodes(graph, match);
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
    // Try the three-node pattern first, then the two-node pattern for MatMuls not yet fused.
    for (const bool isThreeNodePattern : {true, false}) {
        for (auto match : FindFusionMatches(graph, isThreeNodePattern)) {
            if (rewritten.count(GetNodeName(match.matmul)) != 0 || !PrepareFusionMatch(graph, match)) {
                continue;
            }
            const auto status = RewriteFusionMatch(graph, match, context);
            if (status != ge::GRAPH_SUCCESS) {
                return status;
            }
            rewritten.insert(GetNodeName(match.matmul));
            changed = true;
        }
    }
    return changed ? ge::GRAPH_SUCCESS : ge::GRAPH_NOT_CHANGED;
}

// This header macro is the GE component version, not the CANN package version.
// IsTargetVersion separately checks the runtime GE version and public APIs.
#if defined(GE_COMPILER_VERSION_NUM) && GE_COMPILER_VERSION_NUM >= 90200000
REG_FUSION_PASS(MatmulQuantToFixpipeFusionPass)
    .Stage(IsTargetVersion() ? ge::CustomPassStage::kCompatibleInherited : ge::CustomPassStage::kAfterInferShape);
#endif
} // namespace ops
