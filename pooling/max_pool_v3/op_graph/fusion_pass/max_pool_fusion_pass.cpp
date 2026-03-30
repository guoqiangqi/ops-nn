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
 * \file max_pool_fusion_pass.cpp
 * \brief MaxPool fusion into MaxPoolV3 pass
 *   (MaxPool --> MaxPoolV3)
 *
 *         x                            x
 *         |                            |
 *      MaxPool     ==>          MaxPoolV3
 *         |                            |
 *         y                            y
 */

#include "max_pool_fusion_pass.h"

#include <algorithm>
#include <array>
#include <string>
#include <vector>

#include "common/inc/error_util.h"
#include "ge/compliant_node_builder.h"
#include "ge/es_graph_builder.h"
#include "ge/ge_utils.h"
#include "platform/platform_info.h"

using namespace ge;
using namespace fe;
using namespace fusion;

namespace ops {
namespace {
const std::string kPassName = "MaxPoolFusionPass";
const std::array<const char *, 1> kSourceOpTypes = {"MaxPool"};
const std::string kTargetOpType = "MaxPoolV3";
const int64_t kCaptureInput = 0l;
const int64_t kCapturePool = 1l;
const size_t kShapeAttrSize = 4U;

bool IsTargetPlatform()
{
    PlatformInfo platform_info;
    OptionalInfo optional_info;
    OP_LOGE_IF(
        PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_info, optional_info) != SUCCESS,
        false, kPassName.c_str(), "Get platform_info failed.");
    const std::string soc = platform_info.str_info.short_soc_version;
    const bool is_platform910_93 = (soc == "Ascend910_93");
    const bool is_platform950 = (soc == "Ascend950");
    if (!is_platform910_93 && !is_platform950) {
        OPS_LOG_D(kPassName.c_str(), "Platform %s is not supported.", soc.c_str());
        return false;
    }
    return true;
}

bool IsSupportedDtype(const DataType dtype)
{
    static const std::initializer_list<DataType> kSupportedDtypes = {DT_FLOAT, DT_FLOAT16, DT_BF16, DT_INT8,
        DT_INT16, DT_INT32, DT_INT64, DT_UINT8, DT_UINT16};
    return std::find(kSupportedDtypes.begin(), kSupportedDtypes.end(), dtype) != kSupportedDtypes.end();
}

bool GetAttrVector4(const GNode &node, const char *attr_name, std::vector<int64_t> &values)
{
    if (node.GetAttr(attr_name, values) != SUCCESS) {
        OPS_LOG_D(kPassName.c_str(), "Get attr %s failed.", attr_name);
        return false;
    }
    if (values.size() != kShapeAttrSize) {
        OPS_LOG_D(kPassName.c_str(), "Attr %s size %zu is invalid.", attr_name, values.size());
        return false;
    }
    return true;
}

es::EsTensorHolder CreatePatternPool(es::EsGraphBuilder &graph_builder, const char *op_type,
    const std::string &node_name, const es::EsTensorHolder &x)
{
    auto *graph = graph_builder.GetCGraphBuilder()->GetGraph();
    auto pool = es::CompliantNodeBuilder(graph)
                    .OpType(op_type)
                    .Name(node_name.c_str())
                    .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                    .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                    .Build();

    OP_LOGE_IF(
        es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), pool, 0) != GRAPH_SUCCESS,
        es::EsTensorHolder(), kPassName.c_str(), "AddEdgeAndUpdatePeerDesc failed.");

    auto *y_holder = graph_builder.GetCGraphBuilder()->GetTensorHolderFromNode(pool, 0);
    return es::EsTensorHolder(y_holder);
}

es::EsTensorHolder CreateReplacementPoolV3(es::EsGraphBuilder &graph_builder, const es::EsTensorHolder &x,
    const TensorDesc &y_desc, const std::vector<int64_t> &ksize, const std::vector<int64_t> &strides,
    const AscendString &padding_mode, const std::vector<int64_t> &pads, const AscendString &data_format)
{
    auto *graph = graph_builder.GetCGraphBuilder()->GetGraph();
    auto pool_v3 = es::CompliantNodeBuilder(graph)
                       .OpType(kTargetOpType.c_str())
                       .Name("max_pool_v3")
                       .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                       .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                       .IrDefAttrs({{"ksize", es::CompliantNodeBuilder::kEsAttrOptional, "VT_LIST_INT", AttrValue()},
                           {"strides", es::CompliantNodeBuilder::kEsAttrOptional, "VT_LIST_INT", AttrValue()},
                           {"padding_mode", es::CompliantNodeBuilder::kEsAttrOptional, "VT_STRING", AttrValue()},
                           {"pads", es::CompliantNodeBuilder::kEsAttrOptional, "VT_LIST_INT", AttrValue()},
                           {"data_format", es::CompliantNodeBuilder::kEsAttrOptional, "VT_STRING", AttrValue()},
                           {"global_pooling", es::CompliantNodeBuilder::kEsAttrOptional, "VT_BOOL", AttrValue()},
                           {"ceil_mode", es::CompliantNodeBuilder::kEsAttrOptional, "VT_BOOL", AttrValue()}})
                       .InstanceOutputDataType("y", y_desc.GetDataType())
                       .InstanceOutputShape("y", y_desc.GetShape().GetDims())
                       .InstanceOutputFormat("y", y_desc.GetFormat())
                       .Build();

    OP_LOGE_IF(
        es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), pool_v3, 0) != GRAPH_SUCCESS,
        es::EsTensorHolder(), kPassName.c_str(), "AddEdgeAndUpdatePeerDesc failed.");

    std::vector<int64_t> ksize_attr = ksize;
    std::vector<int64_t> strides_attr = strides;
    std::vector<int64_t> pads_attr = pads;
    AscendString padding_mode_attr = padding_mode;
    AscendString data_format_attr = data_format;
    bool global_pooling = false;
    bool ceil_mode = false;

    OP_LOGE_IF(pool_v3.SetAttr("ksize", ksize_attr) != SUCCESS, es::EsTensorHolder(),
        kPassName.c_str(), "Set attr ksize failed.");
    OP_LOGE_IF(pool_v3.SetAttr("strides", strides_attr) != SUCCESS, es::EsTensorHolder(),
        kPassName.c_str(), "Set attr strides failed.");
    OP_LOGE_IF(pool_v3.SetAttr("padding_mode", padding_mode_attr) != SUCCESS, es::EsTensorHolder(),
        kPassName.c_str(), "Set attr padding_mode failed.");
    OP_LOGE_IF(pool_v3.SetAttr("pads", pads_attr) != SUCCESS, es::EsTensorHolder(),
        kPassName.c_str(), "Set attr pads failed.");
    OP_LOGE_IF(pool_v3.SetAttr("data_format", data_format_attr) != SUCCESS,
        es::EsTensorHolder(), kPassName.c_str(), "Set attr data_format failed.");
    OP_LOGE_IF(pool_v3.SetAttr("global_pooling", global_pooling) != SUCCESS, es::EsTensorHolder(),
        kPassName.c_str(), "Set attr global_pooling failed.");
    OP_LOGE_IF(pool_v3.SetAttr("ceil_mode", ceil_mode) != SUCCESS, es::EsTensorHolder(),
        kPassName.c_str(), "Set attr ceil_mode failed.");

    auto *y_holder = graph_builder.GetCGraphBuilder()->GetTensorHolderFromNode(pool_v3, 0);
    return es::EsTensorHolder(y_holder);
}
} // namespace

std::vector<PatternUniqPtr> MaxPoolFusionPass::Patterns()
{
    std::vector<PatternUniqPtr> patterns;
    for (const char *op_type : kSourceOpTypes) {
        auto graph_builder = es::EsGraphBuilder(op_type);
        auto x = graph_builder.CreateInput(0, "x");
        auto y = CreatePatternPool(graph_builder, op_type, std::string(op_type) + "Pattern", x);
        auto graph = graph_builder.BuildAndReset({y});
        auto pattern = std::make_unique<Pattern>(std::move(*graph));
        pattern->CaptureTensor({*x.GetProducer(), 0}).CaptureTensor({*y.GetProducer(), 0});
        patterns.emplace_back(std::move(pattern));
    }
    return patterns;
}

bool MaxPoolFusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& match_result)
{
    if (!IsTargetPlatform()) {
        return false;
    }

    NodeIo input_io;
    OP_LOGE_IF(match_result->GetCapturedTensor(kCaptureInput, input_io) != SUCCESS, false, kPassName.c_str(),
        "Get captured input failed.");
    TensorDesc input_desc;
    OP_LOGE_IF(input_io.node.GetOutputDesc(input_io.index, input_desc) != SUCCESS, false, kPassName.c_str(),
        "Get input desc failed.");
    if (!IsSupportedDtype(input_desc.GetDataType())) {
        return false;
    }

    NodeIo pool_io;
    OP_LOGE_IF(match_result->GetCapturedTensor(kCapturePool, pool_io) != SUCCESS, false, kPassName.c_str(),
        "Get captured pool failed.");
    GNode source_node = pool_io.node;

    std::vector<int64_t> ksize;
    if (!GetAttrVector4(source_node, "ksize", ksize)) {
        return false;
    }
    std::vector<int64_t> strides;
    if (!GetAttrVector4(source_node, "strides", strides)) {
        return false;
    }
    AscendString padding_mode;
    if (source_node.GetAttr("padding", padding_mode) != SUCCESS) {
        return false;
    }
    const std::string padding = padding_mode.GetString();
    if (padding != "SAME" && padding != "VALID") {
        return false;
    }

    Format input_format = input_desc.GetFormat();
    if (input_format != FORMAT_NCHW && input_format != FORMAT_NHWC) {
        return false;
    }
    return true;
}

GraphUniqPtr MaxPoolFusionPass::Replacement(const std::unique_ptr<MatchResult>& match_result)
{
    NodeIo input_io;
    OP_LOGE_IF(match_result->GetCapturedTensor(kCaptureInput, input_io) != SUCCESS, nullptr, kPassName.c_str(),
        "Get captured input failed.");
    TensorDesc input_desc;
    OP_LOGE_IF(input_io.node.GetOutputDesc(input_io.index, input_desc) != SUCCESS, nullptr, kPassName.c_str(),
        "Get input desc failed.");

    NodeIo pool_io;
    OP_LOGE_IF(match_result->GetCapturedTensor(kCapturePool, pool_io) != SUCCESS, nullptr, kPassName.c_str(),
        "Get captured pool failed.");
    GNode source_node = pool_io.node;

    std::vector<int64_t> ksize;
    OP_LOGE_IF(!GetAttrVector4(source_node, "ksize", ksize), nullptr, kPassName.c_str(), "Get ksize failed.");
    std::vector<int64_t> strides;
    OP_LOGE_IF(!GetAttrVector4(source_node, "strides", strides), nullptr, kPassName.c_str(), "Get strides failed.");

    AscendString padding_mode;
    OP_LOGE_IF(source_node.GetAttr("padding", padding_mode) != SUCCESS, nullptr, kPassName.c_str(),
        "Get padding failed.");
    const std::string padding = padding_mode.GetString();

    std::vector<int64_t> pads = {0, 0, 0, 0};
    AscendString data_format;
    if (input_desc.GetFormat() == FORMAT_NHWC) {
        data_format = "NHWC";
    } else {
        data_format = "NCHW";
    }

    TensorDesc y_desc;
    source_node.GetOutputDesc(0, y_desc);

    auto graph_builder = es::EsGraphBuilder("replacement");
    auto r_x = graph_builder.CreateInput(0, "x", input_desc.GetDataType(), input_desc.GetFormat(),
        input_desc.GetShape().GetDims());
    auto r_y = CreateReplacementPoolV3(graph_builder, r_x, y_desc, ksize, strides,
        AscendString(padding.c_str()), pads, data_format);
    auto replace_graph = graph_builder.BuildAndReset({r_y});
    return replace_graph;
}
REG_FUSION_PASS(MaxPoolFusionPass).Stage(CustomPassStage::kCompatibleInheritedStage);

} // namespace ops
