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
 *   (MaxPoolWithArgmax V0/V1/V2 --> MaxPoolWithArgmax V3)
 * case1:
 *         x                            x
 *         |                            |
 *  MaxPoolWithArgmax     ==>  MaxPoolWithArgmaxV3
 *      /     \                      /     \
 *     y    argmax                  y     argmax
 *
 * case2:                                                  
 *         x                            x
 *         |                            |
 *  MaxPoolWithArgmaxV1   ==>  MaxPoolWithArgmaxV3
 *      /     \                      /     \
 *     y    argmax                  y     argmax
 *
 * case3:                                                  
 *         x                            x
 *         |                            |
 *  MaxPoolWithArgmaxV2   ==>  MaxPoolWithArgmaxV3
 *      /     \                      /     \
 *     y    argmax                  y     argmax
 */
 
#include "max_pool_with_argmax_v3_fusion_pass.h"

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
const std::string kPassName = "MaxPoolWithArgmaxV3FusionPass";
const std::array<const char *, 3> kSourceOpTypes = {"MaxPoolWithArgmax", "MaxPoolWithArgmaxV1", "MaxPoolWithArgmaxV2"};
const std::string kTargetOpType = "MaxPoolWithArgmaxV3";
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
    static const std::initializer_list<DataType> kSupportedDtypes = {DT_FLOAT, DT_FLOAT16, DT_BF16};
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

void ComputeSamePadding(const int64_t input_size, const int64_t ksize, const int64_t stride,
    int64_t &pad_begin, int64_t &pad_end)
{
    const int64_t output_size = (input_size + stride - 1) / stride;
    const int64_t total_pad = std::max(static_cast<int64_t>(0), (output_size - 1) * stride + ksize - input_size);
    pad_begin = total_pad / 2;
    pad_end = total_pad - pad_begin;
}

bool BuildV3Attrs(const GNode &source_node, const Format input_format, const bool is_v0, const bool is_v2,
    const std::vector<int64_t> &input_dims,
    std::vector<int64_t> &ksize_v3, std::vector<int64_t> &strides_v3, std::vector<int64_t> &pads_v3,
    std::vector<int64_t> &dilation_v3, AscendString &data_format, bool &has_dilation)
{
    std::vector<int64_t> ksize;
    if (!GetAttrVector4(source_node, "ksize", ksize)) {
        return false;
    }
    std::vector<int64_t> strides;
    if (!GetAttrVector4(source_node, "strides", strides)) {
        return false;
    }

    const bool is_nchw_v2 = (input_format == FORMAT_NCHW) && is_v2;
    const size_t h_idx = is_nchw_v2 ? 2U : 1U;
    const size_t w_idx = is_nchw_v2 ? 3U : 2U;
    ksize_v3 = {ksize[h_idx], ksize[w_idx]};
    strides_v3 = {strides[h_idx], strides[w_idx]};

    if (is_v0) {
        AscendString padding_mode;
        if (source_node.GetAttr("padding", padding_mode) != SUCCESS) {
            OPS_LOG_D(kPassName.c_str(), "Get attr padding failed.");
            return false;
        }
        const std::string padding = padding_mode.GetString();
        if (padding == "VALID") {
            pads_v3 = {0, 0};
        } else if (padding == "SAME") {
            const size_t h_dim = is_nchw_v2 ? 2U : 1U;
            const size_t w_dim = is_nchw_v2 ? 3U : 2U;
            int64_t pad_h_begin = 0;
            int64_t pad_h_end = 0;
            int64_t pad_w_begin = 0;
            int64_t pad_w_end = 0;
            ComputeSamePadding(input_dims[h_dim], ksize_v3[0], strides_v3[0], pad_h_begin, pad_h_end);
            ComputeSamePadding(input_dims[w_dim], ksize_v3[1], strides_v3[1], pad_w_begin, pad_w_end);
            pads_v3 = {pad_h_begin + pad_h_end, pad_w_begin + pad_w_end};
        } else {
            OPS_LOG_D(kPassName.c_str(), "Padding mode %s is not supported.", padding.c_str());
            return false;
        }
    } else {
        std::vector<int64_t> pads;
        if (!GetAttrVector4(source_node, "pads", pads)) {
            return false;
        }
        pads_v3 = {pads[1], pads[2]};
    }

    std::vector<int64_t> dilation;
    has_dilation = (source_node.GetAttr("dilation", dilation) == SUCCESS);
    if (has_dilation) {
        if (dilation.size() != kShapeAttrSize) {
            OPS_LOG_D(kPassName.c_str(), "Attr dilation size %zu is invalid.", dilation.size());
            return false;
        }
        if ((input_format == FORMAT_NCHW) && is_v2) {
            dilation_v3 = {dilation[2], dilation[3]};
        } else {
            dilation_v3 = {dilation[1], dilation[2]};
        }
    }

    if (input_format == FORMAT_NHWC) {
        data_format = "NHWC";
    } else if (input_format == FORMAT_NCHW) {
        data_format = "NCHW";
    } else {
        OPS_LOG_D(kPassName.c_str(), "Format %d is not supported.", input_format);
        return false;
    }
    return true;
}

std::pair<es::EsTensorHolder, es::EsTensorHolder> CreatePatternPool(
    es::EsGraphBuilder &graph_builder, const char *op_type, const std::string &node_name, const es::EsTensorHolder &x)
{
    const std::pair<es::EsTensorHolder, es::EsTensorHolder> empty_outputs = {es::EsTensorHolder(), es::EsTensorHolder()};
    auto *graph = graph_builder.GetCGraphBuilder()->GetGraph();
    auto pool = es::CompliantNodeBuilder(graph)
                    .OpType(op_type)
                    .Name(node_name.c_str())
                    .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                    .IrDefOutputs({
                        {"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
                        {"argmax", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                    .Build();

    OP_LOGE_IF(
        es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), pool, 0) != GRAPH_SUCCESS,
        empty_outputs, kPassName.c_str(), "AddEdgeAndUpdatePeerDesc failed.");

    auto *y_holder = graph_builder.GetCGraphBuilder()->GetTensorHolderFromNode(pool, 0);
    auto *argmax_holder = graph_builder.GetCGraphBuilder()->GetTensorHolderFromNode(pool, 1);
    return {es::EsTensorHolder(y_holder), es::EsTensorHolder(argmax_holder)};
}

std::pair<es::EsTensorHolder, es::EsTensorHolder> CreateReplacementPool(es::EsGraphBuilder &graph_builder,
    const es::EsTensorHolder &x, const TensorDesc &y_desc, const TensorDesc &argmax_desc,
    const std::vector<int64_t> &ksize, const std::vector<int64_t> &strides, const std::vector<int64_t> &pads,
    const std::vector<int64_t> &dilation, const bool has_dilation, const bool ceil_mode, const int64_t dtype,
    const AscendString &data_format)
{
    const std::pair<es::EsTensorHolder, es::EsTensorHolder> empty_outputs = {es::EsTensorHolder(), es::EsTensorHolder()};
    auto *graph = graph_builder.GetCGraphBuilder()->GetGraph();
    auto pool_v3 = es::CompliantNodeBuilder(graph)
                       .OpType(kTargetOpType.c_str())
                       .Name("max_pool_with_argmax_v3")
                       .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                       .IrDefOutputs({
                           {"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
                           {"argmax", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                       .IrDefAttrs({
                           {"ksize", es::CompliantNodeBuilder::kEsAttrOptional, "VT_LIST_INT", AttrValue()},
                           {"strides", es::CompliantNodeBuilder::kEsAttrOptional, "VT_LIST_INT", AttrValue()},
                           {"pads", es::CompliantNodeBuilder::kEsAttrOptional, "VT_LIST_INT", AttrValue()},
                           {"dilation", es::CompliantNodeBuilder::kEsAttrOptional, "VT_LIST_INT", AttrValue()},
                           {"ceil_mode", es::CompliantNodeBuilder::kEsAttrOptional, "VT_BOOL", AttrValue()},
                           {"dtype", es::CompliantNodeBuilder::kEsAttrOptional, "VT_INT", AttrValue()},
                           {"data_format", es::CompliantNodeBuilder::kEsAttrOptional, "VT_STRING", AttrValue()}})
                       .InstanceOutputDataType("y", y_desc.GetDataType())
                       .InstanceOutputShape("y", y_desc.GetShape().GetDims())
                       .InstanceOutputFormat("y", y_desc.GetFormat())
                       .InstanceOutputDataType("argmax", argmax_desc.GetDataType())
                       .InstanceOutputShape("argmax", argmax_desc.GetShape().GetDims())
                       .InstanceOutputFormat("argmax", argmax_desc.GetFormat())
                       .Build();

    OP_LOGE_IF(
        es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), pool_v3, 0) != GRAPH_SUCCESS,
        empty_outputs, kPassName.c_str(), "AddEdgeAndUpdatePeerDesc failed.");

    std::vector<int64_t> ksize_attr = ksize;
    std::vector<int64_t> strides_attr = strides;
    std::vector<int64_t> pads_attr = pads;
    std::vector<int64_t> dilation_attr = dilation;
    bool ceil_mode_attr = ceil_mode;
    int64_t dtype_attr = dtype;
    AscendString data_format_attr = data_format;
    OP_LOGE_IF(pool_v3.SetAttr("ksize", ksize_attr) != SUCCESS, empty_outputs,
        kPassName.c_str(), "Set attr ksize failed.");
    OP_LOGE_IF(pool_v3.SetAttr("strides", strides_attr) != SUCCESS, empty_outputs,
        kPassName.c_str(), "Set attr strides failed.");
    OP_LOGE_IF(pool_v3.SetAttr("pads", pads_attr) != SUCCESS, empty_outputs,
        kPassName.c_str(), "Set attr pads failed.");
    if (has_dilation) {
        OP_LOGE_IF(pool_v3.SetAttr("dilation", dilation_attr) != SUCCESS, empty_outputs,
            kPassName.c_str(), "Set attr dilation failed.");
    }
    OP_LOGE_IF(pool_v3.SetAttr("ceil_mode", ceil_mode_attr) != SUCCESS, empty_outputs,
        kPassName.c_str(), "Set attr ceil_mode failed.");
    OP_LOGE_IF(pool_v3.SetAttr("dtype", dtype_attr) != SUCCESS, empty_outputs,
        kPassName.c_str(), "Set attr dtype failed.");
    OP_LOGE_IF(pool_v3.SetAttr("data_format", data_format_attr) != SUCCESS,
        empty_outputs, kPassName.c_str(), "Set attr data_format failed.");

    auto *y_holder = graph_builder.GetCGraphBuilder()->GetTensorHolderFromNode(pool_v3, 0);
    auto *argmax_holder = graph_builder.GetCGraphBuilder()->GetTensorHolderFromNode(pool_v3, 1);
    return {es::EsTensorHolder(y_holder), es::EsTensorHolder(argmax_holder)};
}
} // namespace

std::vector<PatternUniqPtr> MaxPoolWithArgmaxV3FusionPass::Patterns()
{
    std::vector<PatternUniqPtr> patterns;
    for (const char *op_type : kSourceOpTypes) {
        auto graph_builder = es::EsGraphBuilder(op_type);
        auto x = graph_builder.CreateInput(0);
        auto outputs = CreatePatternPool(graph_builder, op_type, std::string(op_type) + "Pattern", x);
        auto graph = graph_builder.BuildAndReset({outputs.first, outputs.second});
        auto pattern = std::make_unique<Pattern>(std::move(*graph));
        pattern->CaptureTensor({*x.GetProducer(), 0}).CaptureTensor({*outputs.first.GetProducer(), 0});
        patterns.emplace_back(std::move(pattern));
    }
    return patterns;
}

bool MaxPoolWithArgmaxV3FusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& match_result)
{
    if (!IsTargetPlatform()) {
        return false;
    }

    NodeIo input;
    OP_LOGE_IF(match_result->GetCapturedTensor(kCaptureInput, input) != SUCCESS, false, kPassName.c_str(),
        "Get captured input failed.");
    TensorDesc input_desc;
    OP_LOGE_IF(input.node.GetOutputDesc(input.index, input_desc) != SUCCESS, false, kPassName.c_str(),
        "Get input desc failed.");
    if (!IsSupportedDtype(input_desc.GetDataType())) {
        return false;
    }

    NodeIo pool_output;
    OP_LOGE_IF(match_result->GetCapturedTensor(kCapturePool, pool_output) != SUCCESS, false, kPassName.c_str(),
        "Get captured pool failed.");
    GNode pool_node = pool_output.node;

    std::vector<int64_t> dummy_ksize;
    std::vector<int64_t> dummy_strides;
    std::vector<int64_t> dummy_pads;
    std::vector<int64_t> dummy_dilation;
    AscendString data_format;
    bool has_dilation = false;

    AscendString type;
    pool_node.GetType(type);
    const bool is_v0 = (type == "MaxPoolWithArgmax");
    const bool is_v2 = (type == "MaxPoolWithArgmaxV2");
    if (!BuildV3Attrs(pool_node, input_desc.GetFormat(), is_v0, is_v2, input_desc.GetShape().GetDims(),
            dummy_ksize, dummy_strides, dummy_pads, dummy_dilation, data_format, has_dilation)) {
        return false;
    }
    return true;
}

GraphUniqPtr MaxPoolWithArgmaxV3FusionPass::Replacement(const std::unique_ptr<MatchResult>& match_result)
{
    NodeIo input_node;
    OP_LOGE_IF(match_result->GetCapturedTensor(kCaptureInput, input_node) != SUCCESS, nullptr, kPassName.c_str(),
        "Get captured input failed.");
    TensorDesc input_desc;
    OP_LOGE_IF(input_node.node.GetOutputDesc(input_node.index, input_desc) != SUCCESS, nullptr, kPassName.c_str(),
        "Get input desc failed.");

    NodeIo pool_output;
    OP_LOGE_IF(match_result->GetCapturedTensor(kCapturePool, pool_output) != SUCCESS, nullptr, kPassName.c_str(),
        "Get captured pool failed.");
    GNode source_node = pool_output.node;

    AscendString source_type;
    source_node.GetType(source_type);
    const bool is_v0 = (source_type == "MaxPoolWithArgmax");
    const bool is_v2 = (source_type == "MaxPoolWithArgmaxV2");

    std::vector<int64_t> ksize;
    std::vector<int64_t> strides;
    std::vector<int64_t> pads;
    std::vector<int64_t> dilation;
    AscendString data_format;
    bool has_dilation = false;
    if (!BuildV3Attrs(source_node, input_desc.GetFormat(), is_v0, is_v2, input_desc.GetShape().GetDims(),
            ksize, strides, pads, dilation, data_format, has_dilation)) {
        return nullptr;
    }

    bool ceil_mode = false;
    (void)source_node.GetAttr("ceil_mode", ceil_mode);
    int32_t dtype_i32 = 3;
    if (source_node.GetAttr("dtype", dtype_i32) != SUCCESS) {
        dtype_i32 = 3;
    }
    int64_t dtype = static_cast<int64_t>(dtype_i32);

    TensorDesc y_desc;
    source_node.GetOutputDesc(0, y_desc);
    TensorDesc argmax_desc;
    source_node.GetOutputDesc(1, argmax_desc);
    argmax_desc.SetDataType(DT_INT32);

    auto graph_builder = es::EsGraphBuilder("replacement");
    auto x = graph_builder.CreateInput(0, "x", input_desc.GetDataType(), input_desc.GetFormat(), input_desc.GetShape().GetDims());
    auto outputs = CreateReplacementPool(
        graph_builder, x, y_desc, argmax_desc, ksize, strides, pads, dilation, has_dilation, ceil_mode, dtype, data_format);
    auto replace_graph = graph_builder.BuildAndReset({outputs.first, outputs.second});
    return replace_graph;
}

REG_FUSION_PASS(MaxPoolWithArgmaxV3FusionPass).Stage(CustomPassStage::kCompatibleInheritedStage);
} // namespace ops
