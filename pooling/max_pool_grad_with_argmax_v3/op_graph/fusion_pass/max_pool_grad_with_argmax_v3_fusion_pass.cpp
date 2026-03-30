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
 * \file max_pool_grad_with_argmax_v3_fusion_pass.cpp
 * \brief maxpoolgradwithargmaxv3 fusion pass
 *   (MaxPoolGradWithArgmax V0/V1/V2 --> MaxPoolGradWithArgmaxV3)
 *
 * case1:
 *    x    grad  argmax              x    grad  argmax
 *     \     |     /                  \     |     /
 *  MaxPoolGradWithArgmax   ==>  MaxPoolGradWithArgmaxV3
 *           |                              |
 *           y                              y
 *
 * case2:
 *    x    grad  argmax              x    grad  argmax
 *     \     |     /                  \     |     /
 *  MaxPoolGradWithArgmaxV1  ==>  MaxPoolGradWithArgmaxV3
 *           |                              |
 *           y                              y
 *
 * case3:
 *    x    grad  argmax              x    grad  argmax
 *     \     |     /                  \     |     /
 *  MaxPoolGradWithArgmaxV2  ==>  MaxPoolGradWithArgmaxV3
 *           |                              |
 *           y                              y
 */

#include "max_pool_grad_with_argmax_v3_fusion_pass.h"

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
const std::string kPassName = "MaxPoolGradWithArgmaxV3FusionPass";
const std::array<const char *, 3> kSourceOpTypes = {"MaxPoolGradWithArgmax", "MaxPoolGradWithArgmaxV1",
    "MaxPoolGradWithArgmaxV2"};
const std::string kTargetOpType = "MaxPoolGradWithArgmaxV3";
const int64_t kCaptureX = 0l;
const int64_t kCaptureGrad = 1l;
const int64_t kCapturePool = 2l;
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

bool BuildV3Attrs(const GNode &source_node, const Format input_format, const bool is_v0, const bool is_v2,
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

    if ((input_format == FORMAT_NCHW) && is_v2) {
        ksize_v3 = {ksize[2], ksize[3]};
        strides_v3 = {strides[2], strides[3]};
    } else {
        ksize_v3 = {ksize[1], ksize[2]};
        strides_v3 = {strides[1], strides[2]};
    }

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
            pads_v3 = {0, 0};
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

es::EsTensorHolder CreatePatternPoolGrad(es::EsGraphBuilder &graph_builder, const char *op_type,
    const std::string &node_name, const es::EsTensorHolder &x, const es::EsTensorHolder &grad,
    const es::EsTensorHolder &argmax)
{
    auto *graph = graph_builder.GetCGraphBuilder()->GetGraph();
    auto pool = es::CompliantNodeBuilder(graph)
                    .OpType(op_type)
                    .Name(node_name.c_str())
                    .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                        {"grad", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                        {"argmax", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                    .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                    .Build();

    OP_LOGE_IF(
        es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), pool, 0) != GRAPH_SUCCESS,
        es::EsTensorHolder(), kPassName.c_str(), "AddEdgeAndUpdatePeerDesc for x failed.");
    OP_LOGE_IF(
        es::AddEdgeAndUpdatePeerDesc(*graph, *grad.GetProducer(), grad.GetProducerOutIndex(), pool, 1) != GRAPH_SUCCESS,
        es::EsTensorHolder(), kPassName.c_str(), "AddEdgeAndUpdatePeerDesc for grad failed.");
    OP_LOGE_IF(es::AddEdgeAndUpdatePeerDesc(*graph, *argmax.GetProducer(), argmax.GetProducerOutIndex(), pool, 2) !=
                   GRAPH_SUCCESS,
        es::EsTensorHolder(), kPassName.c_str(), "AddEdgeAndUpdatePeerDesc for argmax failed.");

    auto *y_holder = graph_builder.GetCGraphBuilder()->GetTensorHolderFromNode(pool, 0);
    return es::EsTensorHolder(y_holder);
}

es::EsTensorHolder CreateReplacementPoolGradV3(es::EsGraphBuilder &graph_builder, const es::EsTensorHolder &x,
    const es::EsTensorHolder &grad, const es::EsTensorHolder &argmax, const TensorDesc &y_desc,
    const std::vector<int64_t> &ksize, const std::vector<int64_t> &strides, const std::vector<int64_t> &pads,
    const std::vector<int64_t> &dilation, const bool has_dilation, const bool ceil_mode, const int64_t dtype,
    const AscendString &data_format)
{
    auto *graph = graph_builder.GetCGraphBuilder()->GetGraph();
    auto pool_v3 = es::CompliantNodeBuilder(graph)
                       .OpType(kTargetOpType.c_str())
                       .Name("max_pool_grad_with_argmax_v3")
                       .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                           {"grad", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                           {"argmax", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                       .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                       .IrDefAttrs({{"ksize", es::CompliantNodeBuilder::kEsAttrOptional, "VT_LIST_INT", AttrValue()},
                           {"strides", es::CompliantNodeBuilder::kEsAttrOptional, "VT_LIST_INT", AttrValue()},
                           {"pads", es::CompliantNodeBuilder::kEsAttrOptional, "VT_LIST_INT", AttrValue()},
                           {"dilation", es::CompliantNodeBuilder::kEsAttrOptional, "VT_LIST_INT", AttrValue()},
                           {"ceil_mode", es::CompliantNodeBuilder::kEsAttrOptional, "VT_BOOL", AttrValue()},
                           {"dtype", es::CompliantNodeBuilder::kEsAttrOptional, "VT_INT", AttrValue()},
                           {"data_format", es::CompliantNodeBuilder::kEsAttrOptional, "VT_STRING", AttrValue()}})
                       .InstanceOutputDataType("y", y_desc.GetDataType())
                       .InstanceOutputShape("y", y_desc.GetShape().GetDims())
                       .InstanceOutputFormat("y", y_desc.GetFormat())
                       .Build();

    OP_LOGE_IF(
        es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), pool_v3, 0) != GRAPH_SUCCESS,
        es::EsTensorHolder(), kPassName.c_str(), "AddEdgeAndUpdatePeerDesc for x failed.");
    OP_LOGE_IF(es::AddEdgeAndUpdatePeerDesc(*graph, *grad.GetProducer(), grad.GetProducerOutIndex(), pool_v3, 1) !=
                   GRAPH_SUCCESS,
        es::EsTensorHolder(), kPassName.c_str(), "AddEdgeAndUpdatePeerDesc for grad failed.");
    OP_LOGE_IF(es::AddEdgeAndUpdatePeerDesc(*graph, *argmax.GetProducer(), argmax.GetProducerOutIndex(), pool_v3, 2) !=
                   GRAPH_SUCCESS,
        es::EsTensorHolder(), kPassName.c_str(), "AddEdgeAndUpdatePeerDesc for argmax failed.");

    std::vector<int64_t> ksize_attr = ksize;
    std::vector<int64_t> strides_attr = strides;
    std::vector<int64_t> pads_attr = pads;
    std::vector<int64_t> dilation_attr = dilation;
    bool ceil_mode_attr = ceil_mode;
    int64_t dtype_attr = dtype;
    AscendString data_format_attr = data_format;
    OP_LOGE_IF(pool_v3.SetAttr("ksize", ksize_attr) != SUCCESS, es::EsTensorHolder(),
        kPassName.c_str(), "Set attr ksize failed.");
    OP_LOGE_IF(pool_v3.SetAttr("strides", strides_attr) != SUCCESS, es::EsTensorHolder(),
        kPassName.c_str(), "Set attr strides failed.");
    OP_LOGE_IF(pool_v3.SetAttr("pads", pads_attr) != SUCCESS, es::EsTensorHolder(),
        kPassName.c_str(), "Set attr pads failed.");
    if (has_dilation) {
        OP_LOGE_IF(pool_v3.SetAttr("dilation", dilation_attr) != SUCCESS, es::EsTensorHolder(),
            kPassName.c_str(), "Set attr dilation failed.");
    }
    OP_LOGE_IF(pool_v3.SetAttr("ceil_mode", ceil_mode_attr) != SUCCESS, es::EsTensorHolder(),
        kPassName.c_str(), "Set attr ceil_mode failed.");
    OP_LOGE_IF(pool_v3.SetAttr("dtype", dtype_attr) != SUCCESS, es::EsTensorHolder(),
        kPassName.c_str(), "Set attr dtype failed.");
    OP_LOGE_IF(pool_v3.SetAttr("data_format", data_format_attr) != SUCCESS,
        es::EsTensorHolder(), kPassName.c_str(), "Set attr data_format failed.");

    auto *y_holder = graph_builder.GetCGraphBuilder()->GetTensorHolderFromNode(pool_v3, 0);
    return es::EsTensorHolder(y_holder);
}
} // namespace

std::vector<PatternUniqPtr> MaxPoolGradWithArgmaxV3FusionPass::Patterns()
{
    std::vector<PatternUniqPtr> patterns;
    for (const char *op_type : kSourceOpTypes) {
        auto graph_builder = es::EsGraphBuilder(op_type);
        auto x = graph_builder.CreateInput(0, "x");
        auto grad = graph_builder.CreateInput(1, "grad");
        auto argmax = graph_builder.CreateInput(2, "argmax");
        auto y = CreatePatternPoolGrad(graph_builder, op_type, std::string(op_type) + "Pattern", x, grad, argmax);
        auto graph = graph_builder.BuildAndReset({y});
        auto pattern = std::make_unique<Pattern>(std::move(*graph));
        pattern->CaptureTensor({*x.GetProducer(), 0})
            .CaptureTensor({*grad.GetProducer(), 0})
            .CaptureTensor({*y.GetProducer(), 0});
        patterns.emplace_back(std::move(pattern));
    }
    return patterns;
}

bool MaxPoolGradWithArgmaxV3FusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& match_result)
{
    if (!IsTargetPlatform()) {
        return false;
    }

    NodeIo x_io;
    OP_LOGE_IF(match_result->GetCapturedTensor(kCaptureX, x_io) != SUCCESS, false, kPassName.c_str(),
        "Get captured x failed.");
    TensorDesc x_desc;
    OP_LOGE_IF(x_io.node.GetOutputDesc(x_io.index, x_desc) != SUCCESS, false, kPassName.c_str(),
        "Get x desc failed.");
    if (!IsSupportedDtype(x_desc.GetDataType())) {
        return false;
    }

    NodeIo pool_io;
    OP_LOGE_IF(match_result->GetCapturedTensor(kCapturePool, pool_io) != SUCCESS, false, kPassName.c_str(),
        "Get captured pool failed.");
    GNode source_node = pool_io.node;

    AscendString type;
    source_node.GetType(type);
    const bool is_v0 = (type == "MaxPoolGradWithArgmax");
    const bool is_v2 = (type == "MaxPoolGradWithArgmaxV2");

    std::vector<int64_t> dummy_ksize;
    std::vector<int64_t> dummy_strides;
    std::vector<int64_t> dummy_pads;
    std::vector<int64_t> dummy_dilation;
    AscendString data_format;
    bool has_dilation = false;
    if (!BuildV3Attrs(source_node, x_desc.GetFormat(), is_v0, is_v2, dummy_ksize, dummy_strides, dummy_pads,
            dummy_dilation, data_format, has_dilation)) {
        return false;
    }
    return true;
}

GraphUniqPtr MaxPoolGradWithArgmaxV3FusionPass::Replacement(const std::unique_ptr<MatchResult>& match_result)
{
    NodeIo x_io;
    OP_LOGE_IF(match_result->GetCapturedTensor(kCaptureX, x_io) != SUCCESS, nullptr, kPassName.c_str(),
        "Get captured x failed.");
    TensorDesc x_desc;
    OP_LOGE_IF(x_io.node.GetOutputDesc(x_io.index, x_desc) != SUCCESS, nullptr, kPassName.c_str(),
        "Get x desc failed.");

    NodeIo grad_io;
    OP_LOGE_IF(match_result->GetCapturedTensor(kCaptureGrad, grad_io) != SUCCESS, nullptr, kPassName.c_str(),
        "Get captured grad failed.");
    TensorDesc grad_desc;
    OP_LOGE_IF(grad_io.node.GetOutputDesc(grad_io.index, grad_desc) != SUCCESS, nullptr, kPassName.c_str(),
        "Get grad desc failed.");

    NodeIo pool_io;
    OP_LOGE_IF(match_result->GetCapturedTensor(kCapturePool, pool_io) != SUCCESS, nullptr, kPassName.c_str(),
        "Get captured pool failed.");
    GNode source_node = pool_io.node;

    AscendString source_type;
    source_node.GetType(source_type);
    const bool is_v0 = (source_type == "MaxPoolGradWithArgmax");
    const bool is_v2 = (source_type == "MaxPoolGradWithArgmaxV2");

    std::vector<int64_t> ksize;
    std::vector<int64_t> strides;
    std::vector<int64_t> pads;
    std::vector<int64_t> dilation;
    AscendString data_format;
    bool has_dilation = false;
    if (!BuildV3Attrs(source_node, x_desc.GetFormat(), is_v0, is_v2, ksize, strides, pads, dilation, data_format,
            has_dilation)) {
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

    auto graph_builder = es::EsGraphBuilder("replacement");
    auto r_x = graph_builder.CreateInput(0, "x", x_desc.GetDataType(), x_desc.GetFormat(),
        x_desc.GetShape().GetDims());
    auto r_grad = graph_builder.CreateInput(1, "grad", grad_desc.GetDataType(), grad_desc.GetFormat(),
        grad_desc.GetShape().GetDims());
    auto r_argmax = graph_builder.CreateInput(2, "argmax", DT_INT32, grad_desc.GetFormat(),
        grad_desc.GetShape().GetDims());
    auto r_y = CreateReplacementPoolGradV3(graph_builder, r_x, r_grad, r_argmax, y_desc, ksize, strides, pads,
        dilation, has_dilation, ceil_mode, dtype, data_format);
    auto replace_graph = graph_builder.BuildAndReset({r_y});
    return replace_graph;
}

REG_FUSION_PASS(MaxPoolGradWithArgmaxV3FusionPass).Stage(CustomPassStage::kCompatibleInheritedStage);
} // namespace ops
