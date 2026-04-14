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
 * \file max_pool_with_argmax_v3_fusion_pass.cpp
 * \brief MaxPoolWithArgmax V0/V1/V2 fusion into MaxPoolWithArgmaxV3 pass
 *   (MaxPoolWithArgmax/MaxPoolWithArgmaxV1/MaxPoolWithArgmaxV2 --> MaxPoolWithArgmaxV3)
 *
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
#include "es_nn_ops.h"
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
const int64_t kCaptureInput = 0L;
const int64_t kCapturePool = 1L;
const size_t kShapeAttrSize = 4U;

bool IsTargetPlatform()
{
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    OP_LOGE_IF(
        PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS,
        false, kPassName.c_str(), "Get platform_info failed.");
    const std::string soc = platformInfo.str_info.short_soc_version;
    const bool isPlatform91093 = (soc == "Ascend910_93");
    const bool isPlatform950 = (soc == "Ascend950");
    if (!isPlatform91093 && !isPlatform950) {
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

bool GetAttrVector4(const GNode &node, const char *attrName, std::vector<int64_t> &values)
{
    if (node.GetAttr(attrName, values) != SUCCESS) {
        OPS_LOG_D(kPassName.c_str(), "Get attr %s failed.", attrName);
        return false;
    }
    if (values.size() != kShapeAttrSize) {
        OPS_LOG_D(kPassName.c_str(), "Attr %s size %zu is invalid.", attrName, values.size());
        return false;
    }
    return true;
}

<<<<<<< HEAD:pooling/max_pool_with_argmax_v3/op_graph/fussion_pass/max_pool_with_argmax_v3_fusion_pass.cpp
bool BuildV3Attrs(const GNode &source_node, const Format input_format, const bool is_v0, const bool is_v2,
    std::vector<int64_t> &ksize_v3, std::vector<int64_t> &strides_v3, std::vector<int64_t> &pads_v3,
    std::vector<int64_t> &dilation_v3, AscendString &data_format, bool &has_dilation)
=======
void ComputeSamePadding(const int64_t inputSize, const int64_t ksize, const int64_t stride,
    int64_t &padBegin, int64_t &padEnd)
{
    const int64_t outputSize = (inputSize + stride - 1) / stride;
    const int64_t totalPad = std::max(static_cast<int64_t>(0), (outputSize - 1) * stride + ksize - inputSize);
    padBegin = totalPad / 2;
    padEnd = totalPad - padBegin;
}

bool BuildV3Attrs(const GNode &sourceNode, const Format inputFormat, const bool isV0, const bool isV2,
    const std::vector<int64_t> &inputDims,
    std::vector<int64_t> &ksizeV3, std::vector<int64_t> &stridesV3, std::vector<int64_t> &padsV3,
    std::vector<int64_t> &dilationV3, AscendString &dataFormat, bool &hasDilation)
>>>>>>> 504c0a819 (fix format):pooling/max_pool_with_argmax_v3/op_graph/fusion_pass/max_pool_with_argmax_v3_fusion_pass.cpp
{
    std::vector<int64_t> ksize;
    if (!GetAttrVector4(sourceNode, "ksize", ksize)) {
        return false;
    }
    std::vector<int64_t> strides;
    if (!GetAttrVector4(sourceNode, "strides", strides)) {
        return false;
    }

<<<<<<< HEAD:pooling/max_pool_with_argmax_v3/op_graph/fussion_pass/max_pool_with_argmax_v3_fusion_pass.cpp
    if ((input_format == FORMAT_NCHW) && is_v2) {
        ksize_v3 = {ksize[2], ksize[3]};
        strides_v3 = {strides[2], strides[3]};
    } else {
        ksize_v3 = {ksize[1], ksize[2]};
        strides_v3 = {strides[1], strides[2]};
    }
=======
    const bool isNchwV2 = (inputFormat == FORMAT_NCHW) && isV2;
    const size_t hIdx = isNchwV2 ? 2U : 1U;
    const size_t wIdx = isNchwV2 ? 3U : 2U;
    ksizeV3 = {ksize[hIdx], ksize[wIdx]};
    stridesV3 = {strides[hIdx], strides[wIdx]};
>>>>>>> 504c0a819 (fix format):pooling/max_pool_with_argmax_v3/op_graph/fusion_pass/max_pool_with_argmax_v3_fusion_pass.cpp

    if (isV0) {
        AscendString paddingMode;
        if (sourceNode.GetAttr("padding", paddingMode) != SUCCESS) {
            OPS_LOG_D(kPassName.c_str(), "Get attr padding failed.");
            return false;
        }
        const std::string padding = paddingMode.GetString();
        if (padding == "VALID") {
<<<<<<< HEAD:pooling/max_pool_with_argmax_v3/op_graph/fussion_pass/max_pool_with_argmax_v3_fusion_pass.cpp
            pads_v3 = {0, 0};
=======
            padsV3 = {0, 0};
        } else if (padding == "SAME") {
            const size_t hDim = isNchwV2 ? 2U : 1U;
            const size_t wDim = isNchwV2 ? 3U : 2U;
            int64_t padHBegin = 0;
            int64_t padHEnd = 0;
            int64_t padWBegin = 0;
            int64_t padWEnd = 0;
            ComputeSamePadding(inputDims[hDim], ksizeV3[0], stridesV3[0], padHBegin, padHEnd);
            ComputeSamePadding(inputDims[wDim], ksizeV3[1], stridesV3[1], padWBegin, padWEnd);
            padsV3 = {padHBegin + padHEnd, padWBegin + padWEnd};
>>>>>>> 504c0a819 (fix format):pooling/max_pool_with_argmax_v3/op_graph/fusion_pass/max_pool_with_argmax_v3_fusion_pass.cpp
        } else {
            OPS_LOG_D(kPassName.c_str(), "Padding mode %s is not supported.", padding.c_str());
            return false;
        }
    } else {
        std::vector<int64_t> pads;
        if (!GetAttrVector4(sourceNode, "pads", pads)) {
            return false;
        }
        padsV3 = {pads[1], pads[2]};
    }

    std::vector<int64_t> dilation;
    hasDilation = (sourceNode.GetAttr("dilation", dilation) == SUCCESS);
    if (hasDilation) {
        if (dilation.size() != kShapeAttrSize) {
            OPS_LOG_D(kPassName.c_str(), "Attr dilation size %zu is invalid.", dilation.size());
            return false;
        }
        if ((inputFormat == FORMAT_NCHW) && isV2) {
            dilationV3 = {dilation[2], dilation[3]};
        } else {
            dilationV3 = {dilation[1], dilation[2]};
        }
    }

    if (inputFormat == FORMAT_NHWC) {
        dataFormat = "NHWC";
    } else if (inputFormat == FORMAT_NCHW) {
        dataFormat = "NCHW";
    } else {
        OPS_LOG_D(kPassName.c_str(), "Format %d is not supported.", inputFormat);
        return false;
    }
    return true;
}

std::pair<es::EsTensorHolder, es::EsTensorHolder> CreatePatternPool(
    es::EsGraphBuilder &graphBuilder, const char *opType, const std::string &nodeName, const es::EsTensorHolder &x)
{
    const std::pair<es::EsTensorHolder, es::EsTensorHolder> emptyOutputs = {es::EsTensorHolder(), es::EsTensorHolder()};
    auto *graph = graphBuilder.GetCGraphBuilder()->GetGraph();
    auto pool = es::CompliantNodeBuilder(graph)
                    .OpType(opType)
                    .Name(nodeName.c_str())
                    .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                    .IrDefOutputs({
                        {"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
                        {"argmax", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                    .Build();

    OP_LOGE_IF(
        es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), pool, 0) != GRAPH_SUCCESS,
        emptyOutputs, kPassName.c_str(), "AddEdgeAndUpdatePeerDesc failed.");

    auto *yHolder = graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(pool, 0);
    auto *argmaxHolder = graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(pool, 1);
    return {es::EsTensorHolder(yHolder), es::EsTensorHolder(argmaxHolder)};
}
} // namespace

std::vector<PatternUniqPtr> MaxPoolWithArgmaxV3FusionPass::Patterns()
{
    std::vector<PatternUniqPtr> patterns;
    for (const char *opType : kSourceOpTypes) {
        auto graphBuilder = es::EsGraphBuilder(opType);
        auto x = graphBuilder.CreateInput(0);
        std::pair<es::EsTensorHolder, es::EsTensorHolder> outputs;

        if (std::string(opType) == "MaxPoolWithArgmax") {
            // V0: 有 ES API，直接用 es::MaxPoolWithArgmax()
            auto result = es::MaxPoolWithArgmax(x, {1, 1, 1, 1}, {1, 1, 1, 1}, "VALID");
            outputs = {result.y, result.argmax};
        } else {
            // V1/V2: 无 ES API，用 CompliantNodeBuilder
            outputs = CreatePatternPool(graphBuilder, opType, std::string(opType) + "Pattern", x);
        }

        auto graph = graphBuilder.BuildAndReset({outputs.first, outputs.second});
        auto pattern = std::make_unique<Pattern>(std::move(*graph));
        pattern->CaptureTensor({*x.GetProducer(), 0}).CaptureTensor({*outputs.first.GetProducer(), 0});
        patterns.emplace_back(std::move(pattern));
    }
    return patterns;
}

bool MaxPoolWithArgmaxV3FusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& matchResult)
{
    if (!IsTargetPlatform()) {
        return false;
    }

    NodeIo inputIo;
    OP_LOGE_IF(matchResult->GetCapturedTensor(kCaptureInput, inputIo) != SUCCESS, false, kPassName.c_str(),
        "Get captured input failed.");
    TensorDesc inputDesc;
    OP_LOGE_IF(inputIo.node.GetOutputDesc(inputIo.index, inputDesc) != SUCCESS, false, kPassName.c_str(),
        "Get input desc failed.");
    if (!IsSupportedDtype(inputDesc.GetDataType())) {
        return false;
    }

    NodeIo poolIo;
    OP_LOGE_IF(matchResult->GetCapturedTensor(kCapturePool, poolIo) != SUCCESS, false, kPassName.c_str(),
        "Get captured pool failed.");
    GNode poolNode = poolIo.node;

    std::vector<int64_t> dummyKsize;
    std::vector<int64_t> dummyStrides;
    std::vector<int64_t> dummyPads;
    std::vector<int64_t> dummyDilation;
    AscendString dataFormat;
    bool hasDilation = false;

    AscendString type;
<<<<<<< HEAD:pooling/max_pool_with_argmax_v3/op_graph/fussion_pass/max_pool_with_argmax_v3_fusion_pass.cpp
    pool_node.GetType(type);
    const bool is_v0 = (type == "MaxPoolWithArgmax");
    const bool is_v2 = (type == "MaxPoolWithArgmaxV2");
    if (!BuildV3Attrs(pool_node, input_desc.GetFormat(), is_v0, is_v2, dummy_ksize, dummy_strides, dummy_pads,
            dummy_dilation, data_format, has_dilation)) {
=======
    poolNode.GetType(type);
    const bool isV0 = (type == "MaxPoolWithArgmax");
    const bool isV2 = (type == "MaxPoolWithArgmaxV2");
    if (!BuildV3Attrs(poolNode, inputDesc.GetFormat(), isV0, isV2, inputDesc.GetShape().GetDims(),
            dummyKsize, dummyStrides, dummyPads, dummyDilation, dataFormat, hasDilation)) {
>>>>>>> 504c0a819 (fix format):pooling/max_pool_with_argmax_v3/op_graph/fusion_pass/max_pool_with_argmax_v3_fusion_pass.cpp
        return false;
    }
    return true;
}

GraphUniqPtr MaxPoolWithArgmaxV3FusionPass::Replacement(const std::unique_ptr<MatchResult>& matchResult)
{
    NodeIo inputIo;
    OP_LOGE_IF(matchResult->GetCapturedTensor(kCaptureInput, inputIo) != SUCCESS, nullptr, kPassName.c_str(),
        "Get captured input failed.");
    TensorDesc inputDesc;
    OP_LOGE_IF(inputIo.node.GetOutputDesc(inputIo.index, inputDesc) != SUCCESS, nullptr, kPassName.c_str(),
        "Get input desc failed.");

    NodeIo poolIo;
    OP_LOGE_IF(matchResult->GetCapturedTensor(kCapturePool, poolIo) != SUCCESS, nullptr, kPassName.c_str(),
        "Get captured pool failed.");
    GNode sourceNode = poolIo.node;

    AscendString sourceType;
    sourceNode.GetType(sourceType);
    const bool isV0 = (sourceType == "MaxPoolWithArgmax");
    const bool isV2 = (sourceType == "MaxPoolWithArgmaxV2");

    std::vector<int64_t> ksize;
    std::vector<int64_t> strides;
    std::vector<int64_t> pads;
    std::vector<int64_t> dilation;
<<<<<<< HEAD:pooling/max_pool_with_argmax_v3/op_graph/fussion_pass/max_pool_with_argmax_v3_fusion_pass.cpp
    AscendString data_format;
    bool has_dilation = false;
    if (!BuildV3Attrs(source_node, input_desc.GetFormat(), is_v0, is_v2, ksize, strides, pads, dilation, data_format,
            has_dilation)) {
=======
    AscendString dataFormat;
    bool hasDilation = false;
    if (!BuildV3Attrs(sourceNode, inputDesc.GetFormat(), isV0, isV2, inputDesc.GetShape().GetDims(),
            ksize, strides, pads, dilation, dataFormat, hasDilation)) {
>>>>>>> 504c0a819 (fix format):pooling/max_pool_with_argmax_v3/op_graph/fusion_pass/max_pool_with_argmax_v3_fusion_pass.cpp
        return nullptr;
    }

    bool ceilMode = false;
    (void)sourceNode.GetAttr("ceil_mode", ceilMode);
    int32_t dtypeI32 = 3;
    if (sourceNode.GetAttr("dtype", dtypeI32) != SUCCESS) {
        dtypeI32 = 3;
    }
    int64_t dtype = static_cast<int64_t>(dtypeI32);

    auto graphBuilder = es::EsGraphBuilder("replacement");
    auto repX = graphBuilder.CreateInput(0, "x", inputDesc.GetDataType(), inputDesc.GetFormat(),
        inputDesc.GetShape().GetDims());
    auto outputs = es::MaxPoolWithArgmaxV3(repX, ksize, strides, pads, dtype,
        hasDilation ? dilation : std::vector<int64_t>{1, 1}, ceilMode, dataFormat.GetString());
    auto replaceGraph = graphBuilder.BuildAndReset({outputs.y, outputs.argmax});
    return replaceGraph;
}

REG_FUSION_PASS(MaxPoolWithArgmaxV3FusionPass).Stage(CustomPassStage::kCompatibleInherited);
} // namespace ops
