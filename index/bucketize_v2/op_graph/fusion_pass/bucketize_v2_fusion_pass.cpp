/**
* Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "bucketize_v2_fusion_pass.h"

#include <string>
#include <vector>

#include "common/inc/error_util.h"
#include "es_nn_ops.h"
#include "platform/platform_info.h"
#include "ge/compliant_node_builder.h"
#include "ge/es_graph_builder.h"

using namespace ge;
using namespace fe;
using namespace fusion;

/**
 * @brief Define fusion Bucketize pattern (with bias)
 * @details Only support Ascend950 with the datatype of input is not double
 *
 *           Bucketize  ==> BucketizeV2
 */
namespace ops {
namespace {
const std::string kPassName = "BucketizeFusionPass";
const char* kSourceOpTypes = "Bucketize";
}

es::EsTensorHolder CreatePatternBucketize(es::EsGraphBuilder &graphBuilder, const char *opType,
 	     const std::string &nodeName, const es::EsTensorHolder &x)
{
    auto *graph = graphBuilder.GetCGraphBuilder()->GetGraph();
    auto bucketize = es::CompliantNodeBuilder(graph)
                    .OpType(opType)
                    .Name(nodeName.c_str())
                    .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                    .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                    .Build();

    OP_LOGE_IF(
        es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), bucketize, 0) != GRAPH_SUCCESS,
        es::EsTensorHolder(), kPassName.c_str(), "AddEdgeAndUpdatePeerDesc failed.");

    auto *yHolder = graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(bucketize, 0);
    return es::EsTensorHolder(yHolder);
}

std::vector<PatternUniqPtr> BucketizeFusionPass::Patterns()
{
    OPS_LOG_D(kPassName.c_str(), "Enter Pattern for BucketizeFusionPass");
    std::vector<PatternUniqPtr> patterns;
    auto graph_builder = es::EsGraphBuilder(kSourceOpTypes);
    auto x = graph_builder.CreateInput(0, "x");
    auto bucketize = CreatePatternBucketize(graph_builder, kSourceOpTypes, std::string(kSourceOpTypes) + "Pattern", x);
    auto graph = graph_builder.BuildAndReset({bucketize});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*bucketize.GetProducer(), 0});
    patterns.emplace_back(std::move(pattern));
    return patterns;
}

bool IsTargetPlatform()
{
    PlatformInfo platform_info;
    OptionalInfo optional_info;
    OP_LOGE_IF(
        PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_info, optional_info) != SUCCESS,
        false, kPassName.c_str(), "Get platform_info failed.");
    const std::string soc = platform_info.str_info.short_soc_version;
    bool is_platform950 = (soc == "Ascend950");
    OPS_LOG_D(kPassName.c_str(), "Platform short soc: %s", soc.c_str());
    if (!is_platform950) {
        OPS_LOG_D(kPassName.c_str(), "Platform is not support, only work on Ascend950.");
        return false;
    }
    return true;
}

bool IsShapeAndDtypeValid(const std::unique_ptr<MatchResult>& match_result)
{
    NodeIo bucketizeIo;
    OP_LOGE_IF(
        match_result->GetCapturedTensor(0, bucketizeIo) != SUCCESS, false, kPassName,
        "Failed to get bucketize in meetrequirements");
    auto bucketize_node = bucketizeIo.node;

    TensorDesc bucketize_input_desc;
    bucketize_node.GetInputDesc(0, bucketize_input_desc);
    TensorDesc bucketize_output_desc;
    bucketize_node.GetOutputDesc(0, bucketize_output_desc);
    
    if (bucketize_input_desc.GetDataType() == DT_DOUBLE) {
        OPS_LOG_D(kPassName.c_str(), "Not support dtype DT_DOUBLE of input.");
        return false;
    }
    return true;
}

bool BucketizeFusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& match_result)
{
    OPS_LOG_D(kPassName.c_str(), "Enter MeetRequirements for BucketizeFusionPass");

    if (!IsTargetPlatform()) {
        return false;
    }
    if (!IsShapeAndDtypeValid(match_result)){
        return false;
    }
    return true;
}

GraphUniqPtr BucketizeFusionPass::Replacement(const std::unique_ptr<MatchResult>& match_result)
{
    OPS_LOG_D(kPassName.c_str(), "Enter Replacement for BucketizeFusionPass");
    auto replace_graph_builder = es::EsGraphBuilder("BucketizeV2");

    NodeIo bucketizeIo;
    if (match_result->GetCapturedTensor(0, bucketizeIo) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "get bucketize node failed.");
    }
    TensorDesc bucketize_input_desc;
    OP_LOGE_IF(bucketizeIo.node.GetInputDesc(0, bucketize_input_desc) != SUCCESS, nullptr, kPassName.c_str(),
 	    "Get input desc failed.");

    std::vector<float32_t> boundaries;
    bucketizeIo.node.GetAttr("boundaries", boundaries);
    std::vector<int64_t> dims = {1};
    auto boundariesDtype = bucketize_input_desc.GetDataType();
    auto boundaries_tensor = replace_graph_builder.CreateConst(boundaries, dims, boundariesDtype);

    TensorDesc bucketize_output_desc;
    OP_LOGE_IF(bucketizeIo.node.GetOutputDesc(0, bucketize_output_desc) != SUCCESS, nullptr, kPassName.c_str(),
 	    "Get output desc failed.");
    auto outputDtype = bucketize_output_desc.GetDataType();
    bool out_int32 = outputDtype == DT_INT32 ? true : false;

    bool right;
    bucketizeIo.node.GetAttr("right", right);

    auto x = replace_graph_builder.CreateInput(0);
    auto bucketizev2 = es::BucketizeV2(x, boundaries_tensor, out_int32, false);
    return replace_graph_builder.BuildAndReset({bucketizev2});
}

REG_FUSION_PASS(BucketizeFusionPass).Stage(CustomPassStage::kAfterInferShape);
} //namespace ops