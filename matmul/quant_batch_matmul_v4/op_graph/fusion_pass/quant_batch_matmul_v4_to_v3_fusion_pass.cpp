/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "es_nn_ops.h"
#include "platform/platform_info.h"
#include "ge/ge_utils.h"

#include "common/inc/error_util.h"
#include "quant_batch_matmul_v4_to_v3_fusion_pass.h"

using namespace ge;
using namespace fe;
using namespace fusion;

namespace ops {

namespace {
    const std::string QUANT_BATCH_MATMUL_V4_TO_V3_FUSION_PASS_NAME = "QuantBatchMatmulV4ToV3FusionPass";
    const int V4_IR_OPTIONAL_INPUT_NUMBER = 8;
    const int v4IRRequiredInputNumber = 2; 
    const int V4_IR_INPUT_NUMBER = 10;
    const int V4_X1_INDEX = 0;
    const int V4_X2_INDEX = 1;
    const int V4_X1SCALE_INDEX = 3;
    const int V4_X2SCALE_INDEX = 4;
    const int64_t QUANT_BATCH_MATMUL_V4_TO_V3_CAPTURE_TENSOR_INDEX = 0l;
}

std::vector<PatternUniqPtr> QuantBatchMatmulV4ToV3FusionPass::Patterns()
{
    OPS_LOG_D(QUANT_BATCH_MATMUL_V4_TO_V3_FUSION_PASS_NAME.c_str(), "Enter Patterns for QuantBatchMatmulV4ToV3FusionPass");
    std::vector<PatternUniqPtr> patternGraphs;

    int dtype = -1;
    // 构造可选输入数目为0-8的9种pattern
    for(int optionalInputNumber = 0; optionalInputNumber <= V4_IR_OPTIONAL_INPUT_NUMBER; optionalInputNumber++){
        auto graphBuilder = es::EsGraphBuilder(QUANT_BATCH_MATMUL_V4_TO_V3_FUSION_PASS_NAME.c_str());
        auto quantBatchMatmulV4Inputs = graphBuilder.CreateInputs<V4_IR_INPUT_NUMBER>();
        for(int i = v4IRRequiredInputNumber; i < optionalInputNumber + v4IRRequiredInputNumber; i++){
            quantBatchMatmulV4Inputs[i] = nullptr;
        }
        auto y = es::QuantBatchMatmulV4(quantBatchMatmulV4Inputs[0], quantBatchMatmulV4Inputs[1], quantBatchMatmulV4Inputs[2],
            quantBatchMatmulV4Inputs[3], quantBatchMatmulV4Inputs[4], quantBatchMatmulV4Inputs[5], quantBatchMatmulV4Inputs[6],
            quantBatchMatmulV4Inputs[7], quantBatchMatmulV4Inputs[8], quantBatchMatmulV4Inputs[9], dtype);
        auto graph = graphBuilder.BuildAndReset({y});
        auto pattern = std::make_unique<Pattern>(std::move(*graph));
        pattern->CaptureTensor({*y.GetProducer(), QUANT_BATCH_MATMUL_V4_TO_V3_CAPTURE_TENSOR_INDEX});
        patternGraphs.emplace_back(std::move(pattern));
    }
    OPS_LOG_D(QUANT_BATCH_MATMUL_V4_TO_V3_FUSION_PASS_NAME.c_str(), "end Patterns for QuantBatchMatmulV4ToV3FusionPass");
    return patternGraphs;
}

bool QuantBatchMatmulV4ToV3FusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& match_result)
{
    OPS_LOG_D(QUANT_BATCH_MATMUL_V4_TO_V3_FUSION_PASS_NAME.c_str(), "Enter MeetRequirements for QuantBatchMatmulV4ToV3FusionPass");

    NodeIo y;
    OP_LOGE_IF(
        match_result->GetCapturedTensor(QUANT_BATCH_MATMUL_V4_TO_V3_CAPTURE_TENSOR_INDEX, y) != SUCCESS, false, QUANT_BATCH_MATMUL_V4_TO_V3_FUSION_PASS_NAME,
        "Failed to GetCaptrue tensor");

    GNode quantBatchMatmulV4GNode = y.node;

    TensorDesc x1Desc;
    quantBatchMatmulV4GNode.GetInputDesc(V4_X1_INDEX, x1Desc);
    TensorDesc x2Desc;
    quantBatchMatmulV4GNode.GetInputDesc(V4_X2_INDEX, x2Desc);
    TensorDesc x1ScaleDesc;
    auto x1ScaleResult = quantBatchMatmulV4GNode.GetInputDesc(V4_X1SCALE_INDEX, x1ScaleDesc);
    TensorDesc x2ScaleDesc;
    auto x2ScaleResult = quantBatchMatmulV4GNode.GetInputDesc(V4_X2SCALE_INDEX, x2ScaleDesc);
    TensorDesc yDesc;
    quantBatchMatmulV4GNode.GetOutputDesc(0, yDesc);

    DataType x1Dtype = x1Desc.GetDataType();
    DataType x2Dtype = x2Desc.GetDataType();
    DataType yDtype = yDesc.GetDataType();

    OPS_LOG_D(QUANT_BATCH_MATMUL_V4_TO_V3_FUSION_PASS_NAME.c_str(), "x1 dtype: %d, x2 dtype: %d, output dtype: %d",
             x1Dtype, x2Dtype, yDtype);

    bool isV4Supported = (x1Dtype == DT_FLOAT8_E4M3FN) &&
                       (x2Dtype == DT_FLOAT4_E2M1 || x2Dtype == DT_FLOAT) &&
                       (yDtype == DT_BF16 || yDtype == DT_FLOAT16);

    if (isV4Supported) {
        OPS_LOG_D(QUANT_BATCH_MATMUL_V4_TO_V3_FUSION_PASS_NAME.c_str(),
                 "When x1's type is FLOAT8_E4M3FN, x2's type is FLOAT4_E2M1 or FLOAT, y's type is BF16 or FLOAT16, "
                 "there is no need for graph fusion");
        return false;
    }

    if (x1ScaleResult == SUCCESS && x2ScaleResult == SUCCESS) {
        bool isA8W8GBDtype = (x1Dtype == DT_INT8 && x2Dtype == DT_INT8 &&
                              x1ScaleDesc.GetDataType() == DT_FLOAT && x2ScaleDesc.GetDataType() == DT_FLOAT &&
                              yDtype == DT_BF16);
        auto x1Shape = x1Desc.GetOriginShape();
        auto x2Shape = x2Desc.GetOriginShape();
        auto x1ScaleShape = x1ScaleDesc.GetOriginShape();
        auto x2ScaleShape = x2ScaleDesc.GetOriginShape();
        bool isA8W8GBDim = x1Shape.GetDimNum() == x1ScaleShape.GetDimNum() && x2Shape.GetDimNum() == x2ScaleShape.GetDimNum();
        if (isA8W8GBDtype && isA8W8GBDim) {
            OPS_LOG_D(QUANT_BATCH_MATMUL_V4_TO_V3_FUSION_PASS_NAME.c_str(), "In G-B quantification, there is no need for graph fusion");
            return false;
        }
    }
    OPS_LOG_D(QUANT_BATCH_MATMUL_V4_TO_V3_FUSION_PASS_NAME.c_str(), "end MeetRequirements for QuantBatchMatmulV4ToV3FusionPass");
    return true;
}

GraphUniqPtr QuantBatchMatmulV4ToV3FusionPass::Replacement(const std::unique_ptr<MatchResult>& match_result)
{
    OPS_LOG_D(QUANT_BATCH_MATMUL_V4_TO_V3_FUSION_PASS_NAME.c_str(), "Enter Replacement for QuantBatchMatmulV4ToV3FusionPass");

    NodeIo output;
    if (match_result->GetCapturedTensor(QUANT_BATCH_MATMUL_V4_TO_V3_CAPTURE_TENSOR_INDEX, output) != SUCCESS) {
        OPS_LOG_E(QUANT_BATCH_MATMUL_V4_TO_V3_FUSION_PASS_NAME.c_str(), "Failed to GetCaptrue tensor.");
    }

    GNode quantBatchMatmulV4GNode = output.node;
    auto replaceGraphBuilder = es::EsGraphBuilder("replacement");

    int index = 0;
    TensorDesc x1Desc;
    es::EsTensorHolder x1;
    if(quantBatchMatmulV4GNode.GetInputDesc(0, x1Desc) == ge::GRAPH_SUCCESS){
        x1 = replaceGraphBuilder.CreateInput(index++);
    }
    TensorDesc x2Desc;
    es::EsTensorHolder x2;
    if(quantBatchMatmulV4GNode.GetInputDesc(1, x2Desc) == ge::GRAPH_SUCCESS){
        x2 = replaceGraphBuilder.CreateInput(index++);
    }
    TensorDesc biasDesc;
    es::EsTensorHolder bias;
    if(quantBatchMatmulV4GNode.GetInputDesc(2, biasDesc) == ge::GRAPH_SUCCESS){
        bias = replaceGraphBuilder.CreateInput(index++);
    }
    TensorDesc x1ScaleDesc;
    es::EsTensorHolder x1Scale;
    if(quantBatchMatmulV4GNode.GetInputDesc(3, x1ScaleDesc) == ge::GRAPH_SUCCESS){
        x1Scale = replaceGraphBuilder.CreateInput(index++);
    }
    TensorDesc x2ScaleDesc;
    es::EsTensorHolder x2Scale;
    if(quantBatchMatmulV4GNode.GetInputDesc(4, x2ScaleDesc) == ge::GRAPH_SUCCESS){
        x2Scale = replaceGraphBuilder.CreateInput(index++);
    }
    TensorDesc offsetDesc;
    es::EsTensorHolder offset;
    if(quantBatchMatmulV4GNode.GetInputDesc(7, offsetDesc) == ge::GRAPH_SUCCESS){
        offset = replaceGraphBuilder.CreateInput(index++);
    }
    TensorDesc outputDesc;
    quantBatchMatmulV4GNode.GetOutputDesc(0, outputDesc);

    auto dtype = 0;
    auto transpose_x1 = false;
    auto transpose_x2 = false;
    int64_t group_size = 0;

    OPS_LOG_D(QUANT_BATCH_MATMUL_V4_TO_V3_FUSION_PASS_NAME.c_str(), "set QuantBatchMatmulV4 attr start.");
    quantBatchMatmulV4GNode.GetAttr("dtype", dtype);
    quantBatchMatmulV4GNode.GetAttr("transpose_x1", transpose_x1);
    quantBatchMatmulV4GNode.GetAttr("transpose_x2", transpose_x2);
    quantBatchMatmulV4GNode.GetAttr("group_size", group_size);
    OPS_LOG_D(QUANT_BATCH_MATMUL_V4_TO_V3_FUSION_PASS_NAME.c_str(), "set QuantBatchMatmulV4 attr end.");
    auto y = es::QuantBatchMatmulV3(x1, x2, x2Scale, offset, bias, x1Scale, dtype, transpose_x1, transpose_x2, group_size);
    GNode quantBatchMatmulV3Node = *y.GetProducer();

    if(quantBatchMatmulV4GNode.GetInputDesc(0, x1Desc) == ge::GRAPH_SUCCESS){
        quantBatchMatmulV3Node.UpdateInputDesc(0, x1Desc);
    }
    if(quantBatchMatmulV4GNode.GetInputDesc(1, x2Desc) == ge::GRAPH_SUCCESS){
        quantBatchMatmulV3Node.UpdateInputDesc(1, x2Desc);
    }
    if(quantBatchMatmulV4GNode.GetInputDesc(4, x2ScaleDesc) == ge::GRAPH_SUCCESS){
        quantBatchMatmulV3Node.UpdateInputDesc(2, x2ScaleDesc);
    }
    if(quantBatchMatmulV4GNode.GetInputDesc(7, offsetDesc) == ge::GRAPH_SUCCESS){
        quantBatchMatmulV3Node.UpdateInputDesc(3, offsetDesc);
    }
    if(quantBatchMatmulV4GNode.GetInputDesc(2, biasDesc) == ge::GRAPH_SUCCESS){
        quantBatchMatmulV3Node.UpdateInputDesc(4, biasDesc);
    }
    if(quantBatchMatmulV4GNode.GetInputDesc(3, x1ScaleDesc) == ge::GRAPH_SUCCESS){
        quantBatchMatmulV3Node.UpdateInputDesc(5, x1ScaleDesc);
    }
    quantBatchMatmulV3Node.UpdateOutputDesc(0, outputDesc);
    GraphUniqPtr replaceGraph = replaceGraphBuilder.BuildAndReset({y});
    OPS_LOG_D(QUANT_BATCH_MATMUL_V4_TO_V3_FUSION_PASS_NAME.c_str(), "end Replacement for QuantBatchMatmulV4ToV3FusionPass");
    return std::move(replaceGraph);
}

REG_FUSION_PASS(QuantBatchMatmulV4ToV3FusionPass).Stage(CustomPassStage::kCompatibleInherited);

} // namespace ops