/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_batch_matmul_v4_transpose_fusion_pass.cpp
 * \brief quant_batch_matmul_v4_transpose_fusion_pass
 *
 */

/*!
 * @brief: parse nodes matched in mapping and call graph DoFusion. fusion rule like this:
 *
 *
 *                     x2          x2_scale
 *                      |             /
 *            x1     transpose    transpose                    x1          x2     x2_scale
 *             \        |           /                             \         |          /
 *              \       |          /                               \        |         /
 *               quantBatchMatmulV4                                 quantBatchMatmulV4
 *                      |                    -------->                      |
 *                      |                                                   |
 *                      |                                                   |
 *                     out                                                 out
 *
 *
 *                      x2          x2_scale
 *                      |             /
 *            x1     transpose      reshape                       x1          x2     x2_scale
 *             \        |           /                             \         |          /
 *              \       |          /                               \        |         /
 *               quantBatchMatmulV4                                 quantBatchMatmulV4
 *                      |                    -------->                      |
 *                      |                                                   |
 *                      |                                                   |
 *                     out                                                 out
 *
 *                                    x2_scale
 *                                    |    \
 *                                    |     \
 *                                    |     shape
 *                                    |       /
 *                                    |    gather
 *                                    |     /
 *                      x2            |   pack
 *                      |             |   /
 *            x1     transpose      reshape                       x1          x2     x2_scale
 *             \        |           /                             \         |          /
 *              \       |          /                               \        |         /
 *               quantBatchMatmulV4                                 quantBatchMatmulV4
 *                      |                    -------->                      |
 *                      |                                                   |
 *                      |                                                   |
 *                     out                                                 out
 *
 */

#include "quant_batch_matmul_v4_transpose_fusion_pass.h"

#include <cmath>
#include <numeric>
#include <string>
#include <vector>

#include "common/inc/error_util.h"
#include "es_nn_ops.h"
#include "es_math_ops.h"
#include <ge/es_graph_builder.h>
#include <ge/fusion/pattern.h>
#include "ge/ge_utils.h"
#include "graph/operator_reg.h"
#include "graph/utils/type_utils.h"
#include "platform/platform_info.h"

using namespace ge;

namespace ops {
const std::string kPassName = "QuantBatchMatmulV4TransposeFusionPass";

static const int SHAPE_LEN = 2;
static const int X1_INDEX = 0;
static const int X2_INDEX = 1;
static const int X1_SCALE_INDEX = 3;
static const int X2_SCALE_INDEX = 4;

constexpr int kQuantBmmv4CaptureIdx = 0;
// constexpr int kTransposeCaptureIdx = 1;
// constexpr int kX2ScaleCaptureIdx = 2;
constexpr int kX2TransCaptureIdx = 1;
constexpr int kX2ScaleTransCaptureIdx = 2;
constexpr int kReshapeCaptureIdx = 3;
constexpr int kPackCaptureIdx = 4;
constexpr int kGatherCaptureIdx = 5;

bool QuantBatchMatmulV4TransposeFusionPass::CheckNodeDtype(const NodeIo& node) const
{
    TensorDesc x1Desc;
    OP_LOGE_IF(
        node.node.GetInputDesc(X1_INDEX, x1Desc) != GRAPH_SUCCESS, false, kPassName.c_str(),
        "failed to get x1 input desc");

    TensorDesc x2Desc;
    OP_LOGE_IF(
        node.node.GetInputDesc(X2_INDEX, x2Desc) != GRAPH_SUCCESS, false, kPassName.c_str(),
        "failed to get x2 input desc");

    TensorDesc outputDesc;
    OP_LOGE_IF(
        node.node.GetOutputDesc(0, outputDesc) != GRAPH_SUCCESS, false, kPassName.c_str(), "failed to get output desc");

    static const std::vector<ge::DataType> legalX1InputDtypes = {DT_FLOAT8_E4M3FN};
    static const std::vector<ge::DataType> legalX2InputDtypes = {DT_FLOAT4_E2M1, DT_FLOAT};
    static const std::vector<ge::DataType> legalOutDtypes = {DT_BF16, DT_FLOAT16};

    OP_LOGE_IF(
        std::find(legalX1InputDtypes.cbegin(), legalX1InputDtypes.cend(), x1Desc.GetDataType()) ==
            legalX1InputDtypes.cend(),
        false, kPassName.c_str(), "X1 dtype is %s, which must be FLOAT8_E4M3FN",
        ge::TypeUtils::DataTypeToSerialString(x1Desc.GetDataType()).c_str());

    OP_LOGE_IF(
        std::find(legalX2InputDtypes.cbegin(), legalX2InputDtypes.cend(), x2Desc.GetDataType()) ==
            legalX2InputDtypes.cend(),
        false, kPassName.c_str(), "X2 dtype is %s, which must be DT_FLOAT or FLOAT4_E2M1",
        ge::TypeUtils::DataTypeToSerialString(x2Desc.GetDataType()).c_str());

    OP_LOGE_IF(
        std::find(legalOutDtypes.cbegin(), legalOutDtypes.cend(), outputDesc.GetDataType()) == legalOutDtypes.cend(),
        false, kPassName.c_str(), "Out dtype is %s, which must be BFLOAT16 or FLOAT16",
        ge::TypeUtils::DataTypeToSerialString(outputDesc.GetDataType()).c_str());

    return true;
}

bool QuantBatchMatmulV4TransposeFusionPass::CheckNodeShape(const NodeIo& node) const
{
    TensorDesc x1Desc;
    OP_LOGE_IF(
        node.node.GetInputDesc(X1_INDEX, x1Desc) != GRAPH_SUCCESS, false, kPassName.c_str(),
        "failed to get x1 input desc");

    TensorDesc x2Desc;
    OP_LOGE_IF(
        node.node.GetInputDesc(X2_INDEX, x2Desc) != GRAPH_SUCCESS, false, kPassName.c_str(),
        "failed to get x2 input desc");

    Shape x1Shape = x1Desc.GetShape();
    Shape x2Shape = x2Desc.GetShape();

    OP_LOGE_IF(
        x1Shape.GetDimNum() != SHAPE_LEN || x2Shape.GetDimNum() != SHAPE_LEN, false, kPassName.c_str(),
        "input x and weight shape length is %zu and %zu, which should be 2", x1Shape.GetDimNum(), x2Shape.GetDimNum());

    return true;
}

bool QuantBatchMatmulV4TransposeFusionPass::CheckReshapeTranspose(const NodeIo& node) const
{
    TensorDesc inputDesc;
    OP_LOGE_IF(
        node.node.GetInputDesc(0, inputDesc) != GRAPH_SUCCESS, false, kPassName.c_str(),
        "failed to get reshape input desc");

    Shape inputShape = inputDesc.GetShape();

    if (inputShape.GetDimNum() == 2 && (inputShape.GetDim(0) == 1 || inputShape.GetDim(1) == 1)) {
        return true;
    }

    return false;
}

bool QuantBatchMatmulV4TransposeFusionPass::CheckPackGather(const NodeIo& packNode) const
{
    // Check if pack has gather input
    // For dynamic shape, pack -> gather -> shape
    return true;
}

static Status InferShape(const GraphUniqPtr& replaceGraph, const std::vector<SubgraphInput>& subgraphInputs)
{
    OPS_LOG_D(kPassName.c_str(), "Begin infershape for replacements.");
    std::vector<Shape> inputShapes;
    for (const auto& subgraphInput : subgraphInputs) {
        auto allInputs = subgraphInput.GetAllInputs();
        if (allInputs.empty()) {
            OPS_LOG_E(kPassName.c_str(), "GetAllInputs returned empty");
            return FAILED;
        }
        auto matchNode = allInputs.at(0);
        TensorDesc tensorDesc;
        matchNode.node.GetInputDesc(matchNode.index, tensorDesc);
        inputShapes.emplace_back(tensorDesc.GetShape());
    }
    return GeUtils::InferShape(*replaceGraph, inputShapes);
}

PatternUniqPtr QuantBatchMatmulV4TransposeFusionPass::CreatePattern1_BasicTranspose()
{
    auto graphBuilder = es::EsGraphBuilder("QuantBatchMatmulV4Transpose_Pattern1");
    auto [x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset, x2_table] =
        graphBuilder.CreateInputs<10>();

    std::vector<int64_t> permShape{2};
    auto permX2Tensor = graphBuilder.CreateConst(std::vector<int32_t>({1, 0}), permShape, DT_INT32, FORMAT_ND);
    auto transposeX2 = es::Transpose(x2, permX2Tensor);
    auto permX2ScaleTensor = graphBuilder.CreateConst(std::vector<int32_t>({1, 0}), permShape, DT_INT32, FORMAT_ND);
    auto transposeX2Scale = es::Transpose(x2_scale, permX2ScaleTensor);

    // auto quantBmmv4 = es::QuantBatchMatmulV4(x1, transposeX2, bias, x1_scale, transposeX2Scale, y_scale,
    // x1_offset, x2_offset, y_offset, x2_table, DT_BF16, -1, false, false);
    auto quantBmmv4 = es::QuantBatchMatmulV4(
        x1, transposeX2, transposeX2Scale, y_scale, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, DT_BF16, -1,
        false, false);

    std::vector<es::EsTensorHolder> outputs = {quantBmmv4};
    auto graph = graphBuilder.BuildAndReset(outputs);
    auto pattern = std::make_unique<Pattern>(std::move(*graph));

    pattern->CaptureTensor({*quantBmmv4.GetProducer(), 0})
        .CaptureTensor({*transposeX2.GetProducer(), 0})
        .CaptureTensor({*transposeX2Scale.GetProducer(), 0});

    return pattern;
}

PatternUniqPtr QuantBatchMatmulV4TransposeFusionPass::CreatePattern2_TransposeWithReshape()
{
    auto graphBuilder = es::EsGraphBuilder("QuantBatchMatmulV4Transpose_Pattern2");
    auto [x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset, x2_table] =
        graphBuilder.CreateInputs<10>();

    std::vector<int64_t> permShape{2};
    auto permX2Tensor = graphBuilder.CreateConst(std::vector<int32_t>({1, 0}), permShape, DT_INT32, FORMAT_ND);
    auto transposeX2 = es::Transpose(x2, permX2Tensor);

    // 当x2_scale（2维）其中1维是1的时候，即(1, n)或(n, 1)，转置就会变成reshape
    // transpose(1, n) -> (n, 1) 等价于 reshape(1, n) -> (n,)
    // transpose(n, 1) -> (1, n) 等价于 reshape(n, 1) -> (n,)
    // 因此这里需要用-1来表示推导维度，reshape为1维
    std::vector<int64_t> reshapeShape{-1};
    auto reshapeShapeTensor = graphBuilder.CreateConst(reshapeShape, {1}, DT_INT32, FORMAT_ND);
    auto reshapeX2Scale = es::Reshape(x2_scale, reshapeShapeTensor);

    auto quantBmmv4 = es::QuantBatchMatmulV4(
        x1, transposeX2, bias, x1_scale, reshapeX2Scale, y_scale, x1_offset, x2_offset, y_offset, x2_table, DT_BF16, -1,
        false, false);

    std::vector<es::EsTensorHolder> outputs = {quantBmmv4};
    auto graph = graphBuilder.BuildAndReset(outputs);
    auto pattern = std::make_unique<Pattern>(std::move(*graph));

    pattern->CaptureTensor({*quantBmmv4.GetProducer(), 0})
        .CaptureTensor({*transposeX2.GetProducer(), 0})
        .CaptureTensor({*reshapeX2Scale.GetProducer(), 0})
        .CaptureTensor({*x2_scale.GetProducer(), 0});

    return pattern;
}

PatternUniqPtr QuantBatchMatmulV4TransposeFusionPass::CreatePattern3_BasicTransposeNoOptional()
{
    auto graphBuilder = es::EsGraphBuilder("QuantBatchMatmulV4Transpose_Pattern4");
    auto [x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset, x2_table] =
        graphBuilder.CreateInputs<10>();

    std::vector<int64_t> permShape{2};
    auto permX2Tensor = graphBuilder.CreateConst(std::vector<int32_t>({1, 0}), permShape, DT_INT32, FORMAT_ND);
    auto transposeX2 = es::Transpose(x2, permX2Tensor);
    auto permX2ScaleTensor = graphBuilder.CreateConst(std::vector<int32_t>({1, 0}), permShape, DT_INT32, FORMAT_ND);
    auto transposeX2Scale = es::Transpose(x2_scale, permX2ScaleTensor);

    auto quantBmmv4 = es::QuantBatchMatmulV4(
        x1, transposeX2, nullptr, nullptr, transposeX2Scale, nullptr, nullptr, nullptr, nullptr, nullptr, DT_BF16, -1,
        false, false);

    std::vector<es::EsTensorHolder> outputs = {quantBmmv4};
    auto graph = graphBuilder.BuildAndReset(outputs);
    auto pattern = std::make_unique<Pattern>(std::move(*graph));

    pattern->CaptureTensor({*quantBmmv4.GetProducer(), 0})
        .CaptureTensor({*transposeX2.GetProducer(), 0})
        .CaptureTensor({*transposeX2Scale.GetProducer(), 0});

    return pattern;
}

PatternUniqPtr QuantBatchMatmulV4TransposeFusionPass::CreatePattern4_TransposeWithReshapeNoOptional()
{
    auto graphBuilder = es::EsGraphBuilder("QuantBatchMatmulV4Transpose_Pattern5");
    auto [x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset, x2_table] =
        graphBuilder.CreateInputs<10>();

    std::vector<int64_t> permShape{2};
    auto permX2Tensor = graphBuilder.CreateConst(std::vector<int32_t>({1, 0}), permShape, DT_INT32, FORMAT_ND);
    auto transposeX2 = es::Transpose(x2, permX2Tensor);

    std::vector<int64_t> reshapeShape{-1};
    auto reshapeShapeTensor = graphBuilder.CreateConst(reshapeShape, {1}, DT_INT32, FORMAT_ND);
    auto reshapeX2Scale = es::Reshape(x2_scale, reshapeShapeTensor);

    auto quantBmmv4 = es::QuantBatchMatmulV4(
        x1, transposeX2, nullptr, nullptr, reshapeX2Scale, nullptr, nullptr, nullptr, nullptr, nullptr, DT_BF16, -1,
        false, false);

    std::vector<es::EsTensorHolder> outputs = {quantBmmv4};
    auto graph = graphBuilder.BuildAndReset(outputs);
    auto pattern = std::make_unique<Pattern>(std::move(*graph));

    pattern->CaptureTensor({*quantBmmv4.GetProducer(), 0})
        .CaptureTensor({*transposeX2.GetProducer(), 0})
        .CaptureTensor({*reshapeX2Scale.GetProducer(), 0})
        .CaptureTensor({*x2_scale.GetProducer(), 0});

    return pattern;
}

std::vector<PatternUniqPtr> QuantBatchMatmulV4TransposeFusionPass::Patterns()
{
    std::vector<PatternUniqPtr> patternGraphs;

    patternGraphs.push_back(CreatePattern1_BasicTranspose());
    patternGraphs.push_back(CreatePattern2_TransposeWithReshape());
    patternGraphs.push_back(CreatePattern3_BasicTransposeNoOptional());
    patternGraphs.push_back(CreatePattern4_TransposeWithReshapeNoOptional());

    return patternGraphs;
}

bool QuantBatchMatmulV4TransposeFusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& matchResult)
{
    // OPS_LOG_D(kPassName.c_str(), "Enter MeetRequirements for QuantBatchMatmulV4TransposeFusionPass");

    // NodeIo quantBmmv4Node;
    // if (matchResult->GetCapturedTensor(kQuantBmmv4CaptureIdx, quantBmmv4Node) != SUCCESS) {
    //     OPS_LOG_D(kPassName.c_str(), "get quant batch matmul node failed");
    //     return false;
    // }
    // if (!CheckNodeDtype(quantBmmv4Node)) {
    //     OPS_LOG_D(kPassName.c_str(), "input or output dtype can not support fusion");
    //     return false;
    // }
    // if (!CheckNodeShape(quantBmmv4Node)) {
    //     OPS_LOG_D(kPassName.c_str(), "input or output shape can not support fusion");
    //     return false;
    // }

    // NodeIo transposeNode;
    // if (matchResult->GetCapturedTensor(kTransposeCaptureIdx, transposeNode) != SUCCESS) {
    //     OPS_LOG_D(kPassName.c_str(), "get transpose node failed");
    //     return false;
    // }

    // NodeIo x2ScaleNode;
    // if (matchResult->GetCapturedTensor(kX2ScaleCaptureIdx, x2ScaleNode) != SUCCESS) {
    //     OPS_LOG_D(kPassName.c_str(), "get x2_scale node failed");
    //     return false;
    // }

    // AscendString x2ScaleType;
    // x2ScaleNode.node.GetType(x2ScaleType);

    // if (x2ScaleType == "Reshape") {
    //     if (!CheckReshapeTranspose(x2ScaleNode)) {
    //         OPS_LOG_D(kPassName.c_str(), "reshape can not support fusion");
    //         return false;
    //     }
    // }

    return true;
}

std::unique_ptr<Graph> QuantBatchMatmulV4TransposeFusionPass::Replacement(
    const std::unique_ptr<ge::fusion::MatchResult>& matchResult)
{
    OPS_LOG_D(kPassName.c_str(), "Enter Replacement for QuantBatchMatmulV4TransposeFusionPass");

    ge::fusion::NodeIo quantBmmv4Node;
    OP_LOGE_IF(
        matchResult->GetCapturedTensor(kQuantBmmv4CaptureIdx, quantBmmv4Node) != SUCCESS, nullptr, kPassName.c_str(),
        "get quant batch matmul node failed");
    ge::fusion::NodeIo x2TransNode;
    OP_LOGE_IF(
        matchResult->GetCapturedTensor(kX2TransCaptureIdx, x2TransNode) != SUCCESS, nullptr, kPassName.c_str(),
        "get x2 trans node failed");
    ge::fusion::NodeIo x2ScaleTransNode;
    OP_LOGE_IF(
        matchResult->GetCapturedTensor(kX2ScaleTransCaptureIdx, x2ScaleTransNode) != SUCCESS, nullptr,
        kPassName.c_str(), "get x2_scale trans/reshape node failed");

    std::vector<SubgraphInput> subgraphInputs;
    matchResult->ToSubgraphBoundary()->GetAllInputs(subgraphInputs);

    std::vector<Shape> inputShapes(10);
    std::vector<DataType> inputDtypes(10);
    std::vector<Format> inputFormats(10);
    std::vector<bool> inputExists(10, false);

    size_t graphInputI = 0;
    for (size_t i = 0; i < 10; ++i) {
        // 防止子图的输入读取越界
        if (graphInputI >= subgraphInputs.size()) {
            break;
        }
        // 查询算子对应input是否存在
        TensorDesc nodeTensorDesc;
        ge::graphStatus result;
        if (i == 1) { // x2
            result = x2TransNode.node.GetInputDesc(0, nodeTensorDesc);
        } else if (i == 4) { // x2_scale
            result = x2ScaleTransNode.node.GetInputDesc(0, nodeTensorDesc);
        } else {
            result = quantBmmv4Node.node.GetInputDesc(i, nodeTensorDesc);
        }
        if (result != ge::GRAPH_SUCCESS) {
            continue;
        }
        inputShapes[i] = nodeTensorDesc.GetShape();
        inputDtypes[i] = nodeTensorDesc.GetDataType();
        inputFormats[i] = nodeTensorDesc.GetFormat();
        inputExists[i] = true;
    }

    auto replaceBuilder = es::EsGraphBuilder("QuantBatchMatmulV4TransposeReplacement");

    size_t inputI = 0;
    auto rX1 = replaceBuilder.CreateInput(inputI++, "x1", inputDtypes[0], inputFormats[0], inputShapes[0].GetDims());
    auto rX2 = replaceBuilder.CreateInput(inputI++, "x2", inputDtypes[1], inputFormats[1], inputShapes[1].GetDims());
    es::EsTensorHolder rBias =
        inputExists[2] ?
            replaceBuilder.CreateInput(inputI++, "bias", inputDtypes[2], inputFormats[2], inputShapes[2].GetDims()) :
            es::EsTensorHolder();
    es::EsTensorHolder rX1Scale =
        inputExists[3] ? replaceBuilder.CreateInput(
                             inputI++, "x1_scale", inputDtypes[3], inputFormats[3], inputShapes[3].GetDims()) :
                         es::EsTensorHolder();
    es::EsTensorHolder rX2Scale =
        inputExists[4] ? replaceBuilder.CreateInput(
                             inputI++, "x2_scale", inputDtypes[4], inputFormats[4], inputShapes[4].GetDims()) :
                         es::EsTensorHolder();
    es::EsTensorHolder rYScale =
        inputExists[5] ?
            replaceBuilder.CreateInput(inputI++, "y_scale", inputDtypes[5], inputFormats[5], inputShapes[5].GetDims()) :
            es::EsTensorHolder();
    es::EsTensorHolder rX1Offset =
        inputExists[6] ? replaceBuilder.CreateInput(
                             inputI++, "x1_offset", inputDtypes[6], inputFormats[6], inputShapes[6].GetDims()) :
                         es::EsTensorHolder();
    es::EsTensorHolder rX2Offset =
        inputExists[7] ? replaceBuilder.CreateInput(
                             inputI++, "x2_offset", inputDtypes[7], inputFormats[7], inputShapes[7].GetDims()) :
                         es::EsTensorHolder();
    es::EsTensorHolder rYOffset =
        inputExists[8] ? replaceBuilder.CreateInput(
                             inputI++, "y_offset", inputDtypes[8], inputFormats[8], inputShapes[8].GetDims()) :
                         es::EsTensorHolder();
    es::EsTensorHolder rX2Table =
        inputExists[9] ? replaceBuilder.CreateInput(
                             inputI++, "x2_table", inputDtypes[9], inputFormats[9], inputShapes[9].GetDims()) :
                         es::EsTensorHolder();

    bool oldTransposeX1 = false;
    quantBmmv4Node.node.GetAttr("transpose_x1", oldTransposeX1);
    bool oldTransposeX2 = false;
    quantBmmv4Node.node.GetAttr("transpose_x2", oldTransposeX2);
    auto newTransposeX2 = !oldTransposeX2;
    int64_t groupSize = -1;
    quantBmmv4Node.node.GetAttr("group_size", groupSize);

    TensorDesc outputDesc;
    OP_LOGE_IF(
        quantBmmv4Node.node.GetOutputDesc(0, outputDesc) != GRAPH_SUCCESS, nullptr, kPassName.c_str(),
        "failed to get output desc");

    int64_t dtype = static_cast<int64_t>(outputDesc.GetDataType());
    int64_t computeType = -1;
    quantBmmv4Node.node.GetAttr("compute_type", computeType);

    auto newQuantBmmv4 = es::QuantBatchMatmulV4(
        rX1, rX2, rBias, rX1Scale, rX2Scale, rYScale, rX1Offset, rX2Offset, rYOffset, rX2Table, dtype, computeType,
        oldTransposeX1, newTransposeX2, groupSize);

    std::vector<es::EsTensorHolder> replaceOutputs = {newQuantBmmv4};
    auto graph = replaceBuilder.BuildAndReset(replaceOutputs);

    if (InferShape(graph, subgraphInputs) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "Infershape for replacement failed.");
        return nullptr;
    }

    return graph;
}

REG_FUSION_PASS(QuantBatchMatmulV4TransposeFusionPass).Stage(CustomPassStage::kCompatibleInherited);

} // namespace ops
