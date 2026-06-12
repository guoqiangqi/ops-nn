/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "depthwise_dw_mul_fusion_pass.h"

#include <algorithm>
#include <map>
#include <string>
#include <vector>

#include "ge/compliant_node_builder.h"
#include "ge/es_graph_builder.h"
#include "ge/es_tensor_holder.h"
#include "ge/fusion/pass/decompose_pass.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "register/register_custom_pass.h"

namespace ops {
using namespace ge;
using namespace ge::es;
using namespace fusion;

namespace {
const std::vector<int32_t> kTransposePerm = {1, 0, 2, 3};
constexpr int32_t kMaxDimNum = 4;
constexpr int32_t kNchwNDim = 0;
constexpr int32_t kNchwCDim = 1;
constexpr int32_t kNchwHDim = 2;
constexpr int32_t kNchwWDim = 3;
constexpr int32_t kHwcnHDim = 0;
constexpr int32_t kHwcnWDim = 1;
constexpr int32_t kHwcnCDim = 2;
constexpr int32_t kHwcnNDim = 3;
constexpr int32_t kOutputIndex = 0;
constexpr int32_t kTransposeInputXIndex = 0;
constexpr int32_t kTransposeInputPermIndex = 1;
constexpr int32_t kTransposeOutputYIndex = 0;
constexpr int32_t kReshapeInputXIndex = 0;
constexpr int32_t kReshapeInputShapeIndex = 1;
constexpr int32_t kReshapeOutputYIndex = 0;
constexpr int32_t kDwInputIndex = 0;
constexpr int32_t kDwOutBackpropIndex = 1;
constexpr int32_t kDwOutputIndex = 0;
constexpr int32_t kTensorDefaultOutputIndex = 0;
constexpr int32_t kUnknownRankDim = 1;
constexpr int64_t kUnknownRankShape = -2;

void SetPlaceholderDesc(EsTensorHolder& tensorHolder, int64_t idx, const TensorDesc& desc)
{
    auto* producer = tensorHolder.GetProducer();
    if (producer == nullptr) {
        return;
    }
    producer->UpdateOutputDesc(static_cast<uint32_t>(idx), desc);
}
} // namespace

bool DepthwiseDwMulFusionPass::CheckSocArch35() const
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    if (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS) {
        OP_LOGD(DEPTHWISE_DW_PASS_NAME.GetString(), "Cannot get platform info.");
        return false;
    }
    return platformInfo.ai_core_intrinsic_dtype_map.find("Intrinsic_data_move_out2l1_dn2nz") !=
           platformInfo.ai_core_intrinsic_dtype_map.end();
}

bool DepthwiseDwMulFusionPass::BuildReshapeShape(const Format& filterFormat,
                                                  const std::vector<int64_t>& filterShapeDims,
                                                  std::vector<int64_t>& reshapeShapeVec) const
{
    if (filterFormat == FORMAT_NCHW) {
        reshapeShapeVec = {filterShapeDims[kNchwNDim] * filterShapeDims[kNchwCDim],
                           1, filterShapeDims[kNchwHDim], filterShapeDims[kNchwWDim]};
    } else if (filterFormat == FORMAT_HWCN) {
        reshapeShapeVec = {filterShapeDims[kHwcnHDim], filterShapeDims[kHwcnWDim],
                           1, filterShapeDims[kHwcnNDim] * filterShapeDims[kHwcnCDim]};
    } else {
        OP_LOGE(DEPTHWISE_DW_PASS_NAME.GetString(), "Filter format only supports NCHW and HWCN.");
        return false;
    }
    return true;
}

bool DepthwiseDwMulFusionPass::BuildTransposeNode(EsGraphBuilder& builder, const EsTensorHolder& input,
                                                   const TensorDesc& outputDesc,
                                                   EsTensorHolder& transposeOutput,
                                                   TensorDesc& transposeOutputDesc) const
{
    auto* graph = builder.GetCGraphBuilder()->GetGraph();
    OP_CHECK_IF(graph == nullptr,
                OP_LOGE(DEPTHWISE_DW_PASS_NAME.GetString(), "Get graph failed"), return false);

    auto* producer = input.GetProducer();
    OP_CHECK_IF(producer == nullptr,
                OP_LOGE(DEPTHWISE_DW_PASS_NAME.GetString(), "Input producer is nullptr"), return false);

    TensorDesc inDesc;
    producer->GetOutputDesc(input.GetProducerOutIndex(), inDesc);

    auto transposeNode = CompliantNodeBuilder(graph)
                             .OpType("Transpose")
                             .Name("depthwise_dw_transpose")
                             .IrDefInputs({{"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
                                           {"perm", CompliantNodeBuilder::kEsIrInputRequired, ""}})
                             .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                             .Build();

    auto addXEdgeRet = AddEdgeAndUpdatePeerDesc(*graph, *producer, kTensorDefaultOutputIndex,
                                                 transposeNode, kTransposeInputXIndex);
    OP_CHECK_IF(addXEdgeRet != GRAPH_SUCCESS,
                OP_LOGE(DEPTHWISE_DW_PASS_NAME.GetString(), "Add edge for transpose x input failed"),
                return false);
    transposeNode.UpdateInputDesc(kTransposeInputXIndex, inDesc);

    auto permTensorHolder = builder.CreateVector(kTransposePerm);
    auto* permProducer = permTensorHolder.GetProducer();
    OP_CHECK_IF(permProducer == nullptr,
                OP_LOGE(DEPTHWISE_DW_PASS_NAME.GetString(), "Perm producer is nullptr"), return false);

    auto addPermEdgeRet = AddEdgeAndUpdatePeerDesc(*graph, *permProducer, kTensorDefaultOutputIndex,
                                                    transposeNode, kTransposeInputPermIndex);
    OP_CHECK_IF(addPermEdgeRet != GRAPH_SUCCESS,
                OP_LOGE(DEPTHWISE_DW_PASS_NAME.GetString(), "Add edge for transpose perm input failed"),
                return false);

    TensorDesc permTensorDesc;
    permProducer->GetOutputDesc(kTensorDefaultOutputIndex, permTensorDesc);
    transposeNode.UpdateInputDesc(kTransposeInputPermIndex, permTensorDesc);

    transposeOutputDesc = outputDesc;
    transposeNode.UpdateOutputDesc(kTransposeOutputYIndex, transposeOutputDesc);

    transposeOutput = EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(
        transposeNode, kTransposeOutputYIndex));

    return true;
}

bool DepthwiseDwMulFusionPass::BuildReshapeNode(EsGraphBuilder& builder, const EsTensorHolder& input,
                                                 const TensorDesc& inputDesc,
                                                 const std::vector<int64_t>& reshapeShapeVec,
                                                 const TensorDesc& outputDesc,
                                                 EsTensorHolder& reshapeOutput) const
{
    auto* graph = builder.GetCGraphBuilder()->GetGraph();
    OP_CHECK_IF(graph == nullptr,
                OP_LOGE(DEPTHWISE_DW_PASS_NAME.GetString(), "Get graph failed"), return false);

    auto* producer = input.GetProducer();
    OP_CHECK_IF(producer == nullptr,
                OP_LOGE(DEPTHWISE_DW_PASS_NAME.GetString(), "Input producer is nullptr in reshape"),
                return false);

    auto reshapeNode = CompliantNodeBuilder(graph)
                           .OpType("Reshape")
                           .Name("depthwise_dw_reshape")
                           .IrDefInputs({{"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
                                         {"shape", CompliantNodeBuilder::kEsIrInputRequired, ""}})
                           .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                           .Build();

    auto addXEdgeRet = AddEdgeAndUpdatePeerDesc(*graph, *producer, kTensorDefaultOutputIndex,
                                                 reshapeNode, kReshapeInputXIndex);
    OP_CHECK_IF(addXEdgeRet != GRAPH_SUCCESS,
                OP_LOGE(DEPTHWISE_DW_PASS_NAME.GetString(), "Add edge for reshape x input failed"),
                return false);
    reshapeNode.UpdateInputDesc(kReshapeInputXIndex, inputDesc);

    auto originalShapeVec = outputDesc.GetShape().GetDims();
    auto shapeTensorHolder = builder.CreateVector(originalShapeVec);
    auto* shapeProducer = shapeTensorHolder.GetProducer();
    OP_CHECK_IF(shapeProducer == nullptr,
                OP_LOGE(DEPTHWISE_DW_PASS_NAME.GetString(), "Shape tensor producer is nullptr"),
                return false);

    auto addShapeEdgeRet = AddEdgeAndUpdatePeerDesc(*graph, *shapeProducer, kTensorDefaultOutputIndex,
                                                     reshapeNode, kReshapeInputShapeIndex);
    OP_CHECK_IF(addShapeEdgeRet != GRAPH_SUCCESS,
                OP_LOGE(DEPTHWISE_DW_PASS_NAME.GetString(), "Add edge for reshape shape input failed"),
                return false);

    TensorDesc shapeTensorDesc;
    shapeProducer->GetOutputDesc(kTensorDefaultOutputIndex, shapeTensorDesc);
    reshapeNode.UpdateInputDesc(kReshapeInputShapeIndex, shapeTensorDesc);

    TensorDesc reshapeOutputDesc;
    reshapeOutputDesc.SetDataType(outputDesc.GetDataType());
    reshapeOutputDesc.SetShape(outputDesc.GetShape());
    reshapeOutputDesc.SetOriginShape(outputDesc.GetShape());
    reshapeOutputDesc.SetFormat(outputDesc.GetFormat());
    reshapeOutputDesc.SetOriginFormat(outputDesc.GetOriginFormat());
    reshapeNode.UpdateOutputDesc(kReshapeOutputYIndex, reshapeOutputDesc);

    reshapeOutput = EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(
        reshapeNode, kReshapeOutputYIndex));

    return true;
}

bool DepthwiseDwMulFusionPass::BuildDwNode(EsGraphBuilder& builder, const GNode& origNode,
                                            const std::string& targetOpType,
                                            const EsTensorHolder& inputTensor,
                                            const EsTensorHolder& gradOutputInput,
                                            const std::vector<int64_t>& reshapeShapeVec,
                                            EsTensorHolder& output,
                                            const EsTensorHolder* filterSizeInput) const
{
    auto* graph = builder.GetCGraphBuilder()->GetGraph();
    OP_CHECK_IF(graph == nullptr,
                OP_LOGE(DEPTHWISE_DW_PASS_NAME.GetString(), "Get graph failed"), return false);

    bool hasFilterSize = (filterSizeInput != nullptr);

    auto dwNode = [&]() -> GNode {
        if (hasFilterSize) {
            return CompliantNodeBuilder(graph)
                .OpType(targetOpType.c_str())
                .Name("depthwise_dw")
                .IrDefInputs({{"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
                              {"filter_size", CompliantNodeBuilder::kEsIrInputRequired, ""},
                              {"out_backprop", CompliantNodeBuilder::kEsIrInputRequired, ""}})
                .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                .Build();
        }
        return CompliantNodeBuilder(graph)
            .OpType(targetOpType.c_str())
            .Name("depthwise_dw")
            .IrDefInputs({{"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
                          {"out_backprop", CompliantNodeBuilder::kEsIrInputRequired, ""}})
            .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
            .Build();
    }();

    auto* inputProducer = inputTensor.GetProducer();
    auto* gradOutputProducer = gradOutputInput.GetProducer();
    OP_CHECK_IF(inputProducer == nullptr || gradOutputProducer == nullptr,
                OP_LOGE(DEPTHWISE_DW_PASS_NAME.GetString(), "Input producer is nullptr for dw node"),
                return false);

    if (hasFilterSize) {
        constexpr int32_t kDwFilterSizeIndex = 1;
        auto* filterSizeProducer = filterSizeInput->GetProducer();
        OP_CHECK_IF(filterSizeProducer == nullptr,
                    OP_LOGE(DEPTHWISE_DW_PASS_NAME.GetString(), "Filter_size producer is nullptr"),
                    return false);
        auto addFilterSizeEdgeRet = AddEdgeAndUpdatePeerDesc(*graph, *filterSizeProducer,
                                                              kTensorDefaultOutputIndex,
                                                              dwNode, kDwFilterSizeIndex);
        OP_CHECK_IF(addFilterSizeEdgeRet != GRAPH_SUCCESS,
                    OP_LOGE(DEPTHWISE_DW_PASS_NAME.GetString(),
                            "Add edge for dw filter_size input failed"),
                    return false);

        TensorDesc filterSizeDesc;
        origNode.GetInputDesc(1, filterSizeDesc);
        dwNode.UpdateInputDesc(kDwFilterSizeIndex, filterSizeDesc);
    }

    auto addInputEdgeRet = AddEdgeAndUpdatePeerDesc(*graph, *inputProducer, kTensorDefaultOutputIndex,
                                                     dwNode, kDwInputIndex);
    OP_CHECK_IF(addInputEdgeRet != GRAPH_SUCCESS,
                OP_LOGE(DEPTHWISE_DW_PASS_NAME.GetString(), "Add edge for dw input failed"),
                return false);

    auto addGradEdgeRet = AddEdgeAndUpdatePeerDesc(*graph, *gradOutputProducer, kTensorDefaultOutputIndex,
                                                    dwNode, hasFilterSize ? 2 : kDwOutBackpropIndex);
    OP_CHECK_IF(addGradEdgeRet != GRAPH_SUCCESS,
                OP_LOGE(DEPTHWISE_DW_PASS_NAME.GetString(), "Add edge for dw out_backprop input failed"),
                return false);

    std::vector<int64_t> strides;
    std::vector<int64_t> pads;
    std::vector<int64_t> dilations;
    AscendString dataFormat;

    origNode.GetAttr("strides", strides);
    origNode.GetAttr("pads", pads);
    origNode.GetAttr("dilations", dilations);
    origNode.GetAttr("data_format", dataFormat);

    dwNode.SetAttr("strides", strides);
    dwNode.SetAttr("pads", pads);
    dwNode.SetAttr("dilations", dilations);
    dwNode.SetAttr("data_format", dataFormat);
    std::vector<int64_t> filterSizeAttr = reshapeShapeVec;
    dwNode.SetAttr("filter_size", filterSizeAttr);
    bool fromDepthwise = true;
    dwNode.SetAttr("from_depthwise", fromDepthwise);
    int64_t groups = 1;
    origNode.GetAttr("groups", groups);
    dwNode.SetAttr("groups", groups);

    int64_t opImplModeEnum = 0x1;
    if (origNode.GetAttr("_op_impl_mode_enum", opImplModeEnum) == GRAPH_SUCCESS) {
        dwNode.SetAttr("_op_impl_mode_enum", opImplModeEnum);
    }

    AscendString origNodeType;
    origNode.GetType(origNodeType);
    bool isDyn = (std::string(origNodeType.GetString()) == std::string(DEPTHWISE_DW_DYN_OP.GetString()));

    TensorDesc inputDesc;
    origNode.GetInputDesc(0, inputDesc);
    dwNode.UpdateInputDesc(kDwInputIndex, inputDesc);

    TensorDesc gradOutputDesc;
    uint32_t origGradOutputIdx = isDyn ? 2U : 1U;
    origNode.GetInputDesc(origGradOutputIdx, gradOutputDesc);
    dwNode.UpdateInputDesc(hasFilterSize ? 2 : kDwOutBackpropIndex, gradOutputDesc);

    TensorDesc outputDesc;
    origNode.GetOutputDesc(kOutputIndex, outputDesc);
    TensorDesc dwOutputDesc;
    dwOutputDesc.SetShape(Shape(reshapeShapeVec));
    dwOutputDesc.SetOriginShape(Shape(reshapeShapeVec));
    dwOutputDesc.SetFormat(outputDesc.GetFormat());
    dwOutputDesc.SetOriginFormat(outputDesc.GetOriginFormat());
    dwOutputDesc.SetDataType(outputDesc.GetDataType());
    dwNode.UpdateOutputDesc(kDwOutputIndex, dwOutputDesc);

    output = EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(dwNode, kDwOutputIndex));

    return true;
}

bool DepthwiseDwMulFusionPass::MeetRequirements(const GNode& node)
{
    AscendString nodeType;
    node.GetType(nodeType);

    TensorDesc outputDesc;
    OP_CHECK_IF((node.GetOutputDesc(kOutputIndex, outputDesc) != GRAPH_SUCCESS),
                OP_LOGE(DEPTHWISE_DW_PASS_NAME.GetString(), "Get output desc failed"), return false);

    int64_t groups = 0;
    node.GetAttr("groups", groups);
    if (groups <= 0) {
        OP_LOGD(DEPTHWISE_DW_PASS_NAME.GetString(), "groups=%ld should be > 0", groups);
        return false;
    }

    Format originFormat = outputDesc.GetOriginFormat();
    if (originFormat != FORMAT_NCHW && originFormat != FORMAT_HWCN) {
        OP_LOGD(DEPTHWISE_DW_PASS_NAME.GetString(), "Unsupported output format");
        return false;
    }

    auto outputShapeDims = outputDesc.GetShape().GetDims();
    if (static_cast<int32_t>(outputShapeDims.size()) != kMaxDimNum) {
        if (outputShapeDims.size() == kUnknownRankDim && outputShapeDims[0] == kUnknownRankShape) {
            OP_LOGD(DEPTHWISE_DW_PASS_NAME.GetString(), "Dynamic rank detected, skip");
            return false;
        }
        OP_LOGD(DEPTHWISE_DW_PASS_NAME.GetString(), "Output dim != 4");
        return false;
    }

    if (CheckSocArch35()) {
        std::vector<int64_t> filterSize;
        if (node.GetAttr("filter_size", filterSize) == GRAPH_SUCCESS) {
            for (auto dim : filterSize) {
                if (dim <= 0) {
                    OP_LOGD(DEPTHWISE_DW_PASS_NAME.GetString(), "filter_size dim %ld <= 0", dim);
                    return false;
                }
            }
        }
    }

    return true;
}

GraphUniqPtr DepthwiseDwMulFusionPass::Replacement(const GNode& node)
{
    OP_LOGD(DEPTHWISE_DW_PASS_NAME.GetString(), "Replacement start");

    AscendString nodeType;
    node.GetType(nodeType);
    bool isDyn = (std::string(nodeType.GetString()) == std::string(DEPTHWISE_DW_DYN_OP.GetString()));

    TensorDesc outputDesc;
    OP_CHECK_IF((node.GetOutputDesc(kOutputIndex, outputDesc) != GRAPH_SUCCESS),
                OP_LOGE(DEPTHWISE_DW_PASS_NAME.GetString(), "Get output desc failed"), return nullptr);

    Format originFormat = outputDesc.GetOriginFormat();
    auto outputShapeDims = outputDesc.GetShape().GetDims();

    std::vector<int64_t> filterSize;
    if (node.GetAttr("filter_size", filterSize) != GRAPH_SUCCESS || filterSize.empty()) {
        filterSize = outputShapeDims;
    }

    std::vector<int64_t> reshapeShapeVec;
    bool buildShapeRet = BuildReshapeShape(originFormat, filterSize, reshapeShapeVec);
    OP_CHECK_IF(!buildShapeRet,
                OP_LOGE(DEPTHWISE_DW_PASS_NAME.GetString(), "Build reshape shape failed"), return nullptr);

    auto builder = EsGraphBuilder("replacement");
    bool needTranspose = (originFormat == FORMAT_NCHW);

    std::string targetOpType = isDyn ? "Conv2DBackpropFilter" : "Conv2DBackpropFilterD";

    if (isDyn) {
        auto [input, filterSizeTensor, gradOutput] = builder.CreateInputs<3>();

        TensorDesc inputDesc;
        node.GetInputDesc(0, inputDesc);
        SetPlaceholderDesc(input, kTensorDefaultOutputIndex, inputDesc);

        TensorDesc filterSizeDesc;
        node.GetInputDesc(1, filterSizeDesc);
        SetPlaceholderDesc(filterSizeTensor, kTensorDefaultOutputIndex, filterSizeDesc);

        TensorDesc gradOutputDesc;
        node.GetInputDesc(2, gradOutputDesc);
        SetPlaceholderDesc(gradOutput, kTensorDefaultOutputIndex, gradOutputDesc);

        EsTensorHolder dwOutput;
        bool dwRet = BuildDwNode(builder, node, targetOpType, input, gradOutput,
                                 reshapeShapeVec, dwOutput, &filterSizeTensor);
        OP_CHECK_IF(!dwRet,
                    OP_LOGE(DEPTHWISE_DW_PASS_NAME.GetString(), "Build dw node failed"),
                    return nullptr);

        EsTensorHolder reshapeOutput;
        TensorDesc dwOutputDesc;
        dwOutput.GetProducer()->GetOutputDesc(kDwOutputIndex, dwOutputDesc);
        bool reshapeRet = BuildReshapeNode(builder, dwOutput, dwOutputDesc,
                                           reshapeShapeVec, outputDesc, reshapeOutput);
        OP_CHECK_IF(!reshapeRet,
                    OP_LOGE(DEPTHWISE_DW_PASS_NAME.GetString(), "Build reshape node failed"),
                    return nullptr);

        EsTensorHolder finalOutput = reshapeOutput;
        if (needTranspose) {
            EsTensorHolder transposeOutput;
            TensorDesc transposeOutputDesc;
            bool transRet = BuildTransposeNode(builder, reshapeOutput, outputDesc,
                                               transposeOutput, transposeOutputDesc);
            OP_CHECK_IF(!transRet,
                        OP_LOGE(DEPTHWISE_DW_PASS_NAME.GetString(), "Build transpose node failed"),
                        return nullptr);
            finalOutput = transposeOutput;
        }

        return builder.BuildAndReset(std::vector<EsTensorHolder>{finalOutput});
    }

    auto [input, gradOutput] = builder.CreateInputs<2>();

    TensorDesc inputDesc;
    node.GetInputDesc(0, inputDesc);
    SetPlaceholderDesc(input, kTensorDefaultOutputIndex, inputDesc);

    TensorDesc gradOutputDesc;
    node.GetInputDesc(1, gradOutputDesc);
    SetPlaceholderDesc(gradOutput, kTensorDefaultOutputIndex, gradOutputDesc);

    EsTensorHolder dwOutput;
    bool dwRet = BuildDwNode(builder, node, targetOpType, input, gradOutput,
                             reshapeShapeVec, dwOutput);
    OP_CHECK_IF(!dwRet,
                OP_LOGE(DEPTHWISE_DW_PASS_NAME.GetString(), "Build dw node failed"),
                return nullptr);

    EsTensorHolder reshapeOutput;
    TensorDesc dwOutputDesc;
    dwOutput.GetProducer()->GetOutputDesc(kDwOutputIndex, dwOutputDesc);
    bool reshapeRet = BuildReshapeNode(builder, dwOutput, dwOutputDesc,
                                       reshapeShapeVec, outputDesc, reshapeOutput);
    OP_CHECK_IF(!reshapeRet,
                OP_LOGE(DEPTHWISE_DW_PASS_NAME.GetString(), "Build reshape node failed"),
                return nullptr);

    EsTensorHolder finalOutput = reshapeOutput;
    if (needTranspose) {
        EsTensorHolder transposeOutput;
        TensorDesc transposeOutputDesc;
        bool transRet = BuildTransposeNode(builder, reshapeOutput, outputDesc,
                                           transposeOutput, transposeOutputDesc);
        OP_CHECK_IF(!transRet,
                    OP_LOGE(DEPTHWISE_DW_PASS_NAME.GetString(), "Build transpose node failed"),
                    return nullptr);
        finalOutput = transposeOutput;
    }

    return builder.BuildAndReset(std::vector<EsTensorHolder>{finalOutput});
}

static const std::vector<ge::AscendString> kDepthwiseDwOpTypes = {DEPTHWISE_DW_OP, DEPTHWISE_DW_DYN_OP};
REG_DECOMPOSE_PASS(DepthwiseDwMulFusionPass, kDepthwiseDwOpTypes)
    .Stage(CustomPassStage::kCompatibleInherited);

} // namespace ops
