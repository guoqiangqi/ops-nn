/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "depthwise_df_fusion_pass.h"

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
constexpr uint32_t kFilterIndexD = 0U;
constexpr uint32_t kFilterIndex = 1U;
constexpr uint32_t kGradOutputIndexD = 1U;
constexpr uint32_t kGradOutputIndex = 2U;
constexpr int32_t kOutputIndex = 0;
constexpr int32_t kGradOutputDim = 4;
constexpr int64_t kGroupMaxRange = 65535;
constexpr int32_t kUnknownRankDim = 1;
constexpr int64_t kUnknownRankDimValue = -2;
constexpr int32_t kTransposeInputXIndex = 0;
constexpr int32_t kTransposeInputPermIndex = 1;
constexpr int32_t kTransposeOutputYIndex = 0;
constexpr int32_t kReshapeInputXIndex = 0;
constexpr int32_t kReshapeInputShapeIndex = 1;
constexpr int32_t kReshapeOutputYIndex = 0;
constexpr int32_t kDxFilterIndex = 0;
constexpr int32_t kDxGradOutputIndex = 1;
constexpr int32_t kDxOutputIndex = 0;
constexpr int32_t kTensorDefaultOutputIndex = 0;

void SetPlaceholderDesc(EsTensorHolder& tensorHolder, int64_t idx, const TensorDesc& desc)
{
    auto* producer = tensorHolder.GetProducer();
    if (producer == nullptr) {
        return;
    }
    producer->UpdateOutputDesc(static_cast<uint32_t>(idx), desc);
}
} // namespace

bool DepthwiseDfFusionPass::CheckSocArch35() const
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    if (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS) {
        OP_LOGD(DEPTHWISE_DF_PASS_NAME.GetString(), "Cannot get platform info.");
        return false;
    }
    return platformInfo.ai_core_intrinsic_dtype_map.find("Intrinsic_data_move_out2l1_dn2nz") !=
           platformInfo.ai_core_intrinsic_dtype_map.end();
}

bool DepthwiseDfFusionPass::CheckDepthwiseDfDesc(const GNode& node, const TensorDesc& filterDesc,
                                                  int64_t groups) const
{
    AscendString nodeType;
    node.GetType(nodeType);
    bool isDyn = (std::string(nodeType.GetString()) == std::string(DEPTHWISE_DF_DYN_OP.GetString()));
    uint32_t gradOutputIdx = isDyn ? kGradOutputIndex : kGradOutputIndexD;

    TensorDesc dedyDesc;
    OP_CHECK_IF((node.GetInputDesc(gradOutputIdx, dedyDesc) != GRAPH_SUCCESS),
                OP_LOGE(DEPTHWISE_DF_PASS_NAME.GetString(), "Get grad_output desc failed"), return false);

    TensorDesc outputDesc;
    OP_CHECK_IF((node.GetOutputDesc(kOutputIndex, outputDesc) != GRAPH_SUCCESS),
                OP_LOGE(DEPTHWISE_DF_PASS_NAME.GetString(), "Get output desc failed"), return false);

    if (CheckSocArch35()) {
        auto filterOriShapeDims = filterDesc.GetOriginShape().GetDims();
        for (auto filterDim : filterOriShapeDims) {
            OP_CHECK_IF(filterDim <= 0,
                        OP_LOGE(DEPTHWISE_DF_PASS_NAME.GetString(),
                                "%ld in filter shape should be positive.", filterDim),
                        return false);
        }

        auto dedyOriShape = dedyDesc.GetOriginShape();
        int32_t dedyDims = dedyOriShape.GetDims().size();
        OP_CHECK_IF(dedyDims != kGradOutputDim &&
                        (dedyDims != kUnknownRankDim || dedyOriShape.GetDim(0) != kUnknownRankDimValue),
                    OP_LOGE(DEPTHWISE_DF_PASS_NAME.GetString(),
                            "out_backprop dims should be 4 or shape is [-2], but got dims=%d", dedyDims),
                    return false);

        auto gradOutputFormat = dedyDesc.GetOriginFormat();
        auto outputFormat = outputDesc.GetOriginFormat();
        OP_CHECK_IF(outputFormat != gradOutputFormat,
                    OP_LOGE(DEPTHWISE_DF_PASS_NAME.GetString(),
                            "output origin format should match out_backprop origin format"),
                    return false);
    }

    if (groups > 0) {
        OP_CHECK_IF(groups > kGroupMaxRange,
                    OP_LOGE(DEPTHWISE_DF_PASS_NAME.GetString(),
                            "groups=%ld should be in range [1, 65535].", groups),
                    return false);
    }

    return true;
}

bool DepthwiseDfFusionPass::BuildReshapeShape(const Format& filterFormat,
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
        OP_LOGE(DEPTHWISE_DF_PASS_NAME.GetString(), "Filter format only supports NCHW and HWCN.");
        return false;
    }
    return true;
}

bool DepthwiseDfFusionPass::BuildTransposeNode(EsGraphBuilder& builder, const EsTensorHolder& input,
                                                const TensorDesc& filterDesc,
                                                EsTensorHolder& transposeOutput,
                                                TensorDesc& transposeOutputDesc) const
{
    auto* graph = builder.GetCGraphBuilder()->GetGraph();
    OP_CHECK_IF(graph == nullptr,
                OP_LOGE(DEPTHWISE_DF_PASS_NAME.GetString(), "Get graph failed"), return false);

    auto* producer = input.GetProducer();
    OP_CHECK_IF(producer == nullptr,
                OP_LOGE(DEPTHWISE_DF_PASS_NAME.GetString(), "Input producer is nullptr"), return false);

    TensorDesc inDesc;
    producer->GetOutputDesc(input.GetProducerOutIndex(), inDesc);

    auto transposeNode = CompliantNodeBuilder(graph)
                             .OpType("Transpose")
                             .Name("depthwise_df_transpose")
                             .IrDefInputs({{"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
                                           {"perm", CompliantNodeBuilder::kEsIrInputRequired, ""}})
                             .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                             .Build();

    auto addXEdgeRet = AddEdgeAndUpdatePeerDesc(*graph, *producer, kTensorDefaultOutputIndex,
                                                 transposeNode, kTransposeInputXIndex);
    OP_CHECK_IF(addXEdgeRet != GRAPH_SUCCESS,
                OP_LOGE(DEPTHWISE_DF_PASS_NAME.GetString(), "Add edge for transpose x input failed"),
                return false);
    transposeNode.UpdateInputDesc(kTransposeInputXIndex, inDesc);

    auto permTensorHolder = builder.CreateVector(kTransposePerm);
    auto* permProducer = permTensorHolder.GetProducer();
    OP_CHECK_IF(permProducer == nullptr,
                OP_LOGE(DEPTHWISE_DF_PASS_NAME.GetString(), "Perm producer is nullptr"), return false);

    auto addPermEdgeRet = AddEdgeAndUpdatePeerDesc(*graph, *permProducer, kTensorDefaultOutputIndex,
                                                    transposeNode, kTransposeInputPermIndex);
    OP_CHECK_IF(addPermEdgeRet != GRAPH_SUCCESS,
                OP_LOGE(DEPTHWISE_DF_PASS_NAME.GetString(), "Add edge for transpose perm input failed"),
                return false);

    TensorDesc permTensorDesc;
    permProducer->GetOutputDesc(kTensorDefaultOutputIndex, permTensorDesc);
    transposeNode.UpdateInputDesc(kTransposeInputPermIndex, permTensorDesc);

    std::vector<int64_t> filterOutputShapeVec = inDesc.GetShape().GetDims();
    std::swap(filterOutputShapeVec[kNchwNDim], filterOutputShapeVec[kNchwCDim]);

    transposeOutputDesc.SetDataType(inDesc.GetDataType());
    transposeOutputDesc.SetShape(Shape(filterOutputShapeVec));
    transposeOutputDesc.SetOriginShape(Shape(filterOutputShapeVec));
    transposeOutputDesc.SetFormat(inDesc.GetFormat());
    transposeOutputDesc.SetOriginFormat(inDesc.GetOriginFormat());
    transposeNode.UpdateOutputDesc(kTransposeOutputYIndex, transposeOutputDesc);

    transposeOutput = EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(
        transposeNode, kTransposeOutputYIndex));

    return true;
}

bool DepthwiseDfFusionPass::BuildReshapeNode(EsGraphBuilder& builder, const EsTensorHolder& input,
                                              const TensorDesc& inputDesc,
                                              const std::vector<int64_t>& reshapeShapeVec,
                                              const TensorDesc& filterDesc,
                                              EsTensorHolder& reshapeOutput) const
{
    auto* graph = builder.GetCGraphBuilder()->GetGraph();
    OP_CHECK_IF(graph == nullptr,
                OP_LOGE(DEPTHWISE_DF_PASS_NAME.GetString(), "Get graph failed"), return false);

    auto* producer = input.GetProducer();
    OP_CHECK_IF(producer == nullptr,
                OP_LOGE(DEPTHWISE_DF_PASS_NAME.GetString(), "Input producer is nullptr in reshape"),
                return false);

    auto reshapeNode = CompliantNodeBuilder(graph)
                           .OpType("Reshape")
                           .Name("depthwise_df_reshape")
                           .IrDefInputs({{"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
                                         {"shape", CompliantNodeBuilder::kEsIrInputRequired, ""}})
                           .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                           .Build();

    auto addXEdgeRet = AddEdgeAndUpdatePeerDesc(*graph, *producer, kTensorDefaultOutputIndex,
                                                 reshapeNode, kReshapeInputXIndex);
    OP_CHECK_IF(addXEdgeRet != GRAPH_SUCCESS,
                OP_LOGE(DEPTHWISE_DF_PASS_NAME.GetString(), "Add edge for reshape x input failed"),
                return false);
    reshapeNode.UpdateInputDesc(kReshapeInputXIndex, inputDesc);

    auto shapeTensorHolder = builder.CreateVector(reshapeShapeVec);
    auto* shapeProducer = shapeTensorHolder.GetProducer();
    OP_CHECK_IF(shapeProducer == nullptr,
                OP_LOGE(DEPTHWISE_DF_PASS_NAME.GetString(), "Shape tensor producer is nullptr"),
                return false);

    auto addShapeEdgeRet = AddEdgeAndUpdatePeerDesc(*graph, *shapeProducer, kTensorDefaultOutputIndex,
                                                     reshapeNode, kReshapeInputShapeIndex);
    OP_CHECK_IF(addShapeEdgeRet != GRAPH_SUCCESS,
                OP_LOGE(DEPTHWISE_DF_PASS_NAME.GetString(), "Add edge for reshape shape input failed"),
                return false);

    TensorDesc shapeTensorDesc;
    shapeProducer->GetOutputDesc(kTensorDefaultOutputIndex, shapeTensorDesc);
    reshapeNode.UpdateInputDesc(kReshapeInputShapeIndex, shapeTensorDesc);

    TensorDesc reshapeOutputDesc;
    reshapeOutputDesc.SetDataType(filterDesc.GetDataType());
    reshapeOutputDesc.SetShape(Shape(reshapeShapeVec));
    reshapeOutputDesc.SetOriginShape(Shape(reshapeShapeVec));
    reshapeOutputDesc.SetFormat(filterDesc.GetFormat());
    reshapeOutputDesc.SetOriginFormat(filterDesc.GetOriginFormat());
    reshapeNode.UpdateOutputDesc(kReshapeOutputYIndex, reshapeOutputDesc);

    reshapeOutput = EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(
        reshapeNode, kReshapeOutputYIndex));

    return true;
}

bool DepthwiseDfFusionPass::BuildDepthwiseDxNode(EsGraphBuilder& builder, const GNode& origNode,
                                                   const std::string& targetOpType,
                                                   const EsTensorHolder& filterInput,
                                                   const EsTensorHolder& gradOutputInput,
                                                   const std::vector<int64_t>& reshapeShapeVec,
                                                   EsTensorHolder& output,
                                                   const EsTensorHolder* inputSizeInput) const
{
    auto* graph = builder.GetCGraphBuilder()->GetGraph();
    OP_CHECK_IF(graph == nullptr,
                OP_LOGE(DEPTHWISE_DF_PASS_NAME.GetString(), "Get graph failed"), return false);

    bool hasInputSize = (inputSizeInput != nullptr);

    auto dxNode = [&]() -> GNode {
        if (hasInputSize) {
            return CompliantNodeBuilder(graph)
                .OpType(targetOpType.c_str())
                .Name("depthwise_dx")
                .IrDefInputs({{"input_size", CompliantNodeBuilder::kEsIrInputRequired, ""},
                              {"filter", CompliantNodeBuilder::kEsIrInputRequired, ""},
                              {"out_backprop", CompliantNodeBuilder::kEsIrInputRequired, ""}})
                .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                .Build();
        }
        return CompliantNodeBuilder(graph)
            .OpType(targetOpType.c_str())
            .Name("depthwise_dx")
            .IrDefInputs({{"filter", CompliantNodeBuilder::kEsIrInputRequired, ""},
                          {"out_backprop", CompliantNodeBuilder::kEsIrInputRequired, ""}})
            .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
            .Build();
    }();

    auto* filterProducer = filterInput.GetProducer();
    auto* gradOutputProducer = gradOutputInput.GetProducer();
    OP_CHECK_IF(filterProducer == nullptr || gradOutputProducer == nullptr,
                OP_LOGE(DEPTHWISE_DF_PASS_NAME.GetString(), "Input producer is nullptr for dx node"),
                return false);

    if (hasInputSize) {
        constexpr int32_t kDxInputSizeIndex = 0;
        auto* inputSizeProducer = inputSizeInput->GetProducer();
        OP_CHECK_IF(inputSizeProducer == nullptr,
                    OP_LOGE(DEPTHWISE_DF_PASS_NAME.GetString(), "Input_size producer is nullptr"),
                    return false);
        auto addInputSizeEdgeRet = AddEdgeAndUpdatePeerDesc(*graph, *inputSizeProducer,
                                                             kTensorDefaultOutputIndex,
                                                             dxNode, kDxInputSizeIndex);
        OP_CHECK_IF(addInputSizeEdgeRet != GRAPH_SUCCESS,
                    OP_LOGE(DEPTHWISE_DF_PASS_NAME.GetString(),
                            "Add edge for dx input_size input failed"),
                    return false);

        TensorDesc inputSizeDesc;
        origNode.GetInputDesc(0, inputSizeDesc);
        dxNode.UpdateInputDesc(kDxInputSizeIndex, inputSizeDesc);
    }

    auto addFilterEdgeRet = AddEdgeAndUpdatePeerDesc(*graph, *filterProducer, kTensorDefaultOutputIndex,
                                                      dxNode, hasInputSize ? 1 : kDxFilterIndex);
    OP_CHECK_IF(addFilterEdgeRet != GRAPH_SUCCESS,
                OP_LOGE(DEPTHWISE_DF_PASS_NAME.GetString(), "Add edge for dx filter input failed"),
                return false);

    auto addGradEdgeRet = AddEdgeAndUpdatePeerDesc(*graph, *gradOutputProducer, kTensorDefaultOutputIndex,
                                                    dxNode, hasInputSize ? 2 : kDxGradOutputIndex);
    OP_CHECK_IF(addGradEdgeRet != GRAPH_SUCCESS,
                OP_LOGE(DEPTHWISE_DF_PASS_NAME.GetString(), "Add edge for dx grad_output input failed"),
                return false);

    std::vector<int64_t> strides;
    std::vector<int64_t> pads;
    std::vector<int64_t> dilations;
    AscendString dataFormat;

    origNode.GetAttr("strides", strides);
    origNode.GetAttr("pads", pads);
    origNode.GetAttr("dilations", dilations);
    origNode.GetAttr("data_format", dataFormat);

    dxNode.SetAttr("strides", strides);
    dxNode.SetAttr("pads", pads);
    dxNode.SetAttr("dilations", dilations);
    dxNode.SetAttr("data_format", dataFormat);

    if (!hasInputSize) {
        std::vector<int64_t> inputSize;
        if (origNode.GetAttr("input_size", inputSize) == GRAPH_SUCCESS) {
            dxNode.SetAttr("input_size", inputSize);
        }
    }

    AscendString origNodeType;
    origNode.GetType(origNodeType);
    bool isDyn = (std::string(origNodeType.GetString()) == std::string(DEPTHWISE_DF_DYN_OP.GetString()));
    uint32_t origFilterIdx = isDyn ? kFilterIndex : kFilterIndexD;
    uint32_t origGradOutputIdx = isDyn ? kGradOutputIndex : kGradOutputIndexD;

    TensorDesc filterInputDesc;
    origNode.GetInputDesc(origFilterIdx, filterInputDesc);
    filterInputDesc.SetShape(Shape(reshapeShapeVec));
    filterInputDesc.SetOriginShape(Shape(reshapeShapeVec));
    dxNode.UpdateInputDesc(hasInputSize ? 1 : kDxFilterIndex, filterInputDesc);

    TensorDesc gradOutputDesc;
    origNode.GetInputDesc(origGradOutputIdx, gradOutputDesc);
    dxNode.UpdateInputDesc(hasInputSize ? 2 : kDxGradOutputIndex, gradOutputDesc);

    TensorDesc outputDesc;
    origNode.GetOutputDesc(kOutputIndex, outputDesc);
    dxNode.UpdateOutputDesc(kDxOutputIndex, outputDesc);

    output = EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(dxNode, kDxOutputIndex));

    return true;
}

bool DepthwiseDfFusionPass::MeetRequirements(const GNode& node)
{
    AscendString nodeType;
    node.GetType(nodeType);
    bool isDyn = (std::string(nodeType.GetString()) == std::string(DEPTHWISE_DF_DYN_OP.GetString()));
    uint32_t filterIdx = isDyn ? kFilterIndex : kFilterIndexD;

    TensorDesc filterDesc;
    OP_CHECK_IF((node.GetInputDesc(filterIdx, filterDesc) != GRAPH_SUCCESS),
                OP_LOGE(DEPTHWISE_DF_PASS_NAME.GetString(), "Get filter desc failed"), return false);

    int64_t groups = 0;
    node.GetAttr("groups", groups);

    if (!CheckDepthwiseDfDesc(node, filterDesc, groups)) {
        OP_LOGD(DEPTHWISE_DF_PASS_NAME.GetString(), "Desc check failed");
        return false;
    }

    Format originFormat = filterDesc.GetOriginFormat();
    if (originFormat != FORMAT_NCHW && originFormat != FORMAT_HWCN) {
        OP_LOGD(DEPTHWISE_DF_PASS_NAME.GetString(), "Unsupported filter format");
        return false;
    }

    auto filterShapeDims = filterDesc.GetShape().GetDims();
    if (static_cast<int32_t>(filterShapeDims.size()) != kMaxDimNum) {
        OP_LOGD(DEPTHWISE_DF_PASS_NAME.GetString(), "Filter dim != 4");
        return false;
    }

    return true;
}

GraphUniqPtr DepthwiseDfFusionPass::Replacement(const GNode& node)
{
    OP_LOGD(DEPTHWISE_DF_PASS_NAME.GetString(), "Replacement start");

    AscendString nodeType;
    node.GetType(nodeType);
    bool isDyn = (std::string(nodeType.GetString()) == std::string(DEPTHWISE_DF_DYN_OP.GetString()));
    uint32_t filterIdx = isDyn ? kFilterIndex : kFilterIndexD;
    uint32_t gradOutputIdx = isDyn ? kGradOutputIndex : kGradOutputIndexD;

    TensorDesc filterDesc;
    OP_CHECK_IF((node.GetInputDesc(filterIdx, filterDesc) != GRAPH_SUCCESS),
                OP_LOGE(DEPTHWISE_DF_PASS_NAME.GetString(), "Get filter desc failed"), return nullptr);

    Format originFormat = filterDesc.GetOriginFormat();
    auto filterShapeDims = filterDesc.GetShape().GetDims();

    std::vector<int64_t> reshapeShapeVec;
    bool buildShapeRet = BuildReshapeShape(originFormat, filterShapeDims, reshapeShapeVec);
    OP_CHECK_IF(!buildShapeRet,
                OP_LOGE(DEPTHWISE_DF_PASS_NAME.GetString(), "Build reshape shape failed"), return nullptr);

    auto builder = EsGraphBuilder("replacement");
    bool needTranspose = (originFormat == FORMAT_NCHW);

    std::string targetOpType;
    if (CheckSocArch35()) {
        targetOpType = isDyn ? "Conv2DBackpropInput" : "Conv2DBackpropInputD";
    } else {
        targetOpType = isDyn ? "DepthwiseConv2DBackpropInput" : "DepthwiseConv2DBackpropInputD";
    }

    if (isDyn) {
        auto [inputSize, filter, gradOutput] = builder.CreateInputs<3>();

        TensorDesc inputSizeDesc;
        node.GetInputDesc(0, inputSizeDesc);
        SetPlaceholderDesc(inputSize, kTensorDefaultOutputIndex, inputSizeDesc);

        TensorDesc origFilterDesc;
        node.GetInputDesc(filterIdx, origFilterDesc);
        SetPlaceholderDesc(filter, kTensorDefaultOutputIndex, origFilterDesc);

        TensorDesc origGradOutputDesc;
        node.GetInputDesc(gradOutputIdx, origGradOutputDesc);
        SetPlaceholderDesc(gradOutput, kTensorDefaultOutputIndex, origGradOutputDesc);

        EsTensorHolder currentFilter = filter;
        TensorDesc currentFilterDesc = origFilterDesc;

        if (needTranspose) {
            EsTensorHolder transposeOutput;
            TensorDesc transposeOutputDesc;
            bool transRet = BuildTransposeNode(builder, currentFilter, filterDesc,
                                               transposeOutput, transposeOutputDesc);
            OP_CHECK_IF(!transRet,
                        OP_LOGE(DEPTHWISE_DF_PASS_NAME.GetString(), "Build transpose node failed"),
                        return nullptr);
            currentFilter = transposeOutput;
            currentFilterDesc = transposeOutputDesc;
        }

        EsTensorHolder reshapeOutput;
        bool reshapeRet = BuildReshapeNode(builder, currentFilter, currentFilterDesc,
                                           reshapeShapeVec, filterDesc, reshapeOutput);
        OP_CHECK_IF(!reshapeRet,
                    OP_LOGE(DEPTHWISE_DF_PASS_NAME.GetString(), "Build reshape node failed"),
                    return nullptr);

        EsTensorHolder dxOutput;
        bool dxRet = BuildDepthwiseDxNode(builder, node, targetOpType, reshapeOutput, gradOutput,
                                          reshapeShapeVec, dxOutput, &inputSize);
        OP_CHECK_IF(!dxRet,
                    OP_LOGE(DEPTHWISE_DF_PASS_NAME.GetString(), "Build depthwise dx node failed"),
                    return nullptr);

        return builder.BuildAndReset(std::vector<EsTensorHolder>{dxOutput});
    }

    auto [filter, gradOutput] = builder.CreateInputs<2>();

    TensorDesc origFilterDesc;
    node.GetInputDesc(filterIdx, origFilterDesc);
    SetPlaceholderDesc(filter, kTensorDefaultOutputIndex, origFilterDesc);

    TensorDesc origGradOutputDesc;
    node.GetInputDesc(gradOutputIdx, origGradOutputDesc);
    SetPlaceholderDesc(gradOutput, kTensorDefaultOutputIndex, origGradOutputDesc);

    EsTensorHolder currentFilter = filter;
    TensorDesc currentFilterDesc = origFilterDesc;

    if (needTranspose) {
        EsTensorHolder transposeOutput;
        TensorDesc transposeOutputDesc;
        bool transRet = BuildTransposeNode(builder, currentFilter, filterDesc,
                                           transposeOutput, transposeOutputDesc);
        OP_CHECK_IF(!transRet,
                    OP_LOGE(DEPTHWISE_DF_PASS_NAME.GetString(), "Build transpose node failed"),
                    return nullptr);
        currentFilter = transposeOutput;
        currentFilterDesc = transposeOutputDesc;
    }

    EsTensorHolder reshapeOutput;
    bool reshapeRet = BuildReshapeNode(builder, currentFilter, currentFilterDesc,
                                       reshapeShapeVec, filterDesc, reshapeOutput);
    OP_CHECK_IF(!reshapeRet,
                OP_LOGE(DEPTHWISE_DF_PASS_NAME.GetString(), "Build reshape node failed"),
                return nullptr);

    EsTensorHolder dxOutput;
    bool dxRet = BuildDepthwiseDxNode(builder, node, targetOpType, reshapeOutput, gradOutput,
                                      reshapeShapeVec, dxOutput);
    OP_CHECK_IF(!dxRet,
                OP_LOGE(DEPTHWISE_DF_PASS_NAME.GetString(), "Build depthwise dx node failed"),
                return nullptr);

    return builder.BuildAndReset(std::vector<EsTensorHolder>{dxOutput});
}

static const std::vector<ge::AscendString> kDepthwiseDfOpTypes = {DEPTHWISE_DF_OP, DEPTHWISE_DF_DYN_OP};
REG_DECOMPOSE_PASS(DepthwiseDfFusionPass, kDepthwiseDfOpTypes)
    .Stage(CustomPassStage::kCompatibleInherited);

} // namespace ops
