/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "conv3d_backprop_fusion_utils_pass.h"
#include "log/log.h"

namespace ops {
using namespace ge;
using namespace ge::es;
using namespace Conv3DBackpropFusionUtils;

std::vector<int64_t> Conv3DBackpropFusionUtilsPass::CalcTransposeShape(
    const std::vector<int64_t>& inputShape, const std::vector<int32_t>& perm)
{
    std::vector<int64_t> retShape;
    for (size_t i = 0; i < perm.size() && i < inputShape.size(); ++i) {
        if (perm[i] >= 0 && static_cast<size_t>(perm[i]) < inputShape.size()) {
            retShape.push_back(inputShape[perm[i]]);
        }
    }
    return retShape;
}

std::vector<int64_t> Conv3DBackpropFusionUtilsPass::NdHwcToNcdhw(const std::vector<int64_t>& ndhwc)
{
    return ndhwc.size() == CONV3D_DIM_LENGTH ?
           std::vector<int64_t>{ndhwc[N_DIM_NDHWC_INDEX], ndhwc[C_DIM_NDHWC_INDEX],
                                ndhwc[D_DIM_NDHWC_INDEX], ndhwc[H_DIM_NDHWC_INDEX], ndhwc[W_DIM_NDHWC_INDEX]} :
           ndhwc;
}

void Conv3DBackpropFusionUtilsPass::SetPlaceholderDesc(
    EsTensorHolder& tensorHolder, int64_t idx, const TensorDesc& desc)
{
    auto* producer = tensorHolder.GetProducer();
    if (producer == nullptr) {
        return;
    }
    producer->UpdateOutputDesc(static_cast<uint32_t>(idx), desc);
}

bool Conv3DBackpropFusionUtilsPass::InWhitelist(
    const std::vector<int64_t>& shape, const std::vector<std::vector<int64_t>>& whitelist)
{
    return std::find(whitelist.begin(), whitelist.end(), shape) != whitelist.end();
}

bool Conv3DBackpropFusionUtilsPass::CheckSocAndIntrinsic(
    const std::map<std::string, NpuArch>& supportSocList, NpuArch& npuArch)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    if (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS) {
        return false;
    }
    const std::string soc = platformInfo.str_info.short_soc_version;
    if (supportSocList.find(soc) == supportSocList.end() ||
        platformInfo.ai_core_intrinsic_dtype_map.find("Intrinsic_data_move_out2l1_dn2nz") ==
            platformInfo.ai_core_intrinsic_dtype_map.end()) {
        return false;
    }
    npuArch = supportSocList.at(soc);
    return true;
}

bool Conv3DBackpropFusionUtilsPass::IsSupportedDtype(
    DataType dtype, const std::set<DataType>& supportedDtypes)
{
    return supportedDtypes.find(dtype) != supportedDtypes.end();
}

bool Conv3DBackpropFusionUtilsPass::CreateTransposeNode(
    EsGraphBuilder& builder, const TransposeNodeConfig& config,
    EsTensorHolder& output, TensorDesc& outDesc, const AscendString& opType)
{
    auto* graph = builder.GetCGraphBuilder()->GetGraph();
    if (graph == nullptr) {
        return false;
    }
    
    auto* producer = config.input.GetProducer();
    if (producer == nullptr) {
        OP_LOGE(opType.GetString(), "input producer is nullptr in CreateTransposeNode");
        return false;
    }
    
    TensorDesc inDesc;
    producer->GetOutputDesc(config.input.GetProducerOutIndex(), inDesc);
    
    auto transposeNode = ge::es::CompliantNodeBuilder(graph)
                             .OpType("Transpose")
                             .Name(config.name.c_str())
                             .IrDefInputs(
                                 {{"x", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                  {"perm", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                             .IrDefOutputs({{"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                             .Build();
    
    // 连接主输入 x（Transpose 的第0个输入）
    if (ge::es::AddEdgeAndUpdatePeerDesc(*graph, *producer, 
                                         TENSOR_DEFAULT_OUTPUT_INDEX, 
                                         transposeNode, 
                                         TRANSPOSE_INPUT_X_INDEX) != GRAPH_SUCCESS) {
        OP_LOGE(opType.GetString(), "Add edge for transpose input failed");
        return false;
    }
    transposeNode.UpdateInputDesc(TRANSPOSE_INPUT_X_INDEX, inDesc);
    
    // 创建 perm 常量张量并连接（Transpose 的第1个输入）
    auto permTensorHolder = builder.CreateVector(config.perm);
    auto* permTensorProducer = permTensorHolder.GetProducer();
    if (permTensorProducer == nullptr) {
        OP_LOGE(opType.GetString(), "perm producer is nullptr");
        return false;
    }
    
    if (ge::es::AddEdgeAndUpdatePeerDesc(*graph, *permTensorProducer, 
                                         TENSOR_DEFAULT_OUTPUT_INDEX, 
                                         transposeNode, 
                                         TRANSPOSE_INPUT_PERM_INDEX) != GRAPH_SUCCESS) {
        OP_LOGE(opType.GetString(), "Add edge for transpose perm failed");
        return false;
    }
    
    TensorDesc permTensorDesc;
    permTensorProducer->GetOutputDesc(TENSOR_DEFAULT_OUTPUT_INDEX, permTensorDesc);
    transposeNode.UpdateInputDesc(TRANSPOSE_INPUT_PERM_INDEX, permTensorDesc);

    // 设置输出描述（Transpose 的第0个输出）
    outDesc.SetDataType(inDesc.GetDataType());
    auto outShape = CalcTransposeShape(inDesc.GetShape().GetDims(), config.perm);
    outDesc.SetShape(Shape(outShape));
    outDesc.SetOriginShape(Shape(outShape));
    outDesc.SetFormat(config.format);
    outDesc.SetOriginFormat(config.format);
    transposeNode.UpdateOutputDesc(TRANSPOSE_OUTPUT_Y_INDEX, outDesc);

    output = EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(transposeNode, 
                                                                                 TRANSPOSE_OUTPUT_Y_INDEX));
    return true;
}

std::string Conv3DBackpropFusionUtilsPass::DtypeToShortString(DataType dtype)
{
    switch (dtype) {
        case DataType::DT_BF16:
            return "BF16";
        case DataType::DT_FLOAT16:
            return "FP16";
        case DataType::DT_FLOAT:
            return "FP32";
        default:
            return "UNKNOWN";
    }
}

} // namespace ops