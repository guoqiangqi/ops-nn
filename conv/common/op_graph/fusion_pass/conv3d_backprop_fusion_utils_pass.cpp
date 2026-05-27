/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "conv3d_backprop_fusion_utils_pass.h"

#include "ge/compliant_node_builder.h"
#include "ge/ge_utils.h"
#include "log/log.h"
#include "platform/platform_info.h"

namespace ops {
namespace Conv3DBackpropFusionUtils {
using namespace ge;
using namespace ge::es;
using namespace fe;

void Conv3DBackpropFusionUtilsPass::SetFullTensorDesc(TensorDesc& desc, const TensorDesc& src)
{
    desc.SetDataType(src.GetDataType());
    desc.SetShape(src.GetShape());
    desc.SetFormat(src.GetFormat());
    desc.SetOriginShape(src.GetShape());
    desc.SetOriginFormat(src.GetFormat());
}

std::vector<int64_t> Conv3DBackpropFusionUtilsPass::CalcTransposeShape(
    const std::vector<int64_t>& inShape, const std::vector<int32_t>& perm)
{
    std::vector<int64_t> outShape;
    for (size_t i = 0; i < perm.size() && i < inShape.size(); ++i) {
        if (perm[i] >= 0 && static_cast<size_t>(perm[i]) < inShape.size()) {
            outShape.push_back(inShape[perm[i]]);
        }
    }
    return outShape;
}


void Conv3DBackpropFusionUtilsPass::SetPlaceholderDesc(GNode* producer, int64_t idx, const TensorDesc& src)
{
    if (producer == nullptr) {
        return;
    }
    TensorDesc desc;
    producer->GetOutputDesc(static_cast<uint32_t>(idx), desc);
    SetFullTensorDesc(desc, src);
    producer->UpdateOutputDesc(static_cast<uint32_t>(idx), desc);
}

bool Conv3DBackpropFusionUtilsPass::CheckSocAndIntrinsic(
    const std::map<std::string, NpuArch>& socList, const std::string& intrinsicName, NpuArch& npuArch)
{
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    FUSION_PASS_CHECK(
        PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS,
        OP_LOGE(UTIL_NAME, "Get platform info failed."), return false);

    const std::string soc = platformInfo.str_info.short_soc_version;
    FUSION_PASS_CHECK(
        socList.find(soc) == socList.end(),
        OP_LOGE(UTIL_NAME, "Current soc %s not supported.", soc.c_str()), return false);

    FUSION_PASS_CHECK(
        platformInfo.ai_core_intrinsic_dtype_map.find(intrinsicName) ==
            platformInfo.ai_core_intrinsic_dtype_map.end(),
        OP_LOGE(UTIL_NAME, "Intrinsic %s not supported on soc %s.", intrinsicName.c_str(), soc.c_str()),
        return false);

    npuArch = socList.at(soc);
    OP_LOGD(UTIL_NAME, "Current NpuArch is DAV_%u.", npuArch);
    return true;
}

bool Conv3DBackpropFusionUtilsPass::IsSupportedDtype(DataType dtype)
{
    return SUPPORTED_DTYPES.find(dtype) != SUPPORTED_DTYPES.end();
}

bool Conv3DBackpropFusionUtilsPass::GetNodeAttrs(
    const GNode& node, BackpropBaseAttrs& attrs, const std::string& defaultFormat)
{
    AscendString name;
    node.GetName(name);
    FUSION_PASS_CHECK(
        node.GetAttr("strides", attrs.strides) != GRAPH_SUCCESS ||
            node.GetAttr("pads", attrs.pads) != GRAPH_SUCCESS ||
            node.GetAttr("dilations", attrs.dilations) != GRAPH_SUCCESS ||
            node.GetAttr("groups", attrs.groups) != GRAPH_SUCCESS,
        OP_LOGE(UTIL_NAME, "Get attrs from %s failed.", name.GetString()),
        return false);

    AscendString fmt;
    attrs.dataFormat = (node.GetAttr("data_format", fmt) == GRAPH_SUCCESS) ? fmt.GetString() : defaultFormat;
    node.GetAttr("_op_impl_mode_enum", attrs.opImplModeEnum);
    return true;
}

bool Conv3DBackpropFusionUtilsPass::CreateTransposeNode(
    EsGraphBuilder& builder, EsTensorHolder& output,
    const EsTensorHolder& input, const std::vector<int32_t>& perm, const std::string& name, Format descFormat)
{
    auto* graph = builder.GetCGraphBuilder()->GetGraph();
    FUSION_PASS_CHECK(graph == nullptr,
        OP_LOGE(UTIL_NAME, "Get graph failed in CreateTransposeNode for %s.", name.c_str()),
        return false);

    auto* producer = input.GetProducer();
    FUSION_PASS_CHECK(producer == nullptr,
        OP_LOGE(UTIL_NAME, "Input producer is nullptr in CreateTransposeNode for %s.", name.c_str()),
        return false);

    TensorDesc inDesc;
    producer->GetOutputDesc(input.GetProducerOutIndex(), inDesc);
    auto node = CompliantNodeBuilder(graph)
                    .OpType("Transpose")
                    .Name(name.c_str())
                    .IrDefInputs(
                        {{ "x", CompliantNodeBuilder::kEsIrInputRequired, "" },
                         { "perm", CompliantNodeBuilder::kEsIrInputRequired, "" }})
                    .IrDefOutputs({{ "y", CompliantNodeBuilder::kEsIrOutputRequired, "" }})
                    .Build();

    FUSION_PASS_CHECK(AddEdgeAndUpdatePeerDesc(*graph, *producer, 0, node, 0) != GRAPH_SUCCESS,
        OP_LOGE(UTIL_NAME, "Add edge for transpose input failed in CreateTransposeNode for %s.", name.c_str()),
        return false);

    node.UpdateInputDesc(0, inDesc);
    auto permNode = builder.CreateVector(perm);
    auto* permProducer = permNode.GetProducer();
    FUSION_PASS_CHECK(permProducer == nullptr,
        OP_LOGE(UTIL_NAME, "Perm producer is nullptr in CreateTransposeNode for %s.", name.c_str()),
        return false);

    FUSION_PASS_CHECK(AddEdgeAndUpdatePeerDesc(*graph, *permProducer, 0, node, 1) != GRAPH_SUCCESS,
        OP_LOGE(UTIL_NAME, "Add edge for transpose perm failed in CreateTransposeNode for %s.", name.c_str()),
        return false);

    TensorDesc permDesc;
    permProducer->GetOutputDesc(0, permDesc);
    node.UpdateInputDesc(1, permDesc);

    TensorDesc outDesc;
    outDesc.SetDataType(inDesc.GetDataType());
    auto outShape = CalcTransposeShape(inDesc.GetShape().GetDims(), perm);
    outDesc.SetShape(Shape(outShape));
    outDesc.SetOriginShape(Shape(outShape));
    outDesc.SetFormat(descFormat);
    outDesc.SetOriginFormat(descFormat);
    node.UpdateOutputDesc(0, outDesc);

    output = EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
    return true;
}

} // namespace Conv3DBackpropFusionUtils
} // namespace ops