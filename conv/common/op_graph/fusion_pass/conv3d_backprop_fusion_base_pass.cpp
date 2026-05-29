/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "conv3d_backprop_fusion_base_pass.h"
#include "log/log.h"

namespace ops {
using namespace ge;
using namespace Conv3DBackpropFusionUtils;

void Conv3DBackpropFusionBasePass::InitMember()
{
    npuArch = NpuArch::DAV_RESV;
    srcInSizeDesc = TensorDesc();
    srcFltDesc = TensorDesc();
    srcDedyDesc = TensorDesc();
    srcOutDesc = TensorDesc();
    isDynamic = false;
    conv3dBpInputAttr.Reset();
}

bool Conv3DBackpropFusionBasePass::CheckSocAndIntrinsic()
{
    return Conv3DBackpropFusionUtilsPass::CheckSocAndIntrinsic(SUPPORT_SOC_LIST, npuArch);
}

bool Conv3DBackpropFusionBasePass::CheckDtypeAndSaveDescs(const GNode& node)
{
    // 获取输入索引
    int32_t inputIdx0 = 0;
    int32_t inputIdx1 = 1;
    int32_t outBackpropIdx = 2;
    GetInputIndex(inputIdx0, inputIdx1, outBackpropIdx);
    
    // 获取Tensor描述
    if (node.GetInputDesc(inputIdx0, srcInSizeDesc) != GRAPH_SUCCESS ||
        node.GetInputDesc(inputIdx1, srcFltDesc) != GRAPH_SUCCESS ||
        node.GetInputDesc(outBackpropIdx, srcDedyDesc) != GRAPH_SUCCESS ||
        node.GetOutputDesc(OUTPUT_INDEX, srcOutDesc) != GRAPH_SUCCESS) {
        OP_LOGD(GetNodeType().GetString(), "Get input/output desc failed");
        return false;
    }
    
    // 获取需要检查dtype的输入索引（由子类决定）
    auto dtypeCheckIndices = GetDtypeCheckInputIndices();
    
    // 统一检查逻辑：
    // 1. 检查指定的输入dtype
    // 2. 检查out_backprop的dtype（固定检查索引2）
    // 3. 检查output的dtype
    bool dtypeCheckFailed = false;
    std::string failedDtypes;
    
    // 检查指定输入的dtype
    for (int32_t idx : dtypeCheckIndices) {
        ge::TensorDesc desc;
        if (node.GetInputDesc(idx, desc) == GRAPH_SUCCESS) {
            DataType dtype = desc.GetDataType();
            if (!Conv3DBackpropFusionUtilsPass::IsSupportedDtype(dtype, SUPPORTED_DTYPES)) {
                dtypeCheckFailed = true;
                failedDtypes += "input" + std::to_string(idx) + "=" + 
                    Conv3DBackpropFusionUtilsPass::DtypeToShortString(dtype) + ", ";
            }
        }
    }
    
    // 检查out_backprop的dtype（固定索引2）
    DataType dedyDtype = srcDedyDesc.GetDataType();
    if (!Conv3DBackpropFusionUtilsPass::IsSupportedDtype(dedyDtype, SUPPORTED_DTYPES)) {
        dtypeCheckFailed = true;
        failedDtypes += "out_backprop=" + Conv3DBackpropFusionUtilsPass::DtypeToShortString(dedyDtype) + ", ";
    }
    
    // 检查output的dtype
    DataType outDtype = srcOutDesc.GetDataType();
    if (!Conv3DBackpropFusionUtilsPass::IsSupportedDtype(outDtype, SUPPORTED_DTYPES)) {
        dtypeCheckFailed = true;
        failedDtypes += "output=" + Conv3DBackpropFusionUtilsPass::DtypeToShortString(outDtype);
    }
    
    if (dtypeCheckFailed) {
        OP_LOGD(GetNodeType().GetString(), "Unsupported dtype: %s", failedDtypes.c_str());
        return false;
    }
    
    return true;
}

bool Conv3DBackpropFusionBasePass::MeetRequirements(const GNode& convBpInputNode)
{
    InitMember();
    if (!CheckSocAndIntrinsic()) {
        OP_LOGD(GetNodeType().GetString(), "SOC check failed");
        return false;
    }
    if (!CheckDtypeAndSaveDescs(convBpInputNode)) {
        OP_LOGD(GetNodeType().GetString(), "Dtype check failed");
        return false;
    }
    OP_LOGD(GetNodeType().GetString(), "SOC and dtype check passed");
    return true;
}

bool Conv3DBackpropFusionBasePass::GetNodeAttrs(const GNode& node)
{
    AscendString name;
    node.GetName(name);

    // 获取基本属性
    if (node.GetAttr("strides", conv3dBpInputAttr.strides) != GRAPH_SUCCESS ||
        node.GetAttr("pads", conv3dBpInputAttr.pads) != GRAPH_SUCCESS ||
        node.GetAttr("dilations", conv3dBpInputAttr.dilations) != GRAPH_SUCCESS ||
        node.GetAttr("groups", conv3dBpInputAttr.groups) != GRAPH_SUCCESS) {
        OP_LOGE(GetNodeType().GetString(), "Get attrs from %s failed", name.GetString());
        return false;
    }

    // 获取 data_format 属性（可选）
    AscendString formatStr;
    conv3dBpInputAttr.dataFormat =
        (node.GetAttr("data_format", formatStr) == GRAPH_SUCCESS) ? formatStr.GetString() : "NCDHW";

    // 获取 _op_impl_mode_enum 属性（可选）
    node.GetAttr("_op_impl_mode_enum", conv3dBpInputAttr.opImplModeEnum);

    // 计算 hf32 标志
    conv3dBpInputAttr.hf32 =
        srcDedyDesc.GetDataType() == DataType::DT_FLOAT && 
        conv3dBpInputAttr.opImplModeEnum == HF32_PRECISION_MODE_INT;

    conv3dBpInputAttr.opImplModeEnum = conv3dBpInputAttr.hf32 ? conv3dBpInputAttr.opImplModeEnum : 0x1;

    OP_LOGD(GetNodeType().GetString(),
        "GetNodeAttrs success: strides=%zu, pads=%zu, dilations=%zu, groups=%ld, format=%s, implMode=%ld, hf32=%d",
        conv3dBpInputAttr.strides.size(), conv3dBpInputAttr.pads.size(), 
        conv3dBpInputAttr.dilations.size(), conv3dBpInputAttr.groups, 
        conv3dBpInputAttr.dataFormat.c_str(), conv3dBpInputAttr.opImplModeEnum,
        conv3dBpInputAttr.hf32);

    return true;
}

} // namespace ops