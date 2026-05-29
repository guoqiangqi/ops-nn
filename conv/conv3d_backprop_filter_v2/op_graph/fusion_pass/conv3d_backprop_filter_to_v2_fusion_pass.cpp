/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "conv3d_backprop_filter_to_v2_fusion_pass.h"

#include "es_nn_ops.h"
#include "log/log.h"
#include "register/register_custom_pass.h"

namespace ops {
using namespace ge;
using namespace ge::es;
using namespace fusion;
using namespace Conv3DBackpropFusionUtils;

// FilterV2特有的常量
constexpr int64_t CONDICTION_DIVIDE_K = 16 * 32 * 32;
const std::vector<int32_t> TRANSPOSE_PERM_NDHWC = {0, 2, 3, 4, 1};   // NCDHW -> NDHWC
const std::vector<int32_t> TRANSPOSE_PERM_DHWCN = {2, 3, 4, 1, 0};   // NCDHW -> DHWCN

void Conv3DBackpropFilterToV2FusionPass::GetInputIndex(int32_t& inputIdx0, int32_t& inputIdx1, int32_t& outBackpropIdx) const
{
    // FilterV2的输入索引：x(0), filter_size(1), out_backprop(2)
    inputIdx0 = 0;      // x
    inputIdx1 = 1;      // filter_size
    outBackpropIdx = 2; // out_backprop
}

std::vector<int32_t> Conv3DBackpropFilterToV2FusionPass::GetDtypeCheckInputIndices() const
{
    // FilterV2: 检查x（索引0）的dtype，filter_size是INT32/INT64不检查
    return {0};
}

AscendString Conv3DBackpropFilterToV2FusionPass::GetNodeType() const
{
    return CONV3D_BACKPROP_FILTER;
}

bool Conv3DBackpropFilterToV2FusionPass::CheckTransposeNeeded(const GNode& node)
{
    outputOriginFormat = srcOutDesc.GetOriginFormat();
    if (outputOriginFormat == Format::FORMAT_NCDHW) {
        OP_LOGD(GetNodeType().GetString(), "y format is NCDHW, need not insert transpose node.");
        return false;
    }

    isDynamic = srcInSizeDesc.GetShape().GetShapeSize() == -1 || 
                srcDedyDesc.GetShape().GetShapeSize() == -1 ||
                srcOutDesc.GetShape().GetShapeSize() == -1;
    if (isDynamic) {
        OP_LOGD(GetNodeType().GetString(), "all shape must be specify.");
        return false;
    }

    auto yShapeVec = srcOutDesc.GetShape().GetDims();
    if (yShapeVec.size() != CONV3D_DIM_LENGTH) {
        OP_LOGE(GetNodeType().GetString(), "y shape size %zu != %d", yShapeVec.size(), CONV3D_DIM_LENGTH);
        return false;
    }

    int64_t cin = 0, cout = 0, di = 0;
    if (outputOriginFormat == Format::FORMAT_NDHWC) {
        cin = yShapeVec[C_DIM_NDHWC_INDEX];
        cout = yShapeVec[N_DIM_NDHWC_INDEX];
        auto xShapeVec = srcInSizeDesc.GetShape().GetDims();
        if (xShapeVec.size() != CONV3D_DIM_LENGTH) {
            OP_LOGE(GetNodeType().GetString(), "x shape size %zu != %d for NDHWC format", 
                xShapeVec.size(), CONV3D_DIM_LENGTH);
            return false;
        }
        di = xShapeVec[D_DIM_NDHWC_INDEX];
    } else {
        cin = yShapeVec[C_DIM_DHWCN_INDEX];
        cout = yShapeVec[N_DIM_DHWCN_INDEX];
        auto xShapeVec = srcInSizeDesc.GetShape().GetDims();
        if (xShapeVec.size() != CONV3D_DIM_LENGTH) {
            OP_LOGE(GetNodeType().GetString(), "x shape size %zu != %d for DHWCN format", 
                xShapeVec.size(), CONV3D_DIM_LENGTH);
            return false;
        }
        di = xShapeVec[D_DIM_NCDHW_INDEX];
    } 
    
    // 检查di * cin * cout条件
    if (di * cin * cout >= CONDICTION_DIVIDE_K) {
        OP_LOGD(GetNodeType().GetString(), "need satisfy divide K condition.");
        return false;
    }

    OP_LOGD(GetNodeType().GetString(), "Transpose needed");
    return true;
}

bool Conv3DBackpropFilterToV2FusionPass::CreateOutputWithTranspose(
    EsGraphBuilder& builder, 
    const EsTensorHolder& conv3dBackpropFilterV2, 
    GNode* conv3dBackpropFilterV2Node,
    EsTensorHolder& transOutput)
{
    if (conv3dBackpropFilterV2Node == nullptr) {
        OP_LOGE(GetNodeType().GetString(), "conv3dBackpropFilterV2Node is nullptr in CreateOutputWithTranspose");
        return false;
    }
    
    TensorDesc ncdhwDesc;
    ncdhwDesc.SetDataType(srcOutDesc.GetDataType());
    auto yShapeVec = srcOutDesc.GetShape().GetDims();
    std::vector<int64_t> yShapeNcdhw;
    
    if (outputOriginFormat == Format::FORMAT_NDHWC) {
        // NDHWC -> NCDHW: [N, D, H, W, C] -> [N, C, D, H, W]
        yShapeNcdhw = {
            yShapeVec[N_DIM_NDHWC_INDEX], yShapeVec[C_DIM_NDHWC_INDEX], 
            yShapeVec[D_DIM_NDHWC_INDEX], yShapeVec[H_DIM_NDHWC_INDEX], yShapeVec[W_DIM_NDHWC_INDEX]
        };
    } else {
        // DHWCN -> NCDHW: [D, H, W, C, N] -> [N, C, D, H, W]
        yShapeNcdhw = {
            yShapeVec[N_DIM_DHWCN_INDEX], yShapeVec[C_DIM_DHWCN_INDEX], 
            yShapeVec[D_DIM_DHWCN_INDEX], yShapeVec[H_DIM_DHWCN_INDEX], yShapeVec[W_DIM_DHWCN_INDEX]
        };
    } 
    
    ncdhwDesc.SetShape(Shape(yShapeNcdhw));
    ncdhwDesc.SetOriginShape(Shape(yShapeNcdhw));
    ncdhwDesc.SetFormat(Format::FORMAT_NCDHW);
    ncdhwDesc.SetOriginFormat(Format::FORMAT_NCDHW);
    conv3dBackpropFilterV2Node->UpdateOutputDesc(OUTPUT_INDEX, ncdhwDesc);
    
    std::vector<int32_t> transposePerm = TRANSPOSE_PERM_DHWCN;
    if (outputOriginFormat == Format::FORMAT_NDHWC) {
        transposePerm = TRANSPOSE_PERM_NDHWC;  // NCDHW -> NDHWC
    }
    TensorDesc transOutDesc;
    if (!Conv3DBackpropFusionUtilsPass::CreateTransposeNode(
            builder, conv3dBackpropFilterV2, transposePerm, "y_transpose", 
            outputOriginFormat, transOutput, transOutDesc, GetNodeType())) {
        OP_LOGE(GetNodeType().GetString(), "Create y transpose node failed");
        return false;
    }
    
    return true;
}

GraphUniqPtr Conv3DBackpropFilterToV2FusionPass::Replacement(const GNode& convBpFilterNode)
{
    OP_LOGD(GetNodeType().GetString(), "Replacement start");

    // 获取节点属性
    if (!GetNodeAttrs(convBpFilterNode)) {
        OP_LOGE(GetNodeType().GetString(), "GetNodeAttrs failed");
        return nullptr;
    }

    // 判断是否需要Transpose
    bool needTranspose = CheckTransposeNeeded(convBpFilterNode);

    // 创建图构建器和输入
    auto builder = EsGraphBuilder("replacement");
    auto [x, filterSize, outBackprop] = builder.CreateInputs<3>();
    
    // 设置placeholder描述
    Conv3DBackpropFusionUtilsPass::SetPlaceholderDesc(x, 0, srcInSizeDesc);
    Conv3DBackpropFusionUtilsPass::SetPlaceholderDesc(filterSize, 0, srcFltDesc);
    Conv3DBackpropFusionUtilsPass::SetPlaceholderDesc(outBackprop, 0, srcDedyDesc);
    
    // 计算 hf32 标志
    bool hf32 = srcDedyDesc.GetDataType() == DataType::DT_FLOAT && 
                conv3dBpInputAttr.opImplModeEnum == HF32_PRECISION_MODE_INT;
    
    // 构建 Conv3DBackpropFilterV2 节点
    auto conv3dBackpropFilterV2 = Conv3DBackpropFilterV2(
        x, filterSize, outBackprop, conv3dBpInputAttr.strides, conv3dBpInputAttr.pads, 
        conv3dBpInputAttr.dilations, conv3dBpInputAttr.groups,
        conv3dBpInputAttr.dataFormat.c_str(), hf32);

    auto* conv3dBackpropFilterV2Node = conv3dBackpropFilterV2.GetProducer();
    if (conv3dBackpropFilterV2Node == nullptr) {
        OP_LOGE(GetNodeType().GetString(), "Create Conv3DBackpropFilterV2 node failed");
        return nullptr;
    }

    // 设置实现模式和更新描述
    conv3dBackpropFilterV2Node->SetAttr("_op_impl_mode_enum", conv3dBpInputAttr.opImplModeEnum);
    conv3dBackpropFilterV2Node->UpdateInputDesc(0, srcInSizeDesc);
    conv3dBackpropFilterV2Node->UpdateInputDesc(1, srcFltDesc);
    conv3dBackpropFilterV2Node->UpdateInputDesc(2, srcDedyDesc);
    
    EsTensorHolder finalY = conv3dBackpropFilterV2;
    conv3dBackpropFilterV2Node->UpdateOutputDesc(OUTPUT_INDEX, srcOutDesc);
    if (needTranspose) {
        // 需要Transpose：创建输出transpose
        if (!CreateOutputWithTranspose(builder, conv3dBackpropFilterV2, conv3dBackpropFilterV2Node, finalY)) {
            OP_LOGE(GetNodeType().GetString(), "Create y with transpose failed");
            return nullptr;
        }
    } 
    
    return builder.BuildAndReset(std::vector<EsTensorHolder>{finalY});
}

REG_DECOMPOSE_PASS(Conv3DBackpropFilterToV2FusionPass, {Conv3DBackpropFusionUtils::CONV3D_BACKPROP_FILTER})
    .Stage(CustomPassStage::kCompatibleInherited);

} // namespace ops