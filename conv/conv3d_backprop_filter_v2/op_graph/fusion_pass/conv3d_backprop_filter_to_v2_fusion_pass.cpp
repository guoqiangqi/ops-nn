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
using namespace Conv3DBackpropFilterToV2;
using namespace Conv3DBackpropFusionUtils;

bool Conv3DBackpropFilterToV2FusionPass::SaveDescsAndCheckDtype(const GNode& node)
{
    if (node.GetInputDesc(X_INDEX, descInfo_.input0Desc) != GRAPH_SUCCESS ||
        node.GetInputDesc(FILTER_SIZE_INDEX, descInfo_.input1Desc) != GRAPH_SUCCESS ||
        node.GetInputDesc(OUT_BACKPROP_INDEX, descInfo_.outBackpropDesc) != GRAPH_SUCCESS ||
        node.GetOutputDesc(OUTPUT_INDEX, descInfo_.outputDesc) != GRAPH_SUCCESS) {
        return false;
    }
    if (!Conv3DBackpropFusionUtilsPass::IsSupportedDtype(descInfo_.input0Desc.GetDataType()) ||
        !Conv3DBackpropFusionUtilsPass::IsSupportedDtype(descInfo_.outBackpropDesc.GetDataType()) ||
        !Conv3DBackpropFusionUtilsPass::IsSupportedDtype(descInfo_.outputDesc.GetDataType())) {
        return false;
    }
    return true;
}

AscendString Conv3DBackpropFilterToV2FusionPass::GetNodeType() const
{
    return CONV3D_BACKPROP_FILTER;
}

bool Conv3DBackpropFilterToV2FusionPass::CheckTransposeNeeded(const GNode& node)
{
    originFormat_ = descInfo_.outputDesc.GetOriginFormat();
    if (originFormat_ == Format::FORMAT_NCDHW) {
        OP_LOGD(GetNodeType().GetString(), "outputFormat is ncdhw, need not insert transpose node.");
        return false;
    }

    // Check dynamic shape
    isDynamic_ = descInfo_.input0Desc.GetShape().GetShapeSize() == -1 || descInfo_.outBackpropDesc.GetShape().GetShapeSize() == -1 ||
                descInfo_.outputDesc.GetShape().GetShapeSize() == -1;
    if (isDynamic_) {
        OP_LOGD(GetNodeType().GetString(), "all shape must be specify.");
        return false;
    }

    auto outputShapeVec = descInfo_.outputDesc.GetShape().GetDims();
    if (outputShapeVec.size() != CONV3D_DIM_LENGTH) {
        return false;
    }

    // Calculate divide K condition
    int64_t cin = 0;
    int64_t cout = 0;
    int64_t di = 0;

    if (originFormat_ == Format::FORMAT_NDHWC) {
        cin = outputShapeVec[C_DIM_NDHWC_INDEX];
        cout = outputShapeVec[N_DIM_NDHWC_INDEX];
        auto inputShapeVec = descInfo_.input0Desc.GetShape().GetDims();
        if (inputShapeVec.size() != CONV3D_DIM_LENGTH) {
            return false;
        }
        di = inputShapeVec[D_DIM_NDHWC_INDEX];
    } else {
        // DHWCN format
        cin = outputShapeVec[C_DIM_DHWCN_INDEX];
        cout = outputShapeVec[N_DIM_DHWCN_INDEX];
        auto inputShapeVec = descInfo_.input0Desc.GetShape().GetDims();
        if (inputShapeVec.size() != CONV3D_DIM_LENGTH) {
            return false;
        }
        di = inputShapeVec[D_DIM_NCDHW_INDEX];
    }

    if (di * cin * cout >= CONDICTION_DIVIDE_K) {
        OP_LOGD(GetNodeType().GetString(), "need satisfy divide K.");
        return false;
    }

    OP_LOGD(GetNodeType().GetString(), "Transpose needed");
    return true;
}

GraphUniqPtr Conv3DBackpropFilterToV2FusionPass::Replacement(const GNode& convBpFilterNode)
{
    OP_LOGD(GetNodeType().GetString(), "Replacement start");
    if (!GetNodeAttrs(convBpFilterNode)) {
        return nullptr;
    }

    // Create input placeholders
    auto builder = EsGraphBuilder("replacement");
    auto [x, filterSize, outBackprop] = builder.CreateInputs<3>();

    // Create Conv3DBackpropFilterV2
    bool hf32 = descInfo_.outBackpropDesc.GetDataType() == DataType::DT_FLOAT && baseAttrs_.opImplModeEnum == HF32_PRECISION_MODE_INT;
    auto conv = Conv3DBackpropFilterV2(x, filterSize, outBackprop,
        baseAttrs_.strides, baseAttrs_.pads, baseAttrs_.dilations, baseAttrs_.groups, baseAttrs_.dataFormat.c_str(), hf32);
    auto* convNode = conv.GetProducer();
    if (convNode == nullptr) {
        OP_LOGE(GetNodeType().GetString(), "Create Conv3DBackpropFilterV2 node failed");
        return nullptr;
    }
    convNode->SetAttr("_op_impl_mode_enum", baseAttrs_.opImplModeEnum);
    convNode->UpdateInputDesc(X_INDEX, descInfo_.input0Desc);
    convNode->UpdateInputDesc(FILTER_SIZE_INDEX, descInfo_.input1Desc);
    convNode->UpdateInputDesc(OUT_BACKPROP_INDEX, descInfo_.outBackpropDesc);
    EsTensorHolder finalOut = conv;
    if (CheckTransposeNeeded(convBpFilterNode)) {
        // Update output descriptor for transpose
        TensorDesc ncdhwDesc;
        ncdhwDesc.SetDataType(descInfo_.outputDesc.GetDataType());
        auto outputShapeVec = descInfo_.outputDesc.GetShape().GetDims();
        std::vector<int64_t> gradOutputShapeSize;
        if (originFormat_ == Format::FORMAT_NDHWC) {
            gradOutputShapeSize = {
                outputShapeVec[N_DIM_NDHWC_INDEX], outputShapeVec[C_DIM_NDHWC_INDEX], outputShapeVec[D_DIM_NDHWC_INDEX],
                outputShapeVec[H_DIM_NDHWC_INDEX], outputShapeVec[W_DIM_NDHWC_INDEX]};
        } else {
            // DHWCN format
            gradOutputShapeSize = {
                outputShapeVec[N_DIM_DHWCN_INDEX], outputShapeVec[C_DIM_DHWCN_INDEX], outputShapeVec[D_DIM_DHWCN_INDEX],
                outputShapeVec[H_DIM_DHWCN_INDEX], outputShapeVec[W_DIM_DHWCN_INDEX]};
        }
        ncdhwDesc.SetShape(Shape(gradOutputShapeSize));
        ncdhwDesc.SetOriginShape(Shape(gradOutputShapeSize));
        ncdhwDesc.SetFormat(Format::FORMAT_NCDHW);
        ncdhwDesc.SetOriginFormat(Format::FORMAT_NCDHW);
        convNode->UpdateOutputDesc(OUTPUT_INDEX, ncdhwDesc);

        // Add transpose node
        std::vector<int32_t> transposePerm = (originFormat_ == Format::FORMAT_NDHWC) ? TRANSPOSE_PERM_NDHWC : TRANSPOSE_PERM_DHWCN;
        Format transposeFormat = (originFormat_ == Format::FORMAT_NDHWC) ? Format::FORMAT_NDHWC : Format::FORMAT_DHWCN;
        finalOut = CreateTransposeNode(builder, conv, transposePerm, "output_transpose", transposeFormat);
    } else {
        convNode->UpdateOutputDesc(OUTPUT_INDEX, descInfo_.outputDesc);
    }

    return builder.BuildAndReset({finalOut});
}

REG_DECOMPOSE_PASS(Conv3DBackpropFilterToV2FusionPass, {Conv3DBackpropFilterToV2::CONV3D_BACKPROP_FILTER})
    .Stage(CustomPassStage::kCompatibleInherited);

} // namespace ops