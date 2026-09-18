/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv2d_transpose_fixpipe_fusion_pass.h
 * \brief conv2dtranspose to extendconvtranspose fusion pass
 * (conv2dtranspose -> postcube ===> extendConvTranspose, 2D input expand to 3D, 3D output squeeze to 2D)
 */
#ifndef CONV2D_TRANSPOSE_FIXPIPE_FUSION_PASS_H
#define CONV2D_TRANSPOSE_FIXPIPE_FUSION_PASS_H

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "../../conv/common/op_graph/fusion_pass/conv_backprop_fusion_base_pass.h"
#include "cube_utils/cube_utils.h"
#include "ge/fusion/subgraph_boundary.h"

namespace ops {
namespace Conv2DTransposeFixpipeFusion {

const std::string FUSION_NAME = "Conv2DTransposeFixpipeFusionPass";
const ge::AscendString CONV2D_TRANSPOSE = "Conv2DTranspose";
const ge::AscendString POST_CUBE_OP = "FixPipe";
const ge::AscendString FUSION_OP_LIST = "fusion_op_list";
const ge::AscendString kAscendDequantOp = "AscendDequant";
const ge::AscendString kAscendRequantOp = "AscendRequant";
const ge::AscendString kAscendQuantOp = "AscendQuant";
const ge::AscendString kReluOp = "Relu";
const ge::AscendString SET_M1_DEQUANT_OP = "SetM1Dequant";

// postcube fusion node white list, head node type included
const std::vector<ge::AscendString> SUPPORTED_NODE_TYPES = {CONV2D_TRANSPOSE, kAscendDequantOp, kAscendRequantOp,
                                                            kAscendQuantOp, kReluOp};

// ExtendConvTranspose only supports int8 x/filter and float16/int8 y, non-quantized Conv2DTranspose is
// converted to Conv3DTranspose by Conv2DTransposeToV2FusionPass
constexpr ge::DataType SUPPORT_X_FILTER_DTYPE = ge::DT_INT8;
const std::vector<ge::DataType> SUPPORT_OUTPUT_DTYPES = {ge::DT_FLOAT16, ge::DT_INT8};

// only NCHW input expands to NCDHW consistently, NHWC and the other formats are not supported
constexpr ge::Format SUPPORT_FORMAT_2D = ge::FORMAT_NCHW;
const std::string SUPPORT_DATA_FORMAT = "NCHW";

// Conv2DTranspose input index: input_size(0), x(1), filter(2), bias(3), offset_w(4)
constexpr int32_t INPUT_SIZE_INDEX = 0;
constexpr int32_t X_INDEX = 1;
constexpr int32_t FILTER_INDEX = 2;
constexpr int32_t BIAS_INDEX = 3;
// ExtendConvTranspose input index: input_size(0), x(1), filter(2), bias(3), scale(4)
constexpr int32_t SCALE_INDEX = 4;
constexpr size_t CONV2D_TRANSPOSE_INPUT_NUM = 3;
// PostCube(FixPipe) input index: quant_scale_0 is at index 2
constexpr int32_t POST_CUBE_INPUT_QUANT_SCALE_0_INDEX = 2;
// SetM1Dequant input "x1" is at index 0
constexpr int32_t SET_M1_INPUT_INDEX = 0;
constexpr int32_t DUAL_OUTPUT_NUM = 2;
// 3D attr length after expanding the 2D attrs: strides/dilations/output_padding are 5, pads are 6
constexpr size_t PADS_3D_SIZE = 6;
constexpr int64_t DEFAULT_FUSION_MODE = 0;
constexpr int64_t RELU_FUSION_MODE = 1;
constexpr int64_t DEFAULT_Y_QUANT_MODE = 0;

// postcube fusion result: kSkipNode means the graph has already been changed by PostCubeUtils,
// the conv2dtranspose to extendconvtranspose conversion must be skipped to keep the graph consistent
enum class PostCubeFusionResult : std::uint8_t { kNoPostCube, kFused, kSkipNode };
} // namespace Conv2DTransposeFixpipeFusion

class __attribute__((visibility("default"))) Conv2DTransposeFixpipeFusionPass : public ConvBackpropFusionBasePass {
public:
    explicit Conv2DTransposeFixpipeFusionPass(const std::vector<ge::AscendString>& opTypes)
        : ConvBackpropFusionBasePass(opTypes)
    {}

    ge::Status Run(ge::GraphPtr& graph, ge::CustomPassContext& passContext) override;

protected:
    void InitMember() override;
    bool MeetRequirements(const ge::GNode& convTransposeNode) override;
    bool GetNodeDesc(const ge::GNode& node) override;
    bool GetNodeAttrs(const ge::GNode& node) override;
    ge::AscendString GetNodeType() const override;
    ge::fusion::GraphUniqPtr Replacement(const ge::GNode& convTransposeNode) override;

private:
    // refresh the current node name used by the invalid input reports
    void UpdateNodeName(const ge::GNode& node);

    // check x/filter dtype and x/filter/y format before any graph change, unsupported case is skipped
    bool CheckNodeSupport(const ge::GNode& convTransposeNode) const;
    // check the final output desc, which comes from postcube output when postcube fusion success
    bool CheckOutputDesc() const;

    // postcube fusion: create PostCube node for the post nodes of conv2dtranspose
    Conv2DTransposeFixpipeFusion::PostCubeFusionResult PostCubeFusionImpl(ge::GraphPtr& graph,
                                                                          const ge::GNode& convTransposeNode,
                                                                          ge::CustomPassContext& passContext);
    void SelectPostCubePassByWhiteList(std::vector<ops::PostCubePassInfo>& matchLists) const;
    Conv2DTransposeFixpipeFusion::PostCubeFusionResult GetPostCubeNodes(const ge::GNode& convTransposeNode);
    bool ReadAndCheckPostCubeFusionOps();
    bool HasScaleNode() const;
    bool HasReluNode() const;

    // trace SetM1Dequant node which produces postcube quant_scale_0 (dequant param -> M1 scale),
    // nullptr if quant_scale_0 is not produced by SetM1Dequant
    ge::GNodePtr GetScaleSetM1Node() const;

    // resolve the requant offset for the rebuilt SetM1Dequant from the offset attr of the
    // original SetM1Dequant node; return false to skip the node when the requant scenario needs
    // an offset but the original node does not carry one, guessing a zero point would silently
    // corrupt the int8 output
    bool ResolveRequantOffset();

    // replacement graph input index of scale, must be consistent with the boundary index and
    // keep continuous from 0 when the optional bias input is absent
    int64_t GetScaleGraphInputIndex() const;

    // subgraph boundary: conv2dtranspose(+postcube) inputs/outputs to replacement inputs/outputs
    std::unique_ptr<ge::fusion::SubgraphBoundary> ConstructBoundary(const ge::GNode& convTransposeNode);

    // update input/output tensor desc of ExtendConvTranspose node
    bool UpdateExtendConvTransposeDesc(ge::GNode& extendConvTransposeNode, const ge::TensorDesc& unsqueezeXOutDesc,
                                       const ge::TensorDesc& unsqueezeFilterOutDesc,
                                       const ge::TensorDesc& output3DDesc);

    ge::GNodePtr postCubeNode = nullptr;
    std::vector<ge::AscendString> postCubeFusionOps = {};
    ge::GraphPtr runGraph = nullptr;

    bool hasPostCube = false;
    bool hasScale = false;
    bool hasBias = false;

    // requant offset resolved from the original SetM1Dequant node for the rebuilt one
    // (resolved by ResolveRequantOffset before the replacement changes the graph)
    float requantOffset = 0.0f;

    ge::TensorDesc biasDesc;
    std::vector<int64_t> outputPadding = {};
    int64_t offsetX = 0;
    int64_t fusionMode = Conv2DTransposeFixpipeFusion::DEFAULT_FUSION_MODE;
    // current matched node name, used as the entity name of the invalid input reports
    std::string nodeNameStr = Conv2DTransposeFixpipeFusion::FUSION_NAME;
};

} // namespace ops

#endif // CONV2D_TRANSPOSE_FIXPIPE_FUSION_PASS_H
