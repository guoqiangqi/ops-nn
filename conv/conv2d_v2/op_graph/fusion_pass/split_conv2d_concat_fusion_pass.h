/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use it in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SPLIT_CONV2D_CONCAT_FUSION_PASS_H
#define SPLIT_CONV2D_CONCAT_FUSION_PASS_H

#include <set>
#include <vector>

#include "../../conv/common/op_graph/fusion_pass/conv_fusion_base_pass.h"
#include "ge/fusion/subgraph_boundary.h"
#include "graph/gnode.h"
#include "platform/soc_spec.h"

namespace Ops {
namespace NN {
namespace Conv {
namespace SplitConv2dConcatFusion {

const ge::AscendString SPLIT = "Split";
const ge::AscendString SPLIT_V = "SplitV";
const ge::AscendString CONCAT = "Concat";
const ge::AscendString CONCAT_V2 = "ConcatV2";
const ge::AscendString CONST = "Const";
const ge::AscendString CONV2D_TYPE = "Conv2D";

const std::set<ge::AscendString> NEW_CCAT_IN = {
    "Const", "Constant", "QuantBiasOptimization", "QuantWeightRollBack", "QuantBiasRollBack", "AscendWeightQuant"};

const std::set<ge::DataType> DATA_TYPE_IN = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_INT32};

const std::string FUSION_NAME = "SplitConv2dConcatFusionPass";

constexpr int32_t NHWC_C_POSITION = 3;
constexpr size_t CONCAT_SHAPE_SIZE = 4;
constexpr int32_t SPLIT_DATA_INPUT_IDX = 1;
constexpr int32_t SPLITV_DATA_INPUT_IDX = 0;
constexpr int32_t SPLIT_DIM_INPUT_IDX = 0;
constexpr int32_t SPLITV_DIM_INPUT_IDX = 2;
constexpr int32_t SPLITV_SIZE_SPLITS_INPUT_IDX = 1;

constexpr int32_t FORMAT_HWCN_N_POS = 3;
constexpr int32_t FORMAT_NCHW_N_POS = 0;
constexpr int32_t BIAS_AXIS = 0;
} // namespace SplitConv2dConcatFusion

class __attribute__((visibility("default"))) SplitConv2dConcatFusionPass : public ConvFusionBasePass {
protected:
    void InitMember() override;
    bool MeetRequirements(const ge::GNode& splitNode) override;
    std::set<ge::AscendString> GetNodeTypes() const override;
    void PrintGraphStructure() const override;
    ge::Status ConvFusionPreImpl(ge::GraphPtr& graph, ge::GNode& splitNode,
                                 const ge::CustomPassContext& pass_context) override;
    bool ConvFusionReplaceImpl(ge::GraphPtr& graph, const ge::GNode& splitNode,
                               ge::CustomPassContext& passContext) override;
    std::unique_ptr<ge::fusion::SubgraphBoundary> ConstructBoundary(const ge::GNode& splitNode) override;
    ge::fusion::GraphUniqPtr Replacement(const ge::GNode& splitNode) override;

private:
    bool AnalyzeMidLayer(const ge::GNode& splitNode);
    bool VerifySptCcatAxis(const ge::GNode& splitNode);
    int32_t GetSplitDataInputIdx() const;
    int32_t GetSplitDimInputIdx() const;
    int32_t GetConcatDimInputIdx() const;
    int32_t GetWeightAxisPos(ge::Format weightFormat) const;
    bool GetAxisValue(const ge::GNode& constNode, int32_t& axisVal) const;

    ge::GNodePtr splitNode_ = nullptr;
    ge::GNodePtr concatNode_ = nullptr;
    std::vector<ge::GNode> convNodes_ = {};
    int64_t groups_ = 0;
    int32_t splitAxis_ = 0;
    bool isSplitV_ = false;
    bool isConcatV2_ = false;
    bool hasBias_ = false;
    int32_t weightAxisPos_ = 0;
    ge::TensorDesc fmapDesc_ = {};
    ge::TensorDesc outputDesc_ = {};
};

} // namespace Conv
} // namespace NN
} // namespace Ops
#endif // SPLIT_CONV2D_CONCAT_FUSION_PASS_H
