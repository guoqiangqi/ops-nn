/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CONV2D_TO_CONV2DV2_FUSION_PASS_H
#define CONV2D_TO_CONV2DV2_FUSION_PASS_H

#include <map>
#include <memory>
#include <set>
#include <vector>

#include "../../conv/common/op_graph/fusion_pass/conv_fusion_base_pass.h"
#include "ge/fusion/graph_fuse_inspector_utils.h"
#include "platform/soc_spec.h"

namespace Ops {
namespace NN {
namespace Conv {
namespace Conv2dToConv2dV2Fusion {
const std::string FUSION_NAME = "Conv2dToConv2dV2FusionPass";

const std::map<std::string, NpuArch> SUPPORT_SOC_LIST = {{"Ascend950", NpuArch::DAV_3510}};

const ge::AscendString FIXED_SHIFT_VALUE = "fixed_shift_value";
constexpr int64_t FIXED_SHIFT_VALUE_DEFAULT_A16W16 = 42;
constexpr int64_t FIXED_SHIFT_VALUE_DEFAULT_A16W8 = 13;

// Fmap Filter Output Bias
const std::vector<std::vector<ge::DataType>> CONV_SUPPORT_DTYPES_DAV_3510 = {
    {ge::DataType::DT_FLOAT, ge::DataType::DT_FLOAT, ge::DataType::DT_FLOAT, ge::DataType::DT_FLOAT},
    {ge::DataType::DT_BF16, ge::DataType::DT_BF16, ge::DataType::DT_BF16, ge::DataType::DT_BF16},
    {ge::DataType::DT_FLOAT16, ge::DataType::DT_FLOAT16, ge::DataType::DT_FLOAT16, ge::DataType::DT_FLOAT16},
    {ge::DataType::DT_HIFLOAT8, ge::DataType::DT_HIFLOAT8, ge::DataType::DT_HIFLOAT8, ge::DataType::DT_FLOAT}};

// Fmap Filter Output Bias
const std::vector<std::vector<ge::DataType>> CONV_SUPPORT_DTYPES_FUSE = {
    {ge::DataType::DT_FLOAT16, ge::DataType::DT_FLOAT16, ge::DataType::DT_FLOAT16, ge::DataType::DT_FLOAT16},
    {ge::DataType::DT_INT8, ge::DataType::DT_INT8, ge::DataType::DT_INT32, ge::DataType::DT_INT32}};

const std::map<std::string, std::vector<std::vector<ge::DataType>>> CONV_SUPPORT_DTYPES_MAP = {
    {ConvFusionUtils::NPU_ARCH_KEY_3510, CONV_SUPPORT_DTYPES_DAV_3510},
    {ConvFusionUtils::NPU_ARCH_KEY_FUSE, CONV_SUPPORT_DTYPES_FUSE}};
} // namespace Conv2dToConv2dV2Fusion

class __attribute__((visibility("default"))) Conv2dToConv2dV2FusionPass : public ConvFusionBasePass {
protected:
    void InitMember() override;
    bool MeetRequirements(const ge::GNode& convNode) override;
    std::set<ge::AscendString> GetNodeTypes() const override;
    void PrintGraphStructure() const override;
    bool ConvFusionReplaceImpl(ge::GraphPtr& graph, ge::GNode& convNode, ge::CustomPassContext& passContext) override;

private:
    bool AdjustLayout(const ge::GraphPtr& graph, ge::GNode& fusedNode);
    bool CheckTransposeValid(const ge::GNode& transposeNode, bool isPreFusion = false);
    bool RemoveTransposeNode(const ge::GraphPtr& graph, ge::GNode& transposeNode);
    bool AdjustConvInputLayout(const ge::GraphPtr& graph, ge::GNode& convNode);
    std::vector<int64_t> ReorderNchwToNhwc(const std::vector<int64_t>& attr);
    std::vector<int64_t> ReorderNhwcToNchw(const std::vector<int64_t>& attr);
    bool CreateConv2DV2Node(const ge::GraphPtr& graph, const ge::GNode& convNode, ge::GNode& newConv2dV2Node);
    bool RelinkConvEdges(const ge::GraphPtr& graph, ge::GNode& convNode, ge::GNode& newConv2dV2Node);
};

} // namespace Conv
} // namespace NN
} // namespace Ops
#endif // CONV2D_TO_CONV2DV2_FUSION_PASS_H
