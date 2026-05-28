/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CONV3D_BACKPROP_FILTER_TO_V2_FUSION_PASS_H
#define CONV3D_BACKPROP_FILTER_TO_V2_FUSION_PASS_H

#include <map>
#include <memory>
#include <vector>
#include <string>
#include <set>

#include "ge/fusion/pass/decompose_pass.h"
#include "ge/es_tensor_holder.h"
#include "ge/es_graph_builder.h"
#include "platform/platform_info.h"
#include "platform/soc_spec.h"

namespace ops {
namespace Conv3DBackpropFilterToV2 {

using ge::AscendString;
using ge::DataType;
using ge::Format;
using ge::GNode;
using ge::Shape;
using ge::TensorDesc;

const std::map<std::string, NpuArch> SUPPORT_SOC_LIST = {
    {"Ascend950", NpuArch::DAV_3510}, {"MC62CM12A", NpuArch::DAV_3510}};

const std::set<DataType> SUPPORTED_DTYPES = {DataType::DT_BF16, DataType::DT_FLOAT16, DataType::DT_FLOAT};

constexpr int32_t X_INDEX = 0;
constexpr int32_t FILTER_SIZE_INDEX = 1;
constexpr int32_t OUT_BACKPROP_INDEX = 2;
constexpr int32_t OUTPUT_INDEX = 0;

constexpr int32_t CONV3D_DIM_LENGTH = 5;

constexpr int64_t D_DIM_NCDHW_INDEX = 2;
constexpr int64_t C_DIM_NCDHW_INDEX = 1;

constexpr int64_t N_DIM_NDHWC_INDEX = 0;
constexpr int64_t D_DIM_NDHWC_INDEX = 1;
constexpr int64_t H_DIM_NDHWC_INDEX = 2;
constexpr int64_t W_DIM_NDHWC_INDEX = 3;
constexpr int64_t C_DIM_NDHWC_INDEX = 4;

constexpr int64_t D_DIM_DHWCN_INDEX = 0;
constexpr int64_t H_DIM_DHWCN_INDEX = 1;
constexpr int64_t W_DIM_DHWCN_INDEX = 2;
constexpr int64_t C_DIM_DHWCN_INDEX = 3;
constexpr int64_t N_DIM_DHWCN_INDEX = 4;

constexpr int64_t HF32_PRECISION_MODE_INT = 0x40;
constexpr int64_t CONDICTION_DIVIDE_K = 16 * 32 * 32;

const std::vector<int32_t> TRANSPOSE_PERM_NDHWC = {0, 2, 3, 4, 1};
const std::vector<int32_t> TRANSPOSE_PERM_DHWCN = {2, 3, 4, 1, 0};

const AscendString CONV3D_BACKPROP_FILTER = "Conv3DBackpropFilter";

inline std::string DtypeToShortString(DataType dtype)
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

} // namespace Conv3DBackpropFilterToV2

class __attribute__((visibility("default"))) Conv3DBackpropFilterToV2FusionPass : public ge::fusion::DecomposePass {
public:
    explicit Conv3DBackpropFilterToV2FusionPass(const std::vector<ge::AscendString>& opTypes) : DecomposePass(opTypes)
    {}

protected:
    bool MeetRequirements(const ge::GNode& convBpFilterNode) override;
    ge::fusion::GraphUniqPtr Replacement(const ge::GNode& convBpFilterNode) override;

private:
    void InitMember();
    bool CheckSocAndIntrinsic();
    bool CheckDtypeAndSaveDescs(const ge::GNode& node);
    bool CheckTransposeNeeded(const ge::GNode& node);

    bool GetNodeAttrs(
        const ge::GNode& node, std::vector<int64_t>& strides, std::vector<int64_t>& pads,
        std::vector<int64_t>& dilations, int64_t& groups, std::string& dataFormat, int64_t& opImplModeEnum);

    bool CreateTransposeNode(
        ge::es::EsGraphBuilder& builder, const ge::es::EsTensorHolder& input, const std::vector<int32_t>& perm,
        const std::string& name, ge::Format format, ge::es::EsTensorHolder& output, ge::TensorDesc& outDesc);

    bool CreateOutputWithTranspose(
        ge::es::EsGraphBuilder& builder, const ge::es::EsTensorHolder& conv3dBackpropFilterV2Tensor,
        ge::GNode* conv3dBackpropFilterV2Node, ge::es::EsTensorHolder& transposedOutputTensor);

    ge::TensorDesc srcInputDesc;
    ge::TensorDesc srcFilterSizeDesc;
    ge::TensorDesc srcGradInputDesc;
    ge::TensorDesc srcGradFilterDesc;

    bool isDynamic = false;
    NpuArch npuArch = NpuArch::DAV_RESV;
    ge::Format outputOriginFormat = ge::Format::FORMAT_NCDHW;
};

} // namespace ops

#endif // CONV3D_BACKPROP_FILTER_TO_V2_FUSION_PASS_H