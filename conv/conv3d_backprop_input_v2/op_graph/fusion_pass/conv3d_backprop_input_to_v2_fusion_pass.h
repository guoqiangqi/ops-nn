/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CONV3D_BACKPROP_INPUT_TO_V2_FUSION_PASS_H
#define CONV3D_BACKPROP_INPUT_TO_V2_FUSION_PASS_H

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
namespace Conv3DBackpropInputToV2 {

using ge::AscendString;
using ge::DataType;
using ge::Format;
using ge::GNode;
using ge::Shape;
using ge::TensorDesc;

const std::map<std::string, NpuArch> SUPPORT_SOC_LIST = {
    {"Ascend950", NpuArch::DAV_3510},
    {"MC62CM12A", NpuArch::DAV_3510}
};

const std::set<std::string> SUPPORTED_DTYPE_KEYS = {
    "BF16_BF16_BF16",
    "FP16_FP16_FP16",
    "FP32_FP32_FP32"
};

constexpr int32_t INPUT_SIZE_INDEX = 0;
constexpr int32_t FILTER_INDEX = 1;
constexpr int32_t OUT_BACKPROP_INDEX = 2;
constexpr int32_t OUTPUT_INDEX = 0;

constexpr int32_t CONV3D_DIM_LENGTH = 5;

constexpr int64_t N_DIM_NDHWC_INDEX = 0;
constexpr int64_t H_DIM_NDHWC_INDEX = 2;
constexpr int64_t W_DIM_NDHWC_INDEX = 3;

constexpr int64_t HF32_PRECISION_MODE_INT = 0x40;

const std::vector<int32_t> FILTER_TRANSPOSE_PERM = {4, 3, 0, 1, 2};
const std::vector<int32_t> DEDY_TRANSPOSE_PERM = {0, 4, 1, 2, 3};
const std::vector<int32_t> OUTPUT_TRANSPOSE_PERM = {0, 2, 3, 4, 1};

const std::vector<std::vector<int64_t>> OUTPUT_SHAPE_WHITELIST = {
    {256, 1, 8, 8, 512},   {256, 1, 32, 32, 128}, {256, 1, 8, 8, 1024},  {256, 1, 16, 16, 256},
    {256, 1, 64, 64, 64},  {256, 1, 32, 32, 256}, {256, 1, 64, 64, 128}, {256, 1, 128, 128, 3},
    {256, 1, 16, 16, 512}, {64, 1, 32, 32, 128},  {64, 1, 64, 64, 32}};

const std::vector<std::vector<int64_t>> FILTER_SHAPE_WHITELIST = {
    {1, 4, 4, 512, 1037}, {1, 4, 4, 128, 269}, {1, 4, 4, 1024, 1037}, {1, 4, 4, 256, 525},
    {1, 4, 4, 64, 141},   {1, 4, 4, 256, 781}, {1, 4, 4, 128, 397},   {1, 4, 4, 3, 205},
    {1, 4, 4, 512, 1549}, {1, 5, 5, 128, 256}, {1, 5, 5, 32, 128}};

const std::vector<std::vector<int64_t>> DEDY_SHAPE_WHITELIST = {
    {256, 1, 4, 4, 1037},  {256, 1, 16, 16, 269}, {256, 1, 4, 4, 1037},  {256, 1, 8, 8, 525},
    {256, 1, 32, 32, 141}, {256, 1, 16, 16, 781}, {256, 1, 32, 32, 397}, {256, 1, 64, 64, 205},
    {256, 1, 8, 8, 1549},  {64, 1, 16, 16, 256},  {64, 1, 32, 32, 128}};

const AscendString CONV3D_BACKPROP_INPUT = "Conv3DBackpropInput";

inline std::string DtypeToShortString(DataType dtype) {
    switch (dtype) {
        case DataType::DT_BF16: return "BF16";
        case DataType::DT_FLOAT16: return "FP16";
        case DataType::DT_FLOAT: return "FP32";
        default: return "UNKNOWN";
    }
}

} // namespace Conv3DBackpropInputToV2

class __attribute__((visibility("default"))) Conv3DBackpropInputToV2FusionPass : public ge::fusion::DecomposePass {
public:
    explicit Conv3DBackpropInputToV2FusionPass(const std::vector<ge::AscendString>& opTypes) : DecomposePass(opTypes) {}

protected:
    bool MeetRequirements(const ge::GNode& convBpInputNode) override;
    ge::fusion::GraphUniqPtr Replacement(const ge::GNode& convBpInputNode) override;

private:
    void InitMember();
    bool CheckSocAndIntrinsic();
    bool CheckDtypeAndSaveDescs(const ge::GNode& node);
    bool CheckInputFormatAndAttrs(const ge::GNode& node, ge::TensorDesc& filterDesc);
    bool CheckTransposeNeeded(const ge::GNode& node);
    bool CheckShapeWhitelist(
        const std::vector<int64_t>& outputShape,
        const std::vector<int64_t>& filterShape,
        const std::vector<int64_t>& dedyShape);

    bool GetNodeAttrs(
        const ge::GNode& node,
        std::vector<int64_t>& strides,
        std::vector<int64_t>& pads,
        std::vector<int64_t>& dilations,
        int64_t& groups,
        std::string& dataFormat,
        int64_t& opImplModeEnum);

    ge::es::EsTensorHolder CreateTransposeNode(
        ge::es::EsGraphBuilder& builder,
        const ge::es::EsTensorHolder& input,
        const std::vector<int32_t>& perm,
        const std::string& nodeName);

    ge::es::EsTensorHolder CreateConvNode(
        ge::es::EsGraphBuilder& builder,
        const ge::es::EsTensorHolder& inputSize,
        const ge::es::EsTensorHolder& filter,
        const ge::es::EsTensorHolder& dedy,
        const std::vector<int64_t>& strides,
        const std::vector<int64_t>& pads,
        const std::vector<int64_t>& dilations,
        int64_t groups,
        const std::string& format,
        bool hf32);

    ge::es::EsTensorHolder CreateOutputWithTranspose(
        ge::es::EsGraphBuilder& builder,
        const ge::es::EsTensorHolder& conv,
        ge::GNode* convNode);

    ge::TensorDesc inputSizeDescD;
    ge::TensorDesc filterDescD;
    ge::TensorDesc outBackpropDescD;
    ge::TensorDesc outputDescD;

    bool isDynamic = false;
    NpuArch npuArch = NpuArch::DAV_RESV;
};

} // namespace ops

#endif // CONV3D_BACKPROP_INPUT_TO_V2_FUSION_PASS_H