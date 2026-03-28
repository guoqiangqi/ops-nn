/**
* Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CONV2D_FIXPIPE_TO_EXTENDCONV2D_FUSION_PASS_H
#define CONV2D_FIXPIPE_TO_EXTENDCONV2D_FUSION_PASS_H

#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <vector>

#include "../../conv/common/op_graph/fusion_pass/conv_fusion_base_pass.h"
#include "../../common/graph_fusion/fixpipe/fixpipe_utils.h"
#include "ge/fusion/subgraph_boundary.h"
#include "platform/soc_spec.h"

#ifndef NN_CONV2D_FIXPIPE_TO_EXTENDCONV2D_FUSION_PASS_H
#define NN_CONV2D_FIXPIPE_TO_EXTENDCONV2D_FUSION_PASS_H

namespace ops {
using namespace ge;
using namespace fusion;

namespace conv2d_fixpipe_to_extendconv2d_fusion {
const AscendString ASCEND_REQUANT = "AscendRequant";
const AscendString DUAL_OUTPUT = "dual_output";
const AscendString ENABLE_RELU_0 = "enable_relu0";
const AscendString ENABLE_RELU_1 = "enable_relu1";
const AscendString FUSION_OP_LIST = "fusion_op_list";
const AscendString LEAKY_RELU = "LeakyRelu";
const AscendString RELU = "Relu";
const AscendString RINT = "rint";
const AscendString SCALE_0 = "scale0";
const AscendString SCALE_1 = "scale1";
const AscendString RELU_WEIGHT_0 = "relu_weight0";
const AscendString RELU_WEIGHT_1 = "relu_weight1";

const std::map<std::string, NpuArch> SUPPORT_SOC_LIST = {
    {"Ascend950", NpuArch::DAV_3510},
    {"MC62CM12A", NpuArch::DAV_5102}
};

constexpr int32_t EXTENDCONV2D_QUANT_SCALE_0_INDEX = 4;
constexpr int32_t EXTENDCONV2D_QUANT_SCALE_1_INDEX = 7;
constexpr int32_t EXTENDCONV2D_RELU_WEIGHT_0_INDEX = 5;
constexpr int32_t EXTENDCONV2D_RELU_WEIGHT_1_INDEX = 8;
constexpr int32_t FIXPIPE_INPUT_QUANT_SCALE_0_INDEX = 2;
constexpr int32_t FIXPIPE_INPUT_RELU_WEIGHT_0_INDEX = 3;
constexpr int32_t OUTPUT_0_INDEX = 0;
constexpr int32_t OUTPUT_1_INDEX = 1;
constexpr size_t DUAL_OUTPUTNUM = 2;

// Fmap Filter Output Bias
const std::vector<std::vector<DataType>> CONV_SUPPORT_DTYPES = {
    {DataType::DT_INT8, DataType::DT_INT8, DataType::DT_INT32, DataType::DT_INT32},
    {DataType::DT_FLOAT16, DataType::DT_FLOAT16, DataType::DT_INT32, DataType::DT_FLOAT16},
    {DataType::DT_FLOAT16, DataType::DT_INT8, DataType::DT_INT32, DataType::DT_INT32},
    {DataType::DT_FLOAT16, DataType::DT_FLOAT16, DataType::DT_FLOAT16, DataType::DT_FLOAT16}
};

// Fmap Filter Output
const std::vector<std::vector<Format>> CONV_SUPPORT_FORMATS_DAV_3510 = {
    {FORMAT_NCHW, FORMAT_NCHW, FORMAT_NCHW},
    {FORMAT_NHWC, FORMAT_HWCN, FORMAT_NHWC}
};

// Fmap Filter Output
const std::vector<std::vector<Format>> CONV_SUPPORT_FORMATS_DAV_5102 = {
    {FORMAT_NCHW, FORMAT_FRACTAL_Z, FORMAT_NCHW},
    {FORMAT_NCHW, FORMAT_FRACTAL_Z_C04, FORMAT_NCHW},
    {FORMAT_NHWC, FORMAT_FRACTAL_Z, FORMAT_NHWC},
    {FORMAT_NHWC, FORMAT_FRACTAL_Z_C04, FORMAT_NHWC}
};

// Fmap Filter FixpIn FixpOut
const std::vector<std::vector<DataType>> SUPPORTED_DTYPES_WITH_FIXPIPE_DAV_3510 = {
    {DataType::DT_FLOAT16, DataType::DT_FLOAT16, DataType::DT_FLOAT16, DataType::DT_FLOAT16},
    {DataType::DT_FLOAT16, DataType::DT_FLOAT16, DataType::DT_FLOAT16, DataType::DT_INT8},
    {DataType::DT_INT8, DataType::DT_INT8, DataType::DT_INT32, DataType::DT_FLOAT16},
    {DataType::DT_INT8, DataType::DT_INT8, DataType::DT_INT32, DataType::DT_INT8}
};

// Fmap Filter FixpIn FixpOut
const std::vector<std::vector<DataType>> SUPPORTED_DTYPES_WITH_FIXPIPE_DAV_5102 = {
    {DataType::DT_FLOAT16, DataType::DT_FLOAT16, DataType::DT_FLOAT16, DataType::DT_FLOAT16},
    {DataType::DT_FLOAT16, DataType::DT_FLOAT16, DataType::DT_FLOAT16, DataType::DT_INT8},
    {DataType::DT_INT8, DataType::DT_INT8, DataType::DT_INT32, DataType::DT_FLOAT16},
    {DataType::DT_INT8, DataType::DT_INT8, DataType::DT_INT32, DataType::DT_INT8},
    {DataType::DT_FLOAT16, DataType::DT_INT8, DataType::DT_INT32, DataType::DT_FLOAT16},
    {DataType::DT_FLOAT16, DataType::DT_INT8, DataType::DT_INT32, DataType::DT_INT8}
};

const std::vector<AscendString> SUPPORTED_NODE_TYPES = {
    "Conv2D", "AscendDequant", "AscendRequant", "AscendQuant", "Relu", "LeakyRelu"
};

enum class OutputCase : std::uint8_t {
    SINGLE,
    DUAL_FIXPIPE,
    FIXPIPE_OTHER,
    OTHER_FIXPIPE
};
} // namespace conv2d_fixpipe_to_extendconv2d_fusion

class __attribute__((visibility("default"))) Conv2DFixPipeToExtendConv2DFusionPass : public ConvFusionBasePass {
protected:
    std::unique_ptr<SubgraphBoundary> ConstructBoundary(const GNode &convNode) override;
    bool FixpipeFusionImpl(GraphPtr &graph, GNode &convNode, const CustomPassContext &pass_context) override;
    void InitMember() override;
    bool MeetRequirements(const GNode &convNode) override;
    AscendString GetNodeType() const override;
    std::map<std::string, NpuArch> GetSocSupportList() const override;
    void PrintGraphStructure() const override;
    GraphUniqPtr Replacement(const GNode &convNode) override;

private:
    bool AddScaleReluToBoundAry(std::unique_ptr<SubgraphBoundary> &boundary);
    bool CheckConvFixpipeDtype(const GNodePtr fixpipeNode) const;
    bool CheckDescInfo();
    bool CheckSupportFixpipeCase(const GNodePtr fixpipeNode);
    bool GetFixpipeNodes(const GNode &convNode);
    bool IsReluEnable(const std::vector<AscendString> &fixpipeFusionOp, const AscendString &opType = "default") const;
    bool IsScaleEnable(const std::vector<AscendString> &fixpipeFusionOp) const;
    void SelectFixpipePassByWhiteList(std::vector<FixPipePassInfo> &matchLists) const;
    bool UpdateExtendConv2DDesc(GNode *extendConv2D) const;
    bool UpdateScaleReluDesc(GNode *extendConv2D, const int32_t getIndex, const int32_t updateIndex,
        const AscendString &name) const;

    std::vector<std::vector<AscendString>> fixpipeFusionOps = {};
    std::vector<GNodePtr> fixpipeNodes = {};
    std::vector<std::pair<GNodePtr, int32_t>> otherNodes = {};

    conv2d_fixpipe_to_extendconv2d_fusion::OutputCase outputCase =
        conv2d_fixpipe_to_extendconv2d_fusion::OutputCase::SINGLE;

    bool hasScale0 = false;
    bool hasScale1 = false;
    bool hasRelu0 = false;
    bool hasRelu1 = false;
    int64_t graphIndex = conv_fusion_utils_pass::REQUIRED_INPUT_NUMS;
};

} //namespace ops
#endif // NN_CONV2D_FIXPIPE_TO_EXTENDCONV2D_FUSION_PASS_H