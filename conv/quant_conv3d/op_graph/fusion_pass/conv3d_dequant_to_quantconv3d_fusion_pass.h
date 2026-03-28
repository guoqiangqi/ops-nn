/**
* Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CONV3D_DEQUANT_TO_QUANTCONV3D_FUSION_PASS_H
#define CONV3D_DEQUANT_TO_QUANTCONV3D_FUSION_PASS_H

#include <map>
#include <memory>
#include <set>
#include <vector>

#include "../../conv/common/op_graph/fusion_pass/conv_fusion_base_pass.h"
#include "../../common/graph_fusion/fixpipe/fixpipe_utils.h"
#include "ge/fusion/subgraph_boundary.h"
#include "platform/soc_spec.h"
 
#ifndef NN_CONV3D_DEQUANT_TO_QUANTCONV3D_FUSION_PASS_H
#define NN_CONV3D_DEQUANT_TO_QUANTCONV3D_FUSION_PASS_H

namespace ops {
using namespace ge;
using namespace fusion;

namespace conv3d_dequant_to_quantconv3d_fusion {
const AscendString RELU_FLAG = "relu_flag";
const AscendString SQRT_MODE = "sqrt_mode";
const AscendString RINT = "rint";

const std::map<std::string, NpuArch> SUPPORT_SOC_LIST = {
    {"Ascend950", NpuArch::DAV_3510},
};

constexpr int32_t FUSION_LIST_LENGTH = 2;
constexpr int32_t CONV3D_INDEX = 0;
constexpr int32_t ASCEND_DEQUANT_INDEX = 1;
constexpr int32_t FIXPIPE_INPUT_QUANT_SCALE_0_INDEX = 2;
constexpr int32_t QUANTCONV3D_CONV3D_INPUT_SCALE_INDEX = 2;
constexpr int32_t QUANTCONV3D_CONV3D_INPUT_BIAS_INDEX = 3;
constexpr size_t SINGLE_OUTPUTNUM = 1;

// Fmap Filter Output Bias
const std::vector<std::vector<DataType>> CONV_SUPPORT_DTYPES = {
    {DataType::DT_INT8, DataType::DT_INT8, DataType::DT_INT32, DataType::DT_INT32},
};

// Fmap Filter Output
const std::vector<std::vector<Format>> CONV_SUPPORT_FORMATS_DAV_3510 = {
    {FORMAT_NCDHW, FORMAT_NCDHW, FORMAT_NCDHW},
    {FORMAT_NDHWC, FORMAT_DHWCN, FORMAT_NDHWC}
};

} // namespace conv3d_dequant_to_quantconv3d_fusion

class __attribute__((visibility("default"))) Conv3DDequantToQuantConv3DFusionPass : public ConvFusionBasePass {
protected:
    std::unique_ptr<SubgraphBoundary> ConstructBoundary(const GNode &convNode) override;
    bool FixpipeFusionImpl(GraphPtr &graph, GNode &convNode, const CustomPassContext &pass_context) override;
    void InitMember() override;
    bool MeetRequirements(const GNode &convNode) override;
    AscendString GetNodeType() const override;
    std::map<std::string, NpuArch> GetSocSupportList() const override;
    void PrintGraphStructure() const override {};
    GraphUniqPtr Replacement(const GNode &convNode) override;
private:
    bool GetFixpipeNodes(const GNode &convNode);
    void SelectFixpipePassByWhiteList(std::vector<FixPipePassInfo> &matchVec);
    bool UpdateQuantConv3DDesc(GNode *quantConv3D, TensorDesc &fixpipeOutDesc);

    GNodePtr fixpipeNode = nullptr;
};

} //namespace ops
#endif // NN_CONV3D_DEQUANT_TO_QUANTCONV3D_FUSION_PASS_H