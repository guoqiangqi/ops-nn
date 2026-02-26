/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <iostream>
#include "es_all_ops.h"
#include "es_nn_ops.h"
#include "es_math_ops.h"
#include "ge/fusion/pass/decompose_pass.h"
#include "ge/ge_utils.h"

using namespace ge;
using namespace fusion;

/*!
 * @brief Define pattern.
 * The graph struct need to adapt and target is shown as follows:                       
 *                                      x        
 *                                      |         
 *                                  Unsqueeze     
 *                                      |         
 *          x                       Transpose    
 *          |                           |          
 *   AdaptiveAvgPool2d    =>    AdaptiveAvgPool3d
 *          |                           |          
 *          y                       Transpose    
 *                                      |         
 *                                   Squeeze     
 *                                      |         
 *                                      y        
 * 
 * @return vector<FusionPattern*> All valid patterns.
 */
namespace {
const string PATTERN_FUSEDNODE = "AdaptiveAvgPool2d";
const string FUSED_NODE = "AdaptiveAvgPool2d";
const int64_t LENS_ONE = 1;
const int64_t LENS_TWO = 2;
const int64_t UNKNOWNRANK = -2;
const int INDEX_LEFT_MATRIX = 0;
const int INDEX_RIGHT_MATRIX = 1;
const int INDEX_WEIGHT_MATRIX = 2;
const int NCDHW_DIMS = 5;
const string kOpUnsqueeze = "Unsqueeze";
const string kOpSqueeze = "Squeeze";
const string kOpTranspose = "Transpose";
const string kOpAdaptiveAvgPool3d = "AdaptiveAvgPool3d";
const int32_t DIM0 = 0;
const int32_t DIM1 = 1;
const int32_t DIM2 = 2;
const int32_t DIM3 = 3;
const int32_t DIM4 = 4;
const int32_t CHW_DIM = 3;
const vector<string> BMM_FP32_UNSUPPORT_PLATFORM_PATTERN = {"Ascend310", "Ascend310P", "Ascend910"};
const vector<string> ADA_AVG_POOL3D_UNSUPPORT_PLATFORM_PATTERN = {"Ascend310", "Ascend910"};
}  // namespace

class __attribute__((visibility("default"))) AdaptiveAvgPool2dPass : public DecomposePass {
public:
    AdaptiveAvgPool2dPass(const std::vector<AscendString> &op_types) : DecomposePass(op_types) {}

protected:
    bool IsTargetPlatform(){
 	     OPS_LOG_I(pass_name.c_str(), "Begin check platform information");
 	     PlatformInfo platform_info;
 	     OptionalInfo optional_info;
 	     OP_LOGE_IF(
 	         PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_info, optional_info) != SUCCESS,
 	         false, pass_name.c_str(), "Get platform_info failed.");
 	     const string soc = platform_info.str_info.short_soc_version;
 	     bool is_platform910B = soc == "Ascend910B";
 	     OPS_LOG_I(pass_name.c_str(), "Platform short soc: %s", soc.c_str());
 	     OP_LOGE_IF(
 	         !is_platform910B, false,
 	         pass_name.c_str(), "Platform is not support, only work on Ascend910B.");
 	     return true;
 	 }

    // 判断图中类型符合op_types（此为Conv2D）的节点matched_node，是否满足groups不为1且数据格式为NCHW，并保存相关属性
    bool MeetRequirements(const GNode &matched_node) override {
        std::cout << "Define MeetRequirements for AdaptiveAvgPool2dPass" << std::endl;
        if (!IsTargetPlatform()) {
 	         OPS_LOG_I(pass_name.c_str(), "Check platform fail");
 	         return false;
 	     }
        return true;
    }

    /*
    |o>-----------------------------------
    |o>            Unsqueeze 
    |o>                |    
    |o>            Transpose
    |o>                |    
    |o>         AdaptiveAvgPool3d
    |o>                |    
    |o>            Transpose
    |o>                |    
    |o>            Squeeze
    |o>-----------------------------------
    上图为Replacement定义的replacement结构
    通过此处定义的replacement替换图中类型在op_types中且MeetRequirements为True的节点
    */
    GraphUniqPtr Replacement(const GNode &matched_node) override {
        std::cout << "Define Replacement for AdaptiveAvgPool2dPass" << std::endl;
        std::vector<int64_t> output_size;
        if (matched_node.GetAttr("output_size", output_size) != GRAPH_SUCCESS) {
            std::cout << "Get attributes failed" << std::endl;
            return nullptr;
        }
        std::vector<Shape> input_shapes;
        auto replacement_graph_builder = es::EsGraphBuilder("replacement");
        TensorDesc adapive_avg_pool_input0_desc;
 	    matched_node.node.GetInputDesc(0, adapive_avg_pool_input0_desc);
        std::vector<int64_t> inputShape;
        adaptive_avg_pool_input0_desc.GetShape().GetDims(inputShape);

        vector<int64_t> unsqueezeAxes = {DIM2};
        if (inputShape.size() == CHW_DIM) {
            unsqueezeAxes = {DIM0, DIM2};
        }
        auto input_tensors = replacement_graph_builder.CreateInputs<1>();
        auto unsqueeze_tensor = es::Unsqueeze(input_tensors, unsqueezeAxes);

        vector<int64_t> beforePermValue = {DIM0, DIM2, DIM3, DIM4, DIM1};
        auto transpose1_tensor = es::Transpose(unsqueeze_tensor, beforePermValue);

        vector<int64_t> newOutputSize = {1, output_size[DIM0], output_size[DIM1]};
        auto adaptive_avg_pool3d_tensor = es::AdaptiveAvgPool3d(transpose1_tensor, newOutputSize);

        vector<int64_t> afterPermValue = {DIM0, DIM4, DIM1, DIM2, DIM3};
        auto transpose2_tensor = es::Transpose(adaptive_avg_pool3d_tensor, afterPermValue);

        vector<int64_t> squeezeAxes = {DIM2};
        if (inputShape.size() == CHW_DIM) {
            squeezeAxes = {DIM0, DIM2};
        }
        auto squeeze_tensor = es::Squeeze(transpose2_tensor, squeezeAxes);
        auto replace_graph = replacement_graph_builder.BuildAndReset({squeeze_tensor});

        // 当前pass注册在after infershape阶段，需要自行保证替换部分的shape连续
        bool is_support = InferShapeAndCheckSupport(matched_node, *replace_graph);
        if (!is_support) {
            return nullptr;
        }
        return replace_graph;
    }
};

REG_DECOMPOSE_PASS(AdaptiveAvgPool2dPass, {"AdaptiveAvgPool2d"}).Stage(CustomPassStage::kAfterInferShape);
