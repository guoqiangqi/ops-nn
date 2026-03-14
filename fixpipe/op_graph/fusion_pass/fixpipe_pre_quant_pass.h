/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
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

#ifndef FIXPIPE_PRE_QUANT_PASS_H
#define FIXPIPE_PRE_QUANT_PASS_H

#include <map>
#include <string>
#include <vector>
#include <unordered_set>
#include "ge/fusion/pass/fusion_base_pass.h"
#include "ge/fusion/subgraph_boundary.h"
#include "graph/gnode.h"
#include "ge_common/ge_api_types.h"

namespace fixpipe {

/**
 * @brief Fixpipe Pre Quant融合Pass
 * 
 * 该Pass遍历图中所有Cube类型算子，找到其后的Dequant->[Relu]->Quant模式，
 * 并将其融合为EnhancedDequant算子。
 * 
 * 融合模式：Cube + AscendDequant + (Relu) + AscendQuant -> Cube + EnhancedDequant (+ NewRelu)
 */
class FixPipePreQuantPass : public ge::fusion::FusionBasePass {
 public:
  FixPipePreQuantPass() = default;
  ~FixPipePreQuantPass() override = default;

  /**
   * @brief Pass执行入口
   * @param graph 目标图
   * @param pass_context 上下文
   * @return 执行状态
   */
  ge::graphStatus Run(ge::GraphPtr &graph, ge::CustomPassContext &pass_context) override;

 private:
  // 匹配结果结构
  struct MatchResult {
    ge::GNodePtr cube_node;
    ge::GNodePtr dequant_node;
    ge::GNodePtr relu_node;  // 可选，可能为nullptr
    ge::GNodePtr quant_node;
    ge::GNodePtr dequant_scale_node;  // Dequant input1的来源节点
    ge::GNodePtr relu_scale_node;     // PRelu input1的来源节点（如果是PRelu）
  };

  /**
   * @brief 检查节点类型是否是支持的Cube类型
   * @param node_type 节点类型
   * @return true表示是支持的Cube类型
   */
  bool IsSupportCubeType(const std::string &node_type) const;

  /**
   * @brief 检查是否为支持的Relu类型
   * @param node_type 节点类型
   * @return true表示是支持的Relu类型
   */
  bool IsSupportReluType(const std::string &node_type) const;

  /**
   * @brief 从Cube节点开始爬图，寻找Dequant节点
   * @param cube_node Cube节点
   * @param dequant_node 输出参数，找到的Dequant节点
   * @return true表示找到
   */
  bool FindDequantNode(const ge::GNodePtr &cube_node, ge::GNodePtr &dequant_node) const;

  /**
   * @brief 检查Dequant输出数量是否超过限制
   * @param dequant_node Dequant节点
   * @return true表示未超过限制
   */
  bool CheckOutputSizeLimit(const ge::GNodePtr &dequant_node) const;

  /**
   * @brief 处理Relu输出节点
   * @param dequant_node Dequant节点
   * @param relu_node Relu节点
   * @param relu_type_str Relu类型字符串
   * @param match_result 匹配结果
   * @return true表示找到匹配
   */
  bool ProcessReluOutput(const ge::GNodePtr &dequant_node, const ge::GNodePtr &relu_node,
                         const std::string &relu_type_str, MatchResult &match_result) const;

  /**
   * @brief 处理Dequant的输出节点
   * @param dequant_node Dequant节点
   * @param next_node 下一个节点
   * @param type_str 节点类型
   * @param match_result 匹配结果
   * @return true表示找到匹配
   */
  bool ProcessDequantOutput(const ge::GNodePtr &dequant_node, const ge::GNodePtr &next_node,
                            const std::string &type_str, MatchResult &match_result) const;

  /**
   * @brief 解析Dequant节点的输出，寻找Quant或Relu+Quant模式
   * @param dequant_node Dequant节点
   * @param match_result 输出参数，匹配结果
   * @return true表示匹配成功
   */
  bool ParseDequantOutputs(const ge::GNodePtr &dequant_node, MatchResult &match_result) const;

  /**
   * @brief 检查融合条件
   * @param match_result 匹配结果
   * @return true表示满足融合条件
   */
  bool CheckFusionCondition(const MatchResult &match_result) const;

  /**
   * @brief 检查Relu的属性（辅助函数）
   * @param relu_node Relu节点
   * @param quant_scale 量化scale
   * @param offset 量化offset
   * @return true表示检查通过
   */
  bool CheckReluAttributes(const ge::GNodePtr &relu_node, float quant_scale, float offset) const;

  /**
   * @brief 检查Quant和Relu的量化参数
   * @param dequant_node Dequant节点
   * @param relu_node Relu节点（可能为nullptr）
   * @param quant_node Quant节点
   * @param dequant_scale_node Dequant的scale输入节点（input1对端）
   * @return true表示检查通过
   */
  bool CheckQuantReluValue(const ge::GNodePtr &dequant_node, const ge::GNodePtr &relu_node,
                           const ge::GNodePtr &quant_node, const ge::GNodePtr &dequant_scale_node) const;

  /**
   * @brief 检查多输出节点条件
   * @param cube_node Cube节点
   * @param dequant_node Dequant节点
   * @param match_results 所有匹配结果
   * @return true表示满足条件
   */
  bool JudgeMultiOutNode(const ge::GNodePtr &cube_node, const ge::GNodePtr &dequant_node,
                         const std::vector<MatchResult> &match_results) const;

  /**
   * @brief 检查平台是否禁止Conv2D和Relu交换
   * @param cube_node Cube节点
   * @param relu_node Relu节点
   * @return true表示允许继续处理
   */
  bool CheckConv2DReluSwapForbidden(const ge::GNodePtr &cube_node, const ge::GNodePtr &relu_node) const;

  /**
   * @brief 获取Quant的量化参数
   */
  bool GetQuantizationParams(const ge::GNodePtr &quant_node, float &quant_scale, float &offset) const;

  /**
   * @brief 构建子图输入
   */
  bool BuildSubgraphInputs(const ge::GNodePtr &dequant_node, const ge::GNodePtr &relu_node,
                           const ge::GNodePtr &quant_node, const ge::GNodePtr &relu_scale_node,
                           std::vector<ge::fusion::SubgraphInput> &subgraph_inputs) const;

  /**
   * @brief 创建VectorMulScalar算子
   */
  bool CreateVectorMulScalarOp(const ge::AscendString &dequant_name, float quant_scale,
                               const ge::TensorDesc &dequant_input_desc1, ge::Operator &vector_mul_op) const;

  /**
   * @brief 创建EnhancedDequant算子
   */
  bool CreateEnhancedDequantOp(const ge::AscendString &dequant_name, float quant_scale, float offset,
                               const ge::TensorDesc &dequant_input_desc0, const ge::TensorDesc &dequant_input_desc1,
                               const ge::TensorDesc &quant_output_desc, ge::Operator &enhanced_dequant_op) const;

  /**
   * @brief 创建新的Relu算子
   */
  bool CreateNewReluOp(const ge::GNodePtr &relu_node, const ge::AscendString &dequant_name,
                       const ge::TensorDesc &quant_output_desc, ge::Operator &new_relu_op) const;

  /**
   * @brief 构建替换子图
   */
  ge::graphStatus BuildReplacementGraph(const ge::Operator &vector_mul_op, const ge::Operator &enhanced_dequant_op,
                                        const ge::Operator *new_relu_op_ptr, ge::Graph &replacement_graph,
                                        ge::GNode &vector_mul_node, ge::GNode &enhanced_dequant_node,
                                        ge::GNode &new_relu_node, bool &has_relu) const;

  /**
   * @brief 融合参数结构体
   */
  struct FusionParams {
    ge::GNodePtr dequant_node;
    ge::GNodePtr relu_node;
    ge::GNodePtr quant_node;
    float quant_scale;
    float offset;
    ge::TensorDesc quant_output_desc;
    ge::TensorDesc dequant_input_desc0;
    ge::TensorDesc dequant_input_desc1;
    ge::AscendString dequant_name;
  };

  /**
   * @brief 准备融合参数
   */
  bool PrepareFusionParams(const MatchResult &match_result, FusionParams &params) const;

  /**
   * @brief 构建子图边界输入
   */
  void BuildSubgraphBoundaryInputs(const FusionParams &params,
                                   const MatchResult &match_result,
                                   std::vector<ge::fusion::SubgraphInput> &subgraph_inputs) const;

  /**
   * @brief 创建VectorMulScalar算子
   */
  bool CreateVectorMulScalar(const FusionParams &params, ge::Operator &vector_mul_op) const;

  /**
   * @brief 创建EnhancedDequant算子
   */
  bool CreateEnhancedDequant(const FusionParams &params, ge::Operator &enhanced_dequant_op) const;

  /**
   * @brief 创建新Relu算子（如需要）
   */
  bool CreateNewReluIfNeeded(const FusionParams &params, ge::Operator &new_relu_op, bool &has_relu) const;

  /**
   * @brief 构建并连接替换子图
   */
  ge::graphStatus BuildAndConnectReplacementGraph(const FusionParams &params,
                                                  const ge::Operator &vector_mul_op,
                                                  const ge::Operator &enhanced_dequant_op,
                                                  const ge::Operator &new_relu_op,
                                                  bool has_relu,
                                                  ge::fusion::SubgraphBoundary &boundary) const;

  /**
   * @brief 执行融合
   * @param graph 图
   * @param match_result 匹配结果
   * @return 执行状态
   */
  ge::graphStatus DoFusion(ge::GraphPtr &graph, const MatchResult &match_result);

  /**
   * @brief 记录融合属性
   * @param original_nodes 原始节点列表
   * @param new_node 新节点
   */
  void RecordFusionAttr(const std::vector<ge::GNodePtr> &original_nodes, const ge::GNodePtr &new_node);

  /**
   * @brief 获取节点对应的Merge节点
   * @param node 输入节点
   * @return Merge节点，如果不存在则返回nullptr
   */
  ge::GNodePtr GetMergeNodeByCube(const ge::GNodePtr &node) const;

  /**
   * @brief 检查节点是否可dump（调试用）
   * @param node 目标节点
   * @return true表示可dump
   */
  bool IsDumpableOp(const ge::GNodePtr &node) const;

  // 常量定义
  static constexpr int kMultiOutReluLimit = 2;
  static constexpr float kRelu6Value = 6.0f;
  static constexpr int kFixpipeNodeLimited = 1000;  // Dequant输出节点限制

  // 算子类型常量
  static const std::string kAscendDequant;
  static const std::string kAscendQuant;
  static const std::string kRelu;
  static const std::string kRelu6;
  static const std::string kLeakyRelu;
  static const std::string kPRelu;
  static const std::string kVectorMulScalar;
  static const std::string kAttrScale;
  static const std::string kAttrOffset;
  static const std::string kAttrNegativeSlope;
  static const std::string kAttrNeedJudgeDtype;
  static const std::string kAttrIsSingleOp;
  static const std::string kAttrDump;
  static const std::string kValue;
  static const std::string kConst;
  static const std::string kConstant;
};

}  // namespace fixpipe

#endif  // FIXPIPE_PRE_QUANT_PASS_H
