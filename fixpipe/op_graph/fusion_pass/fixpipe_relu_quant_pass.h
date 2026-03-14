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

#ifndef FIXPIPE_RELU_QUANT_PASS_H
#define FIXPIPE_RELU_QUANT_PASS_H

#include <map>
#include <string>
#include <unordered_map>
#include <vector>
#include <unordered_set>
#include "ge/fusion/pass/fusion_base_pass.h"
#include "graph/gnode.h"
#include "ge_common/ge_api_types.h"

namespace fixpipe {

/**
 * @brief Fixpipe Relu Quant融合Pass
 *
 * 该Pass遍历图中所有Cube类型算子，找到其后的Relu->Quant模式，
 * 并将Relu移到Quant后面（即Cube + Relu + AscendQuant -> Cube + AscendQuant + NewRelu）。
 *
 * 融合模式：Cube + Relu + AscendQuant -> Cube + AscendQuant (+ NewRelu)
 */
class FixPipeReluQuantPass : public ge::fusion::FusionBasePass {
 public:
  FixPipeReluQuantPass() = default;
  ~FixPipeReluQuantPass() override = default;

  /**
   * @brief Pass执行入口
   * @param graph 目标图
   * @param pass_context 上下文
   * @return 执行状态
   */
  ge::graphStatus Run(ge::GraphPtr &graph, ge::CustomPassContext &pass_context) override;

 private:
  /**
   * @brief 读取配置，初始化config_relus_白名单
   * @param pass_context Pass上下文
   * @return true表示配置读取成功
   */
  bool ReadConfig(ge::CustomPassContext &pass_context);
  // 匹配结果结构
  struct MatchResult {
    ge::GNodePtr cube_node;
    ge::GNodePtr relu_node;
    ge::GNodePtr quant_node;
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
   * @brief 检查Relu节点是否有效
   * @param relu_node Relu节点
   * @param relu_type_str 输出Relu类型字符串
   * @return true表示有效
   */
  bool CheckReluNode(const ge::GNodePtr &relu_node, std::string &relu_type_str) const;

  /**
   * @brief 处理Relu的输出节点
   * @param cube_node Cube节点
   * @param relu_node Relu节点
   * @param match_results 输出匹配结果
   * @return true表示找到匹配
   */
  bool ProcessReluOutput(const ge::GNodePtr &cube_node,
                         const ge::GNodePtr &relu_node,
                         std::vector<MatchResult> &match_results) const;

  /**
   * @brief 查找Relu-Quant模式
   * @param cube_node Cube节点
   * @param match_results 输出匹配结果列表
   * @return true表示找到匹配
   */
  bool FindReluQuantPattern(
      const ge::GNodePtr &cube_node,
      std::vector<MatchResult> &match_results) const;

  /**
   * @brief 检查Quant和Relu的量化参数是否满足融合条件
   * @param relu_node Relu节点
   * @param quant_node Quant节点
   * @return true表示检查通过
   */
  bool CheckQuantReluValue(const ge::GNodePtr &relu_node, const ge::GNodePtr &quant_node) const;

  /**
   * @brief 检查多输出节点条件
   * @param cube_node Cube节点
   * @param relu_node Relu节点
   * @return true表示满足条件
   */
  bool JudgeMultiOutNode(const ge::GNodePtr &cube_node, const ge::GNodePtr &relu_node) const;

  /**
   * @brief 检查Relu相关属性
   * @param relu_node Relu节点
   * @param quant_scale 量化scale
   * @param offset 量化offset
   * @return true表示检查通过
   */
  bool CheckReluAttributes(const ge::GNodePtr &relu_node, float quant_scale, float offset) const;

  /**
   * @brief 检查融合条件
   * @param match_result 匹配结果
   * @return true表示满足融合条件
   */
  bool CheckFusionCondition(const MatchResult &match_result) const;

  /**
   * @brief 创建新的Relu节点
   * @param graph 目标图
   * @param relu_node 原始Relu节点
   * @param quant_node Quant节点
   * @return 新创建的Relu节点
   */
  ge::GNodePtr CreateReluNode(ge::GraphPtr &graph,
                              const ge::GNodePtr &relu_node,
                              const ge::GNodePtr &quant_node) const;

  /**
   * @brief 查找相同参数的Quant对应的目标节点（用于共享Relu节点）
   * @param quant_node Quant节点
   * @param target_map Quant节点到目标Relu节点的映射
   * @return 匹配的目标节点，未找到返回nullptr
   */
  ge::GNodePtr FindQuantTargetNode(
      const ge::GNodePtr &quant_node,
      const std::unordered_map<ge::GNodePtr, ge::GNodePtr> &target_map) const;

  /**
   * @brief 重新连接边关系
   * @param graph 目标图
   * @param cube_node Cube节点
   * @param relu_node Relu节点
   * @param quant_node Quant节点
   * @param new_relu_node 新Relu节点
   * @return 执行状态
   */
  ge::graphStatus RelinkEdge(ge::GraphPtr &graph,
                             const ge::GNodePtr &cube_node,
                             const ge::GNodePtr &relu_node,
                             const ge::GNodePtr &quant_node,
                             const ge::GNodePtr &new_relu_node) const;

  /**
   * @brief 删除Quant节点并将其输出重新连接到指定节点
   * @param graph 目标图
   * @param quant_node 要删除的Quant节点
   * @param target_node 要连接的目标节点
   * @return 执行状态
   */
  ge::graphStatus DeleteQuantNode(ge::GraphPtr &graph,
                                  const ge::GNodePtr &quant_node,
                                  const ge::GNodePtr &target_node) const;

  /**
   * @brief 执行单个匹配结果的融合
   * @param graph 目标图
   * @param match_result 匹配结果
   * @param target_map Quant节点到目标Relu节点的映射
   * @return 执行状态
   */
  ge::graphStatus DoFusion(ge::GraphPtr &graph,
                           const MatchResult &match_result,
                           std::unordered_map<ge::GNodePtr, ge::GNodePtr> &target_map) const;

  /**
   * @brief 获取原子ID（用于生成唯一节点名）
   * @return 原子ID
   */
  static uint64_t GetAtomicId();

  // 常量定义
  static const std::string kRelu;
  static const std::string kRelu6;
  static const std::string kLeakyRelu;
  static const std::string kPRelu;
  static const std::string kAscendQuant;
  static const std::string kAttrScale;
  static const std::string kAttrOffset;
  static const std::string kAttrNegativeSlope;
  static const std::string kAttrNeedJudgeDtype;
  static const std::string kAttrSqrtMode;
  static constexpr float kRelu6Value = 6.0f;
  static constexpr size_t kMaxOpNameLen = 512;

  // 配置相关成员
  std::unordered_set<std::string> config_relus_;  // Relu类型白名单
  std::vector<std::string> m_units_;              // 配置单元列表
  std::map<std::string, std::map<std::string, std::vector<std::string>>> m_fixpipe_map_;  // Fixpipe配置映射
  bool config_read_ = false;                      // 配置是否已读取
};

}  // namespace fixpipe

#endif  // FIXPIPE_RELU_QUANT_PASS_H
