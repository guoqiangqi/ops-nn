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

#ifndef FIXPIPE_ABILITY_PROCESS_PASS_H
#define FIXPIPE_ABILITY_PROCESS_PASS_H

#include <unordered_set>
#include <vector>
#include "ge/fusion/pass/fusion_base_pass.h"
#include "graph/gnode.h"
#include "ge_common/ge_api_types.h"

namespace fixpipe {

/**
 * @brief Fixpipe能力处理Pass
 * 
 * 该Pass遍历图中所有Cube类型算子，检查其是否支持Fixpipe融合，
 * 并设置相应的Fixpipe能力属性标记。
 * 
 * 支持的Cube类型包括：Conv2D, Conv3D, MatMul, BatchMatMul等
 */
class FixPipeAbilityProcessPass : public ge::fusion::FusionBasePass {
 public:
  FixPipeAbilityProcessPass() = default;
  ~FixPipeAbilityProcessPass() override = default;

  /**
   * @brief Pass执行入口
   * @param graph 目标图
   * @param pass_context 上下文
   * @return 执行状态
   */
  ge::graphStatus Run(ge::GraphPtr &graph, ge::CustomPassContext &pass_context) override;

 private:
  /**
   * @brief 检查MatMul节点是否支持Fixpipe
   * @param cube_node Cube节点
   * @return true表示支持
   */
  bool CheckMatmulNode(const ge::GNodePtr &cube_node);

  /**
   * @brief 检查Conv3D节点是否支持Fixpipe
   * @param cube_node Cube节点
   * @return true表示支持
   */
  bool CheckConv3DNode(const ge::GNodePtr &cube_node);

  /**
   * @brief 检查Cube节点
   * @param cube_node Cube节点
   * @return SUCCESS表示检查通过，NOT_CHANGED表示不处理
   */
  ge::graphStatus CheckCubeNode(const ge::GNodePtr &cube_node);

  /**
   * @brief 设置Cube节点的Fixpipe能力属性
   * @param cube_node Cube节点
   * @return 执行状态
   */
  ge::graphStatus SetConvFixpipeAbilityAttr(const ge::GNodePtr &cube_node);

  /**
   * @brief 处理单个Cube节点
   * @param cube_node Cube节点
   * @return 执行状态
   */
  ge::graphStatus ProcessCubeNode(const ge::GNodePtr &cube_node);

  /**
   * @brief 检查节点类型是否是支持的Cube类型
   * @param node_type 节点类型
   * @return true表示是支持的Cube类型
   */
  bool IsSupportCubeType(const std::string &node_type) const;

  /**
   * @brief 检查TensorDesc是否包含未知Shape
   * @param tensor_desc Tensor描述
   * @return true表示包含未知Shape
   */
  bool HasUnknownShape(const ge::TensorDesc &tensor_desc) const;

  /**
   * @brief 检查所有TensorDesc是否有未知Shape
   * @param cube_node Cube节点
   * @return true表示有未知Shape
   */
  bool CheckTensorDescsForUnknownShape(const ge::GNodePtr &cube_node) const;

  /**
   * @brief 检查是否为未知Shape
   * @param cube_node Cube节点
   * @return true表示是未知Shape
   */
  bool IsUnknownShapeNode(const ge::GNodePtr &cube_node) const;
};

}  // namespace fixpipe

#endif  // FIXPIPE_ABILITY_PROCESS_PASS_H
