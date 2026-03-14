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

#include "fixpipe_ability_process_pass.h"
#include <algorithm>
#include <iostream>
#include "fixpipe_common.h"
#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "register/register_custom_pass.h"
#include "graph/graph.h"
#include "graph/tensor.h"
#include "graph/types.h"
using namespace ge;
using namespace fusion;

namespace fixpipe {

bool FixPipeAbilityProcessPass::HasUnknownShape(const ge::TensorDesc &tensor_desc) const {
  ge::Shape shape = tensor_desc.GetShape();
  const auto &dims = shape.GetDims();
  for (int64_t dim : dims) {
    if (dim == -1 || dim == -2) {
      return true;
    }
  }
  return false;
}

bool FixPipeAbilityProcessPass::CheckTensorDescsForUnknownShape(const ge::GNodePtr &cube_node) const {
  for (size_t i = 0; i < cube_node->GetInputsSize(); ++i) {
    ge::TensorDesc input_desc;
    if (cube_node->GetInputDesc(static_cast<int32_t>(i), input_desc) == ge::GRAPH_SUCCESS) {
      if (HasUnknownShape(input_desc)) {
        return true;
      }
    }
  }
  
  for (size_t i = 0; i < cube_node->GetOutputsSize(); ++i) {
    ge::TensorDesc output_desc;
    if (cube_node->GetOutputDesc(static_cast<int32_t>(i), output_desc) == ge::GRAPH_SUCCESS) {
      if (HasUnknownShape(output_desc)) {
        return true;
      }
    }
  }
  return false;
}

bool FixPipeAbilityProcessPass::IsUnknownShapeNode(const ge::GNodePtr &cube_node) const {
  if (cube_node == nullptr) {
    return false;
  }
  
  bool unknown_shape_status = false;
  ge::AscendString attr_name("_unknown_shape");
  if (cube_node->GetAttr(attr_name, unknown_shape_status) == ge::GRAPH_SUCCESS) {
    return unknown_shape_status;
  }
  
  if (cube_node->GetInputsSize() == 0 && cube_node->GetOutputsSize() == 0) {
    return false;
  }
  
  return CheckTensorDescsForUnknownShape(cube_node);
}

bool FixPipeAbilityProcessPass::CheckMatmulNode(const ge::GNodePtr &cube_node) {
  if (cube_node == nullptr) {
    return false;
  }
  ge::AscendString node_type;
  if (cube_node->GetType(node_type) != ge::GRAPH_SUCCESS) {
    return false;
  }
  std::string type_str(node_type.GetString());

  if (kMatMulSet.count(type_str) == 0) {
    return true;
  }

  ge::TensorDesc output_desc;
  if (cube_node->GetOutputDesc(0, output_desc) != ge::GRAPH_SUCCESS) {
    return false;
  }

  // matmul itself used fixpipe, dont need to do fixpipe if output has one of 'NHWC','NCHW','HWCN','NCDHW','ND'
  ge::Format format = output_desc.GetFormat();
  ge::Format format_primary =
      static_cast<ge::Format>(ge::GetPrimaryFormat(static_cast<int32_t>(format)));
  if (kMatmulNotSupportFixpipeFormatSet.count(format_primary) != 0) {
    return false;
  }

  ge::Shape out_shape = output_desc.GetShape();
  ge::DataType data_type = output_desc.GetDataType();

  // matmul fp32 & c0=16 not support fixpipe fusion（与 canndev 一致，使用 GetPrimaryFormat 处理带子格式的 format）
  if (data_type == ge::DT_FLOAT && format_primary == ge::FORMAT_FRACTAL_NZ) {
    const auto &dims = out_shape.GetDims();
    if (!dims.empty() && dims.back() == SHAPE_NUMBER_16) {
      return false;
    }
  }

  ge::TensorDesc input_desc0;
  ge::TensorDesc input_desc1;
  if (cube_node->GetInputDesc(0, input_desc0) != ge::GRAPH_SUCCESS ||
      cube_node->GetInputDesc(1, input_desc1) != ge::GRAPH_SUCCESS) {
    return false;
  }

  // matmul int32 in int32 out not support fixpipe fusion
  bool not_support_fixpipe = (input_desc0.GetDataType() == ge::DT_INT32) &&
                        (input_desc1.GetDataType() == ge::DT_INT32) &&
                        (data_type == ge::DT_INT32);
  if (not_support_fixpipe) {
    return false;
  }

  // 检查输入格式是否为ND（与 canndev 一致，使用 GetPrimaryFormat 处理带子格式的 format）
  ge::Format input0_primary =
      static_cast<ge::Format>(ge::GetPrimaryFormat(static_cast<int32_t>(input_desc0.GetFormat())));
  ge::Format input1_primary =
      static_cast<ge::Format>(ge::GetPrimaryFormat(static_cast<int32_t>(input_desc1.GetFormat())));
  if (input0_primary == ge::FORMAT_ND || input1_primary == ge::FORMAT_ND) {
    return false;
  }

  return true;
}

bool FixPipeAbilityProcessPass::CheckConv3DNode(const ge::GNodePtr &cube_node) {
  if (cube_node == nullptr) {
    return false;
  }
  ge::AscendString node_type;
  if (cube_node->GetType(node_type) != ge::GRAPH_SUCCESS) {
    return false;
  }
  std::string type_str(node_type.GetString());

  if (type_str != kConv3D) {
    return true;
  }

  ge::TensorDesc input_desc;
  if (cube_node->GetInputDesc(0, input_desc) != ge::GRAPH_SUCCESS) {
    return false;
  }

  if (input_desc.GetDataType() == ge::DT_FLOAT) {
    return false;
  }

  return true;
}

ge::graphStatus FixPipeAbilityProcessPass::CheckCubeNode(const ge::GNodePtr &cube_node) {
  if (cube_node == nullptr) {
    return ge::GRAPH_PARAM_INVALID;
  }

  // 检查是否为未知shape
  if (IsUnknownShapeNode(cube_node)) {
    return ge::GRAPH_NOT_CHANGED;
  }

  // 检查MatMul节点
  if (!CheckMatmulNode(cube_node)) {
    return ge::GRAPH_NOT_CHANGED;
  }

  // 检查Conv3D节点
  if (!CheckConv3DNode(cube_node)) {
    return ge::GRAPH_NOT_CHANGED;
  }

  return ge::GRAPH_SUCCESS;
}

ge::graphStatus FixPipeAbilityProcessPass::SetConvFixpipeAbilityAttr(const ge::GNodePtr &cube_node) {
  if (cube_node == nullptr) {
    return ge::GRAPH_PARAM_INVALID;
  }

  ge::AscendString node_type;
  if (cube_node->GetType(node_type) != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }
  std::string type_str(node_type.GetString());

  // 对原子写入类型的Cube设置UseGmAtomicAdd属性
  if (kAtomicWriteCubeSet.count(type_str) != 0) {
    FixpipeComm::SetFixpipeAbilityAttr(cube_node, FixpipeAbilityType::UseGmAtomicAdd);
  }

  // 检查平台是否支持多输出
  if (!FixpipeComm::IsFixpipeSupportMultiOutput()) {
    FixpipeComm::UnSetFixpipeAbilityAttr(cube_node, FixpipeAbilityType::SupportMultipleOutput);
    return ge::GRAPH_SUCCESS;
  }

  // 对支持多输出的Cube类型设置SupportMultipleOutput属性
  if (kSupportMultipleOutputCubeSet.count(type_str) != 0) {
    FixpipeComm::SetFixpipeAbilityAttr(cube_node, FixpipeAbilityType::SupportMultipleOutput);

    // 获取对应的Merge节点并设置属性
    ge::GNodePtr merge_node = FixpipeComm::GetMergeNodeByCube(cube_node);
    if (merge_node != nullptr) {
      FixpipeComm::SetFixpipeAbilityAttr(merge_node, FixpipeAbilityType::SupportMultipleOutput);
    }
  }

  return ge::GRAPH_SUCCESS;
}

ge::graphStatus FixPipeAbilityProcessPass::ProcessCubeNode(const ge::GNodePtr &cube_node) {
  if (cube_node == nullptr) {
    return ge::GRAPH_PARAM_INVALID;
  }

  // 检查Cube节点是否符合条件
  ge::graphStatus check_status = CheckCubeNode(cube_node);
  if (check_status != ge::GRAPH_SUCCESS) {
    // 检查不通过，设置NodeCantAccess属性
    FixpipeComm::SetFixpipeAbilityAttr(cube_node, FixpipeAbilityType::NodeCantAccess);
    return ge::GRAPH_SUCCESS;  // 仍然返回成功，因为设置了属性
  }

  // 检查Fixpipe工具函数支持标志
  if (FixpipeComm::GetFixpipeUtilFuncSupportFlag(cube_node) != ge::GRAPH_SUCCESS) {
    // 平台信息获取失败或不在白名单中，不做任何处理
    return ge::GRAPH_SUCCESS;
  }

  // 设置Fixpipe能力属性
  return SetConvFixpipeAbilityAttr(cube_node);
}

bool FixPipeAbilityProcessPass::IsSupportCubeType(const std::string &node_type) const {
  return std::find(kSupportFixpipeCubeTypeVec.begin(), kSupportFixpipeCubeTypeVec.end(), node_type) !=
         kSupportFixpipeCubeTypeVec.end();
}

ge::graphStatus FixPipeAbilityProcessPass::Run(ge::GraphPtr &graph, ge::CustomPassContext &pass_context) {
  (void)pass_context;

  if (graph == nullptr) {
    std::cerr << "FixPipeAbilityProcessPass: graph is nullptr" << std::endl;
    return ge::GRAPH_PARAM_INVALID;
  }

  // 遍历图中所有节点
  std::vector<ge::GNode> all_nodes = graph->GetDirectNode();

  for (auto &node : all_nodes) {
    ge::AscendString node_type;
    if (node.GetType(node_type) != ge::GRAPH_SUCCESS) {
      continue;
    }

    std::string type_str(node_type.GetString());

    // 检查是否是支持的Cube类型
    if (!IsSupportCubeType(type_str)) {
      continue;
    }

    // 处理Cube节点
    ge::GNodePtr node_ptr = std::make_shared<ge::GNode>(node);
    ge::graphStatus status = ProcessCubeNode(node_ptr);
    if (status != ge::GRAPH_SUCCESS) {
      std::cerr << "FixPipeAbilityProcessPass: ProcessCubeNode failed for node type " << type_str << std::endl;
      // 继续处理其他节点，不中断
    }
  }

  return ge::GRAPH_SUCCESS;
}

// 注册Pass
REG_FUSION_PASS(FixPipeAbilityProcessPass).Stage(CustomPassStage::kCompatibleInherited);

}  // namespace fixpipe
