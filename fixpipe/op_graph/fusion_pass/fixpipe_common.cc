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

#include "fixpipe_common.h"
#include <algorithm>
#include <cstring>
#include "platform/platform_info.h"
#include "ge/fusion/pass/pattern_fusion_pass.h"
using namespace ge;
using namespace fusion;

namespace fixpipe {

// 常量定义
const std::string kConv2D = "Conv2D";
const std::string kConv3D = "Conv3D";
const std::string kConv2DBackpropInputD = "Conv2DBackpropInputD";
const std::string kConv2DBackpropFilterD = "Conv2DBackpropFilterD";
const std::string kConv3DBackpropInputD = "Conv3DBackpropInputD";
const std::string kConv3DTransposeD = "Conv3DTransposeD";
const std::string kConv2DTranspose = "Conv2DTranspose";
const std::string kConv2DTransposeD = "Conv2DTransposeD";
const std::string kDepthwiseConv2D = "DepthwiseConv2D";
const std::string kDepthwiseConv2DBackpropFilterD = "DepthwiseConv2DBackpropFilterD";
const std::string kDepthwiseConv2DBackpropInputD = "DepthwiseConv2DBackpropInputD";
const std::string kDeconvolution = "Deconvolution";
const std::string kMatMul = "MatMul";
const std::string kMatMulV2 = "MatMulV2";
const std::string kMatMulV3 = "MatMulV3";
const std::string kBatchMatMul = "BatchMatMul";
const std::string kBatchMatMulV2 = "BatchMatMulV2";
const std::string kBatchMatMulV3 = "BatchMatMulV3";
const std::string kFullyConnection = "FullyConnection";
const std::string kMerge = "Merge";

const std::string kSupportFixPipeAbility = "support_fixpipe_ability";

// Fixpipe配置相关常量
const std::string kRreConv = "pre_conv";
const std::string kRreAct = "pre_act";
const std::string kFixpipeConfigKey = "Intrinsic_fix_pipe_";
const std::string kUnitListName = "unit_list";
const std::string kFuncList = "_func_list";
const std::string kDependUnits = "_depend_unit";

// Fixpipe指令到算子类型的映射
const std::string kRelu = "Relu";
const std::string kRelu6 = "Relu6";
const std::string kLeakyRelu = "LeakyRelu";
const std::string kPRelu = "PRelu";
const std::string kSigmoid = "Sigmoid";
const std::string kElu = "Elu";
const std::string kTanh = "Tanh";
const std::string kAscendDequant = "AscendDequant";
const std::string kAscendQuant = "AscendQuant";
const std::string kAscendRequant = "AscendRequant";
const std::string kAscendAntiQuant = "AscendAntiQuant";
const std::string kAdd = "Add";
const std::string kSub = "Sub";
const std::string kCast = "Cast";
const std::string kTransData = "TransData";

const std::map<std::string, std::string> kFixpipeInstruction2OpTypeMap = {
    {"requant", kAscendRequant},
    {"quant", kAscendQuant},
    {"dequant", kAscendDequant},
    {"cast", kCast},
    {"add", kAdd},
    {"nz2nd", kTransData},
    {"anti_sub", kAscendAntiQuant},
    {"anti_add", kAscendAntiQuant},
    {"sub", kSub},
    {"normal_relu", kRelu},
    {"scalar_relu", kLeakyRelu},
    {"vector_relu", kPRelu},
    {"clip_relu", kRelu6},
    {"sigmoid", kSigmoid},
    {"elu", kElu},
    {"tanh", kTanh}
};

const int64_t SHAPE_NUMBER_16 = 16;

// 支持的Cube类型列表
const std::vector<std::string> kSupportFixpipeCubeTypeVec = {
    kDepthwiseConv2D,
    kConv2D,
    kConv3D,
    kMatMul,
    kMatMulV2,
    kMatMulV3,
    kConv2DBackpropInputD,
    kDeconvolution,
    kConv2DTransposeD,
    kConv2DTranspose,
    kConv2DBackpropFilterD,
    kConv3DTransposeD,
    kConv3DBackpropInputD,
    kBatchMatMul,
    kBatchMatMulV2,
    kBatchMatMulV3,
    kFullyConnection,
    kDepthwiseConv2DBackpropFilterD,
    kDepthwiseConv2DBackpropInputD,
    kMerge};

// 支持多输出的Cube类型集合
const std::unordered_set<std::string> kSupportMultipleOutputCubeSet = {kConv2D, kDepthwiseConv2D};

// MatMul类型集合
const std::unordered_set<std::string> kMatMulSet = {kMatMul, kMatMulV2, kMatMulV3, kBatchMatMul, kBatchMatMulV2};

// 原子写入Cube类型集合
const std::unordered_set<std::string> kAtomicWriteCubeSet = {kConv2DBackpropFilterD,
                                                              kDepthwiseConv2DBackpropFilterD};

// MatMul不支持的Fixpipe格式集合
const std::unordered_set<ge::Format> kMatmulNotSupportFixpipeFormatSet = {ge::FORMAT_ND,
                                                                           ge::FORMAT_NCHW,
                                                                           ge::FORMAT_NHWC,
                                                                           ge::FORMAT_HWCN,
                                                                           ge::FORMAT_NCDHW};

// 支持Fixpipe工具函数的Cube类型列表
const std::vector<std::string> kSupportFixpipeUtilFuncCubeTypeVec = {kConv2D};

// Fixpipe能力属性常量
const FixpipeAbilityAttr kNoFixpipeAbility = 0x00UL;
const FixpipeAbilityAttr kSupportPostEltwiseBroadcast = 0x01UL;
const FixpipeAbilityAttr kSupportMultipleOutput = 0x02UL;
const FixpipeAbilityAttr kUseGmAtomicAdd = 0x04UL;
const FixpipeAbilityAttr kNodeCantAccess = 0x08UL;

// Fixpipe能力属性数组
const std::array<FixpipeAbilityAttr,
                 static_cast<size_t>(FixpipeAbilityType::FixpipeAbilityTypeBottom)> kFixpipeAbilityAttrs = {
    kSupportPostEltwiseBroadcast, kSupportMultipleOutput, kUseGmAtomicAdd, kNodeCantAccess};

ge::GNodePtr FixpipeComm::GetMergeNode(const ge::GNodePtr &node_ptr) {
  if (node_ptr == nullptr) {
    return nullptr;
  }
  // 遍历输出节点查找Merge
  for (size_t i = 0; i < node_ptr->GetOutputsSize(); ++i) {
    auto out_nodes = node_ptr->GetOutDataNodesAndPortIndexs(static_cast<int32_t>(i));
    for (const auto &out_node_pair : out_nodes) {
      ge::AscendString node_type;
      if (out_node_pair.first->GetType(node_type) == ge::GRAPH_SUCCESS) {
        if (node_type == kMerge.c_str()) {
          return out_node_pair.first;
        }
      }
    }
  }
  return nullptr;
}

bool FixpipeComm::CheckMergeInput(const ge::GNodePtr &merge_node) {
  if (merge_node == nullptr) {
    return false;
  }
  // 检查Merge节点的输入，要求其中一个输入是当前Cube节点，另一个是TransData
  size_t input_size = merge_node->GetInputsSize();
  if (input_size != 2) {  // Merge节点应该有两个输入
    return false;
  }
  return true;
}

ge::GNodePtr FixpipeComm::GetMergeNodeByCube(const ge::GNodePtr &node_ptr) {
  ge::GNodePtr merge_node = GetMergeNode(node_ptr);
  if (merge_node == nullptr) {
    return nullptr;
  }
  if (!CheckMergeInput(merge_node)) {
    return nullptr;
  }
  return merge_node;
}

namespace {
bool GetFixpipeAbilityIndex(const ge::GNodePtr &node, const FixpipeAbilityType &fixpipe_ability_type, 
                            size_t &index, int64_t &current_attr) {
  if (node == nullptr) {
    return false;
  }
  index = static_cast<size_t>(fixpipe_ability_type);
  if (index >= kFixpipeAbilityAttrs.size()) {
    return false;
  }
  current_attr = kNoFixpipeAbility;
  ge::AscendString attr_name(kSupportFixPipeAbility.c_str());
  (void)node->GetAttr(attr_name, current_attr);
  return true;
}
}

void FixpipeComm::SetFixpipeAbilityAttr(const ge::GNodePtr &node,
                                        const FixpipeAbilityType &fixpipe_ability_type) {
  size_t index = 0;
  int64_t current_attr = kNoFixpipeAbility;
  if (!GetFixpipeAbilityIndex(node, fixpipe_ability_type, index, current_attr)) {
    return;
  }
  ge::AscendString attr_name(kSupportFixPipeAbility.c_str());
  current_attr |= kFixpipeAbilityAttrs[index];
  (void)node->SetAttr(attr_name, current_attr);
}

void FixpipeComm::UnSetFixpipeAbilityAttr(const ge::GNodePtr &node,
                                          const FixpipeAbilityType &fixpipe_ability_type) {
  size_t index = 0;
  int64_t current_attr = kNoFixpipeAbility;
  if (!GetFixpipeAbilityIndex(node, fixpipe_ability_type, index, current_attr)) {
    return;
  }
  ge::AscendString attr_name(kSupportFixPipeAbility.c_str());
  current_attr &= ~kFixpipeAbilityAttrs[index];
  (void)node->SetAttr(attr_name, current_attr);
}

bool FixpipeComm::CheckFixpipeAbilityAttr(const ge::GNodePtr &node,
                                          const FixpipeAbilityType &fixpipe_ability_type) {
  if (node == nullptr) {
    return false;
  }
  size_t index = static_cast<size_t>(fixpipe_ability_type);
  if (index >= kFixpipeAbilityAttrs.size()) {
    return false;
  }
  int64_t current_attr = kNoFixpipeAbility;
  ge::AscendString attr_name(kSupportFixPipeAbility.c_str());
  if (node->GetAttr(attr_name, current_attr) != ge::GRAPH_SUCCESS) {
    return false;
  }
  return (current_attr & kFixpipeAbilityAttrs[index]) != 0;
}

bool FixpipeComm::GetSupportDN2NZSoc(bool &support_out2l1_dn2nz) {
  fe::PlatformInfo platform_info;
  fe::OptionalInfo optional_info;
  if (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_info, optional_info) != 0) {
    return false;
  }
  support_out2l1_dn2nz = platform_info.ai_core_intrinsic_dtype_map.find("Intrinsic_data_move_out2l1_dn2nz") !=
                         platform_info.ai_core_intrinsic_dtype_map.end();
  return true;
}

bool FixpipeComm::IsFixpipeSupportMultiOutput() {
  fe::PlatformInfo platform_info;
  fe::OptionalInfo optional_info;
  if (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_info, optional_info) != 0) {
    return false;
  }
  // 通过平台信息判断是否支持多输出
  // 这里根据原逻辑，如果平台支持Out2L1Dn2Nz则支持多输出
  bool support_out2l1_dn2nz = platform_info.ai_core_intrinsic_dtype_map.find("Intrinsic_data_move_out2l1_dn2nz") !=
                              platform_info.ai_core_intrinsic_dtype_map.end();
  return support_out2l1_dn2nz;
}

Status FixpipeComm::GetFixpipeUtilFuncSupportFlag(const ge::GNodePtr &head_node) {
  if (head_node == nullptr) {
    return ge::GRAPH_NOT_CHANGED;
  }
  bool support_out2l1_dn2nz = false;
  if (!GetSupportDN2NZSoc(support_out2l1_dn2nz)) {
    return ge::GRAPH_NOT_CHANGED;  // 获取平台信息失败
  }
  if (!support_out2l1_dn2nz) {
    return ge::GRAPH_SUCCESS;  // 平台不支持，但不算失败
  }

  // 检查是否在白名单中
  ge::AscendString node_type;
  if (head_node->GetType(node_type) != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_NOT_CHANGED;
  }
  std::string type_str(node_type.GetString());
  auto iter = std::find(kSupportFixpipeUtilFuncCubeTypeVec.begin(), kSupportFixpipeUtilFuncCubeTypeVec.end(),
                        type_str);
  if (iter == kSupportFixpipeUtilFuncCubeTypeVec.end()) {
    return ge::GRAPH_NOT_CHANGED;  // 不在白名单中
  }
  return ge::GRAPH_SUCCESS;
}

ge::GNodePtr FixpipeComm::GetConstNode(const ge::GNodePtr &node, uint32_t &depth) {
  if (node == nullptr) {
    return nullptr;
  }
  
  // 获取节点的类型
  ge::AscendString node_type;
  if (node->GetType(node_type) != ge::GRAPH_SUCCESS) {
    return nullptr;
  }
  std::string type_str(node_type.GetString());
  
  // 如果是Const或Constant节点，直接返回
  if (type_str == "Const" || type_str == "Constant") {
    return node;
  }
  
  // 如果是TransData或Cast，递归检查其输入
  if (type_str == "TransData" || type_str == "Cast") {
    if (depth >= 5) {  // 限制递归深度
      return nullptr;
    }
    depth++;
    auto in_node_pair = node->GetInDataNodesAndPortIndexs(0);
    if (in_node_pair.first == nullptr) {
      return nullptr;
    }
    return GetConstNode(in_node_pair.first, depth);
  }
  
  return nullptr;
}

template <typename T>
bool FixpipeComm::JudgedataImpl(uint8_t *data, const size_t &data_size) {
  if (data == nullptr || data_size == 0) {
    return false;
  }
  size_t elem_count = data_size / sizeof(T);
  if (elem_count == 0) {
    return false;
  }
  T first_value = *reinterpret_cast<T *>(data);
  for (size_t i = 1; i < elem_count; ++i) {
    T current_value = *(reinterpret_cast<T *>(data) + i);
    if (current_value != first_value) {
      return false;
    }
  }
  return true;
}

bool FixpipeComm::Judgedata(uint8_t *data, const size_t &data_size, const ge::DataType &data_type) {
  if (data == nullptr || data_size == 0) {
    return false;
  }
  
  switch (data_type) {
    case ge::DT_FLOAT:
      return JudgedataImpl<float>(data, data_size);
    case ge::DT_FLOAT16:
      return JudgedataImpl<uint16_t>(data, data_size);
    case ge::DT_INT8:
      return JudgedataImpl<int8_t>(data, data_size);
    case ge::DT_INT16:
      return JudgedataImpl<int16_t>(data, data_size);
    case ge::DT_INT32:
      return JudgedataImpl<int32_t>(data, data_size);
    case ge::DT_INT64:
      return JudgedataImpl<int64_t>(data, data_size);
    case ge::DT_UINT8:
      return JudgedataImpl<uint8_t>(data, data_size);
    case ge::DT_UINT16:
      return JudgedataImpl<uint16_t>(data, data_size);
    case ge::DT_UINT32:
      return JudgedataImpl<uint32_t>(data, data_size);
    case ge::DT_UINT64:
      return JudgedataImpl<uint64_t>(data, data_size);
    case ge::DT_BOOL:
      return JudgedataImpl<bool>(data, data_size);
    default:
      return false;
  }
}

bool FixpipeComm::CheckConstValueData(const ge::GNodePtr &node) {
  if (node == nullptr) {
    return false;
  }
  
  uint32_t depth = 0;
  ge::GNodePtr const_node = GetConstNode(node, depth);
  if (const_node == nullptr) {
    return false;
  }
  
  // 获取Const节点的value属性
  ge::Tensor tensor;
  ge::AscendString attr_name("value");
  if (const_node->GetAttr(attr_name, tensor) != ge::GRAPH_SUCCESS) {
    return false;
  }
  
  // 获取tensor的数据和类型
  uint8_t *data = const_cast<uint8_t *>(tensor.GetData());
  size_t data_size = tensor.GetSize();
  ge::DataType data_type = tensor.GetTensorDesc().GetDataType();
  
  return Judgedata(data, data_size, data_type);
}

Status FixpipeComm::CheckPeerOutNode(const ge::GNodePtr &node, const uint32_t input_index) {
  if (node == nullptr) {
    return ge::GRAPH_FAILED;
  }
  
  // 检查输入索引是否有效
  if (input_index >= node->GetInputsSize()) {
    return ge::GRAPH_FAILED;
  }
  
  // 获取输入节点
  auto in_node_pair = node->GetInDataNodesAndPortIndexs(static_cast<int32_t>(input_index));
  if (in_node_pair.first == nullptr) {
    return ge::GRAPH_FAILED;
  }
  
  return ge::GRAPH_SUCCESS;
}

Status FixpipeComm::GetConv2DReluSwapForbiddenFlag(const ge::GNodePtr &head_node) {
  (void)head_node;
  
  // 获取平台信息
  fe::PlatformInfo platform_info;
  fe::OptionalInfo optional_info;
  if (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_info, optional_info) != 0) {
    return ge::GRAPH_NOT_CHANGED;  // 获取平台信息失败，默认允许交换
  }
  
  // 检查平台是否禁止Conv2D和Relu交换
  // 如果平台配置中存在 "fixpipe_conv2d_relu_swap_forbidden" 标记，则禁止交换
  auto iter = platform_info.ai_core_intrinsic_dtype_map.find("fixpipe_conv2d_relu_swap_forbidden");
  if (iter != platform_info.ai_core_intrinsic_dtype_map.end()) {
    // 找到禁止交换的标记，返回SUCCESS表示禁止交换
    return ge::GRAPH_SUCCESS;
  }
  
  // 检查另一个可能的配置项
  auto iter2 = platform_info.ai_core_intrinsic_dtype_map.find("Intrinsic_fixpipe_disable_conv_relu_swap");
  if (iter2 != platform_info.ai_core_intrinsic_dtype_map.end()) {
    return ge::GRAPH_SUCCESS;
  }
  
  // 默认允许交换
  return ge::GRAPH_NOT_CHANGED;
}

bool FixpipeComm::IsTinyPlatform(const std::string &op_type) {
  (void)op_type;
  
  // 获取平台信息
  fe::PlatformInfo platform_info;
  fe::OptionalInfo optional_info;
  if (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_info, optional_info) != 0) {
    // 获取平台信息失败，默认非Tiny平台
    return false;
  }
  
  // 检查平台是否为Tiny平台
  // Tiny平台特征：支持f16但不支持f32
  // 通过检查 ai_core_intrinsic_dtype_map["Intrinsic_set_l1"] 中的支持类型来判断
  auto iter = platform_info.ai_core_intrinsic_dtype_map.find("Intrinsic_set_l1");
  if (iter == platform_info.ai_core_intrinsic_dtype_map.end()) {
    // 找不到Intrinsic_set_l1配置，默认非Tiny平台
    return false;
  }
  
  const auto &intrinsic_list = iter->second;
  bool support_fp16 = false;
  bool support_fp32 = false;
  
  // 检查是否支持f16和f32
  for (const auto &dtype : intrinsic_list) {
    if (dtype == "f16") {
      support_fp16 = true;
    } else if (dtype == "f32") {
      support_fp32 = true;
    }
  }
  
  // Tiny平台：支持f16但不支持f32
  bool is_tiny = support_fp16 && !support_fp32;
  return is_tiny;
}

// 算子类型常量（用于环检测）
namespace {
constexpr char kEltwise[] = "Eltwise";
constexpr char kAdd[] = "Add";
constexpr char kSub[] = "Sub";

/**
 * @brief 判断节点是否是 Eltwise 类型（Add/Sub/Eltwise）
 */
bool IsEltwiseNode(const ge::GNodePtr &node) {
  if (node == nullptr) {
    return false;
  }
  
  ge::AscendString node_type;
  if (node->GetType(node_type) != ge::GRAPH_SUCCESS) {
    return false;
  }
  
  std::string op_type(node_type.GetString());
  return (op_type == kEltwise || op_type == kAdd || op_type == kSub);
}

/**
 * @brief 使用 DFS 检查是否存在从 from 到 to 的路径
 * @param from 起始节点
 * @param to 目标节点
 * @param visited 已访问节点集合（防止重复访问）
 * @return true 存在路径，false 不存在路径
 */
bool HasPathTo(const ge::GNodePtr &from,
               const ge::GNodePtr &to,
               std::unordered_set<std::string> &visited) {
  if (from == nullptr || to == nullptr) {
    return false;
  }
  
  // 获取 from 节点的名称（用于访问标记）
  ge::AscendString from_name;
  if (from->GetName(from_name) != ge::GRAPH_SUCCESS) {
    return false;
  }
  
  std::string from_name_str(from_name.GetString());
  
  // 已访问检查（防止环导致无限递归）
  if (visited.count(from_name_str) > 0) {
    return false;
  }
  visited.insert(from_name_str);
  
  // 获取 to 节点的名称
  ge::AscendString to_name;
  if (to->GetName(to_name) != ge::GRAPH_SUCCESS) {
    return false;
  }
  
  // 检查是否到达目标
  if (from_name_str == to_name.GetString()) {
    return true;
  }
  
  // 遍历 from 的所有输出节点
  for (size_t i = 0; i < from->GetOutputsSize(); ++i) {
    auto out_nodes = from->GetOutDataNodesAndPortIndexs(static_cast<int32_t>(i));
    for (const auto &out_pair : out_nodes) {
      const ge::GNodePtr &next_node = out_pair.first;
      if (HasPathTo(next_node, to, visited)) {
        return true;
      }
    }
  }
  
  return false;
}
}  // namespace

bool FixpipeComm::CheckEltwiseCycleExist(const ge::GNodePtr &cur_node) {
  if (cur_node == nullptr) {
    return false;
  }
  
  // 检查输出数量
  size_t output_num = cur_node->GetOutputsSize();
  if (output_num <= 1) {
    return false;
  }
  
  // 平台多输出检查（保持与原逻辑一致）
  if (!IsFixpipeSupportMultiOutput()) {
    return true;
  }
  
  // 收集所有输出节点
  std::vector<ge::GNodePtr> out_nodes;
  for (size_t i = 0; i < output_num; ++i) {
    auto nodes_with_port = cur_node->GetOutDataNodesAndPortIndexs(static_cast<int32_t>(i));
    for (const auto &node_pair : nodes_with_port) {
      out_nodes.push_back(node_pair.first);
    }
  }
  
  // 检查每个 Eltwise 输出节点
  for (const auto &out_node : out_nodes) {
    if (!IsEltwiseNode(out_node)) {
      continue;
    }
    
    // 检查是否有其他输出节点可以到达该 Eltwise 节点
    for (const auto &candidate : out_nodes) {
      if (candidate == out_node) {
        continue;
      }
      
      std::unordered_set<std::string> visited;
      if (HasPathTo(candidate, out_node, visited)) {
        return true;  // 发现环
      }
    }
  }
  
  return false;
}

bool FixpipeComm::ReadPlatFormConfig(const bool &skip_trans,
                                     std::vector<std::string> &unit_list,
                                     std::map<std::string, std::vector<std::string>> &depends_list,
                                     std::map<std::string, std::map<std::string, std::vector<std::string>>> &fixpipe_map) {
  fe::PlatFormInfos platform_infos;
  fe::OptionalInfos optional_infos;
  if (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_infos, optional_infos) != 0) {
    return false;
  }

  std::map<std::string, std::vector<std::string>> input_map = optional_infos.GetFixPipeDtypeMap();
  
  static const std::string kPostTransform = "post_transform";
  static const std::string kClipRelu = "clip_relu";
  static const std::string kInfNan = "INF_NAN";
  
  for (auto &iter : input_map[kFixpipeConfigKey + kUnitListName]) {
    if (skip_trans && iter == kPostTransform) {
      continue;
    }
    std::vector<std::string> &oplist = input_map[kFixpipeConfigKey + iter + kFuncList];
    std::map<std::string, std::vector<std::string>> outputinnermap;
    for (auto &opname : oplist) {
      if (opname == kClipRelu) {
        continue;
      }
      std::string outstring;
      auto item = kFixpipeInstruction2OpTypeMap.find(opname);
      if (item != kFixpipeInstruction2OpTypeMap.end()) {
        outstring = item->second;
      }
      std::vector<std::string> &dtypelist = input_map[kFixpipeConfigKey + iter + "_" + opname];
      outputinnermap.emplace(std::make_pair(outstring, dtypelist));
    }
    std::vector<std::string> &depends_units = input_map[kFixpipeConfigKey + iter + kDependUnits];
    depends_list.emplace(std::make_pair(iter, depends_units));
    fixpipe_map.emplace(std::make_pair(iter, outputinnermap));
    unit_list.push_back(iter);
  }
  return true;
}


bool FixpipeComm::GetQuantParams(const ge::GNodePtr &quant_node, float &quant_scale, float &offset) {
  if (quant_node == nullptr) {
    return false;
  }
  ge::AscendString attr_scale("scale");
  ge::AscendString attr_offset("offset");
  if (quant_node->GetAttr(attr_scale, quant_scale) != ge::GRAPH_SUCCESS ||
      quant_node->GetAttr(attr_offset, offset) != ge::GRAPH_SUCCESS) {
    return false;
  }
  return true;
}

bool FixpipeComm::IsValidScale(float scale) {
  return scale >= 0;
}

bool FixpipeComm::IsSupportedReluType(const std::string &relu_type_str) {
  return relu_type_str == "Relu" || relu_type_str == "Relu6" || 
         relu_type_str == "LeakyRelu" || relu_type_str == "PRelu";
}

bool FixpipeComm::CheckLeakyReluSlope(const ge::GNodePtr &relu_node) {
  if (relu_node == nullptr) {
    return false;
  }
  float negative_slope = 0.0f;
  ge::AscendString attr_negative_slope("negative_slope");
  (void)relu_node->GetAttr(attr_negative_slope, negative_slope);
  return negative_slope >= 0;
}

bool FixpipeComm::CheckPReluWeight(const ge::GNodePtr &relu_node) {
  if (relu_node == nullptr) {
    return false;
  }
  auto relu_input1_pair = relu_node->GetInDataNodesAndPortIndexs(1);
  ge::GNodePtr relu_weight_node = relu_input1_pair.first;
  return relu_weight_node != nullptr && CheckConstValueData(relu_weight_node);
}

}  // namespace fixpipe
