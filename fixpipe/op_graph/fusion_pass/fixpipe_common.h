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

#ifndef FIXPIPE_COMMON_H
#define FIXPIPE_COMMON_H

#include <map>
#include <string>
#include <unordered_set>
#include <vector>
#include "graph/gnode.h"
#include "ge_common/ge_api_types.h"

namespace fixpipe {

using Status = ge::graphStatus;

// 常量定义
extern const std::string kConv2D;
extern const std::string kConv3D;
extern const std::string kConv2DBackpropInputD;
extern const std::string kConv2DBackpropFilterD;
extern const std::string kConv3DBackpropInputD;
extern const std::string kConv3DTransposeD;
extern const std::string kConv2DTranspose;
extern const std::string kConv2DTransposeD;
extern const std::string kDepthwiseConv2D;
extern const std::string kDepthwiseConv2DBackpropFilterD;
extern const std::string kDepthwiseConv2DBackpropInputD;
extern const std::string kDeconvolution;
extern const std::string kMatMul;
extern const std::string kMatMulV2;
extern const std::string kMatMulV3;
extern const std::string kBatchMatMul;
extern const std::string kBatchMatMulV2;
extern const std::string kBatchMatMulV3;
extern const std::string kFullyConnection;
extern const std::string kMerge;

extern const std::string kSupportFixPipeAbility;

// Fixpipe配置相关常量
extern const std::string kRreConv;
extern const std::string kRreAct;
extern const std::string kFixpipeConfigKey;
extern const std::string kUnitListName;
extern const std::string kFuncList;
extern const std::string kDependUnits;

// Fixpipe指令到算子类型映射相关
extern const std::string kRelu;
extern const std::string kRelu6;
extern const std::string kLeakyRelu;
extern const std::string kPRelu;
extern const std::map<std::string, std::string> kFixpipeInstruction2OpTypeMap;

extern const int64_t SHAPE_NUMBER_16;

// 支持的Cube类型列表
extern const std::vector<std::string> kSupportFixpipeCubeTypeVec;
// 支持多输出的Cube类型集合
extern const std::unordered_set<std::string> kSupportMultipleOutputCubeSet;
// MatMul类型集合
extern const std::unordered_set<std::string> kMatMulSet;
// 原子写入Cube类型集合
extern const std::unordered_set<std::string> kAtomicWriteCubeSet;
// MatMul不支持的Fixpipe格式集合
extern const std::unordered_set<ge::Format> kMatmulNotSupportFixpipeFormatSet;
// 支持Fixpipe工具函数的Cube类型列表
extern const std::vector<std::string> kSupportFixpipeUtilFuncCubeTypeVec;

// Fixpipe能力类型枚举
enum class FixpipeAbilityType {
  SupportPostEltwiseBroadcast = 0,
  SupportMultipleOutput = 1,
  UseGmAtomicAdd = 2,
  NodeCantAccess = 3,
  FixpipeAbilityTypeBottom
};

// Fixpipe能力属性类型
using FixpipeAbilityAttr = int64_t;
extern const FixpipeAbilityAttr kNoFixpipeAbility;
extern const FixpipeAbilityAttr kSupportPostEltwiseBroadcast;
extern const FixpipeAbilityAttr kSupportMultipleOutput;
extern const FixpipeAbilityAttr kUseGmAtomicAdd;
extern const FixpipeAbilityAttr kNodeCantAccess;

/**
 * @brief Fixpipe通用工具类
 */
class FixpipeComm {
 public:
  FixpipeComm() = default;
  ~FixpipeComm() = default;

  /**
   * @brief 获取Cube节点对应的Merge节点
   * @param node_ptr Cube节点
   * @return Merge节点，如果不存在则返回nullptr
   */
  static ge::GNodePtr GetMergeNodeByCube(const ge::GNodePtr &node_ptr);

  /**
   * @brief 设置Fixpipe能力属性
   * @param node 目标节点
   * @param fixpipe_ability_type 能力类型
   */
  static void SetFixpipeAbilityAttr(const ge::GNodePtr &node,
                                    const FixpipeAbilityType &fixpipe_ability_type);

  /**
   * @brief 取消设置Fixpipe能力属性
   * @param node 目标节点
   * @param fixpipe_ability_type 能力类型
   */
  static void UnSetFixpipeAbilityAttr(const ge::GNodePtr &node,
                                      const FixpipeAbilityType &fixpipe_ability_type);

  /**
   * @brief 检查Fixpipe能力属性
   * @param node 目标节点
   * @param fixpipe_ability_type 能力类型
   * @return true表示具有该能力
   */
  static bool CheckFixpipeAbilityAttr(const ge::GNodePtr &node,
                                      const FixpipeAbilityType &fixpipe_ability_type);

  /**
   * @brief 获取平台是否支持多输出
   * @return true表示支持
   */
  static bool IsFixpipeSupportMultiOutput();

  /**
   * @brief 获取Fixpipe工具函数支持标志
   * @param head_node 头节点
   * @return SUCCESS表示支持，NOT_CHANGED表示不支持或获取平台信息失败
   */
  static Status GetFixpipeUtilFuncSupportFlag(const ge::GNodePtr &head_node);

  /**
   * @brief 检查节点的常量值数据
   * @param node 目标节点
   * @return true表示是有效的常量数据
   */
  static bool CheckConstValueData(const ge::GNodePtr &node);

  /**
   * @brief 检查节点的指定输入是否存在对端输出节点
   * @param node 目标节点
   * @param input_index 输入索引
   * @return SUCCESS表示存在
   */
  static Status CheckPeerOutNode(const ge::GNodePtr &node, const uint32_t input_index);

  /**
   * @brief 获取Conv2D和Relu交换禁止标志
   * @param head_node 头节点
   * @return SUCCESS表示禁止交换，NOT_CHANGED表示允许或获取失败
   */
  static Status GetConv2DReluSwapForbiddenFlag(const ge::GNodePtr &head_node);

  /**
   * @brief 检查当前平台是否为Tiny平台
   * @param op_type 算子类型（用于日志）
   * @return true表示是Tiny平台
   * @note Tiny平台特征：支持f16但不支持f32
   */
  static bool IsTinyPlatform(const std::string &op_type);

  /**
   * @brief 检查是否存在 Eltwise 相关的环
   * @param cur_node 当前检查的节点（Dequant 或 Relu）
   * @return true 存在环，false 不存在环
   * @note 等效于原 CheckEltwiseCycleExist，但不依赖 FusionCycleDetector
   */
  static bool CheckEltwiseCycleExist(const ge::GNodePtr &cur_node);

  /**
   * @brief 从平台配置读取Fixpipe配置
   * @param skip_trans 是否跳过Trans相关配置
   * @param unit_list 输出单元列表
   * @param depends_list 输出依赖列表
   * @param fixpipe_map 输出Fixpipe配置映射
   * @return true表示成功
   */
  static bool ReadPlatFormConfig(const bool &skip_trans,
                                 std::vector<std::string> &unit_list,
                                 std::map<std::string, std::vector<std::string>> &depends_list,
                                 std::map<std::string, std::map<std::string, std::vector<std::string>>> &fixpipe_map);

 private:
  static ge::GNodePtr GetMergeNode(const ge::GNodePtr &node_ptr);
  static bool CheckMergeInput(const ge::GNodePtr &merge_node);
  static bool GetSupportDN2NZSoc(bool &support_out2l1_dn2nz);
  static ge::GNodePtr GetConstNode(const ge::GNodePtr &node, uint32_t &depth);
  static bool Judgedata(uint8_t *data, const size_t &data_size, const ge::DataType &data_type);
  template <typename T>
  static bool JudgedataImpl(uint8_t *data, const size_t &data_size);

  /**
   * @brief 检查Quant节点的scale和offset属性
   * @param quant_node Quant节点
   * @param quant_scale 输出scale
   * @param offset 输出offset
   * @return true表示成功
   */
  static bool GetQuantParams(const ge::GNodePtr &quant_node, float &quant_scale, float &offset);

  /**
   * @brief 检查scale是否有效（>=0）
   * @param scale scale值
   * @return true表示有效
   */
  static bool IsValidScale(float scale);

  /**
   * @brief 检查Relu类型是否为支持的类型
   * @param relu_type_str Relu类型字符串
   * @return true表示支持
   */
  static bool IsSupportedReluType(const std::string &relu_type_str);

  /**
   * @brief 检查LeakyRelu的negative_slope属性
   * @param relu_node Relu节点
   * @return true表示检查通过
   */
  static bool CheckLeakyReluSlope(const ge::GNodePtr &relu_node);

  /**
   * @brief 检查PRelu的weight输入
   * @param relu_node Relu节点
   * @return true表示检查通过
   */
  static bool CheckPReluWeight(const ge::GNodePtr &relu_node);
};

}  // namespace fixpipe

#endif  // FIXPIPE_COMMON_H
