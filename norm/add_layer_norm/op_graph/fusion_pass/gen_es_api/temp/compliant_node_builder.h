/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_COMPILER_GRAPH_EAGER_STYLE_GRAPH_BUILDER_COMPLIANT_NODE_BUILDER_H_
#define AIR_CXX_COMPILER_GRAPH_EAGER_STYLE_GRAPH_BUILDER_COMPLIANT_NODE_BUILDER_H_
#include <vector>
#include <string>
#include <utility>
#include <unordered_set>
#include "graph/attr_value.h"
#include "graph/gnode.h"
#include "graph/operator.h"
#include "ge_common/ge_api_types.h"

namespace ge {
/**
 * @brief 从任意类型创建属性值的辅助函数
 * @tparam T 输入类型
 * @param t 输入值
 * @return 创建的属性值对象
 */
template <typename T>
AttrValue CreateFrom(T &&t) {
  AttrValue av;
  av.SetAttrValue(std::forward<T>(t));
  return av;
}

/**
 * @brief 合规节点构建器类，用于构建符合IR规范的图节点
 *
 * 该类提供了流式API来定义节点的IR输入、输出、属性和子图，
 * 确保生成的节点符合图引擎的IR规范要求。
 */
class CompliantNodeBuilder {
 public:
  /**
   * @brief 任意类型操作符类，继承自Operator
   *
   * 提供了对Operator类中IR相关方法的访问，包括动态输入/输出注册、
   * 输入/输出注册、属性注册和子图注册等功能。
   */
  class AnyTypeOperator : public Operator {
   public:
    AnyTypeOperator(const char_t *name, const char_t *type) : Operator(name, type) {}
    using Operator::DynamicInputRegister;
    using Operator::InputRegister;
    using Operator::OptionalInputRegister;

    using Operator::DynamicOutputRegister;
    using Operator::OutputRegister;

    using Operator::AttrRegister;
    using Operator::RequiredAttrWithTypeRegister;

    using Operator::SubgraphRegister;
  };

  /**
   * @brief IR属性类型枚举
   */
  enum IrAttrType {
    kEsAttrRequired,  ///< 必需属性
    kEsAttrOptional   ///< 可选属性
  };

  /**
   * @brief 子图类型枚举
   */
  enum SubgraphType {
    kEsSubgraphStatic,   ///< 静态子图
    kEsSubgraphDynamic,  ///< 动态子图
    kEsSubgraphEnd
  };

  /**
   * @brief IR输入类型枚举
   */
  enum IrInputType {
    kEsIrInputRequired,  ///< 必需输入
    kEsIrInputOptional,  ///< 可选输入
    kEsIrInputDynamic,   ///< 动态输入
    kEsIrInputTypeEnd
  };

  /**
   * @brief IR输出类型枚举
   */
  enum IrOutputType {
    kEsIrOutputRequired,  ///< 必需输出
    kEsIrOutputDynamic,   ///< 动态输出
    kEsIrOutputTypeEnd
  };

  /**
   * @brief IR属性定义结构体
   */
  struct IrAttrDef {
    std::string attr_name;
    IrAttrType ir_attr_type;
    std::string attr_data_type;  // see `kIrAttrTypesMap` in `operator.cc`
    AttrValue attr_default_value;
  };

  /**
   * @brief IR输入定义结构体
   */
  struct IrInputDef {
    std::string name;
    IrInputType ir_input_type;
    std::string symbol_id;
  };

  /**
   * @brief IR输出定义结构体
   */
  struct IrOutputDef {
    std::string name;
    IrOutputType ir_output_type;
    std::string symbol_id;
  };

 public:
  /**
   * @brief 构造函数
   * @param graph 所属的图对象
   */
  explicit CompliantNodeBuilder(ge::Graph *graph) : owner_graph_(graph) {}

  /**
   * @brief 设置操作符类型
   * @param type 操作符类型字符串
   * @return 当前构建器对象的引用，支持链式调用
   */
  CompliantNodeBuilder &OpType(const char_t *type);

  /**
   * @brief 定义IR输入规范
   * @param input_ir_def 输入IR定义向量
   * @return 当前构建器对象的引用，支持链式调用
   */
  CompliantNodeBuilder &IrDefInputs(std::vector<IrInputDef> input_ir_def);

  /**
   * @brief 定义IR输出规范
   * @param output_ir_def 输出IR定义向量
   * @return 当前构建器对象的引用，支持链式调用
   */
  CompliantNodeBuilder &IrDefOutputs(std::vector<IrOutputDef> output_ir_def);

  /**
   * @brief 定义IR属性规范
   * @param attr_ir_def 属性IR定义向量
   * @return 当前构建器对象的引用，支持链式调用
   */
  CompliantNodeBuilder &IrDefAttrs(std::vector<IrAttrDef> attr_ir_def);

  /**
   * @brief 设置节点名称
   * @param name 节点名称
   * @return 当前构建器对象的引用，支持链式调用
   */
  CompliantNodeBuilder &Name(const char_t *name);

  /**
   * @brief 设置动态输入实例数量
   * @param ir_name IR输入名称
   * @param num 实例数量
   * @return 当前构建器对象的引用，支持链式调用
   */
  CompliantNodeBuilder &InstanceDynamicInputNum(const char_t *ir_name, int32_t num);

  /**
   * @brief 设置动态输出实例数量
   * @param ir_name IR输出名称
   * @param num 实例数量
   * @return 当前构建器对象的引用，支持链式调用
   */
  CompliantNodeBuilder &InstanceDynamicOutputNum(const char_t *ir_name, int32_t num);

  /**
   * @brief 设置输出数据类型
   * @param name 输出名称
   * @param data_type 数据类型
   * @return 当前构建器对象的引用，支持链式调用
   */
  CompliantNodeBuilder &InstanceOutputDataType(const char_t *name, ge::DataType data_type);

  /**
   * @brief 设置输出形状
   * @param name 输出名称
   * @param shape 形状向量
   * @return 当前构建器对象的引用，支持链式调用
   */
  CompliantNodeBuilder &InstanceOutputShape(const char_t *name, const std::vector<int64_t> &shape);

  /**
   * @brief 设置输出原始形状
   * @param name 输出名称
   * @param shape 原始形状向量
   * @return 当前构建器对象的引用，支持链式调用
   */
  CompliantNodeBuilder &InstanceOutputOriginShape(const char_t *name, const std::vector<int64_t> &shape);

  /**
   * @brief 设置输出存储形状
   * @param name 输出名称
   * @param shape 存储形状向量
   * @return 当前构建器对象的引用，支持链式调用
   */
  CompliantNodeBuilder &InstanceOutputStorageShape(const char_t *name, const std::vector<int64_t> &shape);

  /**
   * @brief 设置输出格式
   * @param name 输出名称
   * @param format 格式
   * @return 当前构建器对象的引用，支持链式调用
   */
  CompliantNodeBuilder &InstanceOutputFormat(const char_t *name, ge::Format format);

  /**
   * @brief 设置输出原始格式
   * @param name 输出名称
   * @param format 原始格式
   * @return 当前构建器对象的引用，支持链式调用
   */
  CompliantNodeBuilder &InstanceOutputOriginFormat(const char_t *name, ge::Format format);

  /**
   * @brief 设置输出存储格式
   * @param name 输出名称
   * @param format 存储格式
   * @return 当前构建器对象的引用，支持链式调用
   */
  CompliantNodeBuilder &InstanceOutputStorageFormat(const char_t *name, ge::Format format);

  /**
   * @brief 设置子图实例
   * @param name 子图名称
   * @param sub_graphs 子图向量
   * @return 当前构建器对象的引用，支持链式调用
   */
  CompliantNodeBuilder &InstanceSubgraphs(const char_t *name, const std::vector<std::string> &sub_graphs);

  /**
   * @brief 构建并返回图节点
   * @return 构建完成的图节点对象
   */
  ge::GNode Build() const;

 private:
  void RegisterInputs(AnyTypeOperator &op) const;
  void RegisterOutputs(AnyTypeOperator &op) const;
  Status UpdateOutputDescs(AnyTypeOperator &op) const;
  Status RegisterAttrs(AnyTypeOperator &op) const;
  Status RegisterSubgraphs(AnyTypeOperator &op) const;

 private:
  ge::Graph *owner_graph_{nullptr};

  // IR定义相关成员
  std::string type_;
  std::vector<IrInputDef> ir_def_inputs_;
  std::vector<IrOutputDef> ir_def_outputs_;
  std::vector<IrAttrDef> ir_def_attrs_;

  // 实例信息相关成员
  std::string name_;
  std::unordered_map<std::string, int32_t> dynamic_input_ir_names_to_inst_num_;
  std::unordered_map<std::string, int32_t> dynamic_output_ir_names_to_inst_num_;
  std::unordered_map<std::string, TensorDesc> output_names_to_td_;
  std::unordered_map<std::string, std::vector<std::string>> ir_names_to_subgraphs_;
};
}  // namespace ge

#endif  // AIR_CXX_COMPILER_GRAPH_EAGER_STYLE_GRAPH_BUILDER_COMPLIANT_NODE_BUILDER_H_
