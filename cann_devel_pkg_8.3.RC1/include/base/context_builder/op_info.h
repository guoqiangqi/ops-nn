/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef METADEF_INC_EXTERNAL_BASE_CONTEXT_BUILDER_OP_INFO_H_
#define METADEF_INC_EXTERNAL_BASE_CONTEXT_BUILDER_OP_INFO_H_
#include <memory>
#include "graph/types.h"
#include "exe_graph/runtime/storage_shape.h"
#include "exe_graph/runtime/shape.h"
#include "graph/ascend_string.h"
using namespace ge;
namespace gert {
struct OpInfoImpl;
class OpInfoBuilder;
/**
 * @brief OpInfo类用于描述算子信息，包括算子类型、名称、输入输出个数、输入输出Tensor信息等。
 * @note OpInfo类的实例化对象用于构造算子执行上下文
*/
class OpInfo {
 public:
  OpInfo();
  ~OpInfo();
  /**
    * @brief 设置OpType，用作构造context的输入
    * @param op_type Op的类型
    * @return OpInfo对象用于链式调用
    */
  OpInfo &OpType(const AscendString &op_type);
  /**
    * @brief 设置OpName，用作构造context的输入
    * @param op_name Op的名称
    * @return OpInfo对象用于链式调用
    */
  OpInfo &OpName(const AscendString &op_name);
  /**
    * @brief 设置Op输入输出个数，用作构造context的输入, 默认每个输入输出的实例个数为1
    * @param input_num 输入个数
    * @param output_num 输出个数
    * @attention 此接口与IOInstanceNum接口互斥。仅需调用2种接口的一种即可。
    * @return OpInfo对象用于链式调用
    */
  OpInfo &IONum(size_t input_num, size_t output_num);
  /**
    * @brief 当输入实例个数不为1时，需要设置Op每个输入的实例个数，用作构造context的输入。
    * @note 当算子存在dynamic input类型输入时，对应input的instance_num可以设置为大于1的值
    * @param input_instance_num 每个输入的实例个数
    * @param output_instance_num 每个输出的实例个数
    * @attention 此接口与IONum接口互斥。仅需调用2种接口的一种即可。
    * @return OpInfo对象用于链式调用
    */
  OpInfo &IOInstanceNum(const std::vector<uint32_t> &input_instance_num, const std::vector<uint32_t> &output_instance_num);
  /**
    * @brief 用作构造KernelRunContext,InferShapeContext,InferDataTypeContext,InferShapeRangeContext时设置Op输入的Tensor信息
    * @param index 输入的索引
    * @param dtype 输入Tensor的数据类型
    * @param origin_format 输入Tensor的原始格式
    * @param storage_format 输入Tensor的存储格式
    * @param shape 输入Tensor的shape
    * @return OpInfo对象用于链式调用
    */
  OpInfo &SetInputTd(size_t index, ge::DataType dtype, ge::Format origin_format, ge::Format storage_format,
                     const gert::StorageShape &shape = {});
  /**
    * @brief 用作构造KernelRunContext,InferShapeContext,InferDataTypeContext,InferShapeRangeContext时设置Op输出的Tensor信息
    * @param index 输出的索引
    * @param dtype 输出Tensor的数据类型
    * @param origin_format 输出Tensor的原始格式
    * @param storage_format 输出Tensor的存储格式
    * @param shape 输出Tensor的shape
    * @return OpInfo对象用于链式调用
    */
  OpInfo &SetOutputTd(size_t index, ge::DataType dtype, ge::Format origin_format, ge::Format storage_format,
                      const gert::StorageShape &shape = {});
  /**
    * @brief 设置Op的属性信息，用作构造context的输入
    * @param attr_name 属性名称
    * @param attr 属性值
    * @return OpInfo对象用于链式调用
    */
  OpInfo &Attr(const AscendString &attr_name, bool attr);
  OpInfo &Attr(const AscendString &attr_name, int64_t attr);
  OpInfo &Attr(const AscendString &attr_name, float attr);
  OpInfo &Attr(const AscendString &attr_name, const AscendString &attr);
  OpInfo &Attr(const AscendString &attr_name, const std::vector<bool> &attr);
  OpInfo &Attr(const AscendString &attr_name, const std::vector<int64_t> &attr);
  OpInfo &Attr(const AscendString &attr_name, const std::vector<float> &attr);
  OpInfo &Attr(const AscendString &attr_name, const std::vector<AscendString> &attr);
  OpInfo &Attr(const AscendString &attr_name, const std::vector<std::vector<int64_t>> &attr);

 private:
  std::shared_ptr<OpInfoImpl> impl_;
  friend class OpInfoHelper;
};
}  // namespace gert
#endif  // METADEF_INC_EXTERNAL_BASE_CONTEXT_BUILDER_OP_INFO_H_