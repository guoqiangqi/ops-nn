/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef METADEF_INC_EXTERNAL_BASE_CONTEXT_BUILDER_INFER_SHAPE_CTX_BUILDER_H_
#define METADEF_INC_EXTERNAL_BASE_CONTEXT_BUILDER_INFER_SHAPE_CTX_BUILDER_H_
#include <memory>
#include <vector>
#include "base/context_builder/op_info.h"
#include "base/context_builder/context_holder.h"
#include "exe_graph/runtime/tensor.h"
#include "exe_graph/runtime/infer_shape_context.h"

namespace gert {
class ContextBuilderImpl;
class OpInferShapeContextBuilder {
 public:
  OpInferShapeContextBuilder();
  ~OpInferShapeContextBuilder();
  /**
    * @brief 获取当前Op的信息
    * @return OpInfo对象的引用
    */
  OpInfo &MutableOpInfo();
  /**
    * @brief 设置context的input_values，values承载的类型为gert::Tensor*的指针数组
    * @note 对于数据依赖的算子，Tensor中的TensorData是需要有Host地址的正确值；对于非数据依赖算子，Tensor的TensorData应该为空指针
    * @note 设置的所有输入数据类型，所有权归调用者管理，调用者需要保证输入指针生命周期指针长于Build产生的ContextHolder对象
    * @param inputs 输入指针数组
    * @return InferShapeContextBuilder对象用于链式调用
    */
  OpInferShapeContextBuilder &InputTensors(const std::vector<gert::Tensor *> &inputs);

  /**
    * @brief 设置context的output_values，values承载的类型为gert::StorageShape*的指针数组
    * @note 设置的所有输入数据类型，所有权归调用者管理，调用者需要保证输入指针生命周期指针长于Build产生的ContextHolder对象
    * @param outputs 输出指针数组
    * @return InferShapeContextBuilder对象用于链式调用
    */
  OpInferShapeContextBuilder &OutputShapes(const std::vector<gert::StorageShape *> &outputs);

  /**
    * @brief 构建InferShapeContext对象
    * @return 返回一个ContextHolder对象，包含InferShapeContext指针
    */
  ContextHolder<InferShapeContext> Build();

 private:
  std::unique_ptr<ContextBuilderImpl> impl_;
};
}  // namespace gert
#endif  // METADEF_INC_EXTERNAL_BASE_CONTEXT_BUILDER_INFER_SHAPE_CTX_BUILDER_H_
