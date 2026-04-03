/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef METADEF_INC_EXTERNAL_BASE_CONTEXT_BUILDER_TILING_CONTEXT_BUILDER_H_
#define METADEF_INC_EXTERNAL_BASE_CONTEXT_BUILDER_TILING_CONTEXT_BUILDER_H_
#include <memory>
#include <vector>
#include "base/context_builder/context_holder.h"
#include "base/context_builder/op_info.h"
#include "exe_graph/runtime/tiling_context.h"

namespace gert {
class ContextBuilderImpl;
class TilingData;
/**
 * @brief TilingContextBuilder类用于构建算子执行上下文，包含Op信息、编译信息、平台信息、tiling数据、workspace内存等。
 * @note TilingContextBuilder类的实例化对象用于构造算子执行上下文。
 */
class OpTilingContextBuilder {
 public:
  OpTilingContextBuilder();
  ~OpTilingContextBuilder();
  /**
    * @brief 获取当前Op的信息
    * @return OpInfo对象的引用
    */
  OpInfo &MutableOpInfo();
  /**
    * @brief 设置Op的compileInfo指针
    * @note 设置的所有输入数据类型，所有权归调用者管理，调用者需要保证输入指针生命周期指针长于Build产生的ContextHolder对象
    * @param compile_info 编译信息指针
    * @return TilingContextBuilder对象用于链式调用
    */
  OpTilingContextBuilder &CompileInfo(const void *compile_info);
  /**
    * @brief 设置Op的平台信息
    * @note 设置的所有输入数据类型，所有权归调用者管理，调用者需要保证输入指针生命周期指针长于Build产生的ContextHolder对象
    * @param platform_info 平台信息指针
    * @return TilingContextBuilder对象用于链式调用
    */
  OpTilingContextBuilder &PlatformInfo(const void *platform_info);

  /**
    * @brief 设置Op的deterministic标志
    * @note 设置的所有输入数据类型，所有权归调用者管理，调用者需要保证输入指针生命周期指针长于Build产生的ContextHolder对象
    * @param deterministic 是否为确定性计算
    * @return TilingContextBuilder对象用于链式调用
    */
  OpTilingContextBuilder &Deterministic(int32_t deterministic);
  /**
    * @brief 设置Op的tilingData指针
    * @note 设置的所有输入数据类型，所有权归调用者管理，调用者需要保证输入指针生命周期指针长于Build产生的ContextHolder对象
    * @param tiling_data 编译信息指针
    * @return TilingContextBuilder对象用于链式调用
    */
  OpTilingContextBuilder &TilingData(const gert::TilingData *tiling_data);
  /**
    * @brief 设置Op的workspace内存指针
    * @note 设置的所有输入数据类型，所有权归调用者管理，调用者需要保证输入指针生命周期指针长于Build产生的ContextHolder对象
    * @param workspace workspace内存指针
    * @return TilingContextBuilder对象用于链式调用
    */
  OpTilingContextBuilder &Workspace(const gert::ContinuousVector *workspace);
  /**
    * @brief 设置context的input_values，values承载的类型为gert::Tensor*的指针数组
    * @note 对于数据依赖的算子，Tensor中的TensorData是需要有Host地址的正确值；对于非数据依赖算子，Tensor的TensorData应该为空指针
    * @note 设置的所有输入数据类型，所有权归调用者管理，调用者需要保证输入指针生命周期指针长于Build产生的ContextHolder对象
    * @param inputs 输入指针数组
    * @return InferShapeContextBuilder对象用于链式调用
    */
  OpTilingContextBuilder &InputTensors(const std::vector<gert::Tensor *> &inputs);
  /**
    * @brief 设置context的output_values，values承载的类型为gert::Tensor*的指针数组
    * @note 对于数据依赖的算子，Tensor中的TensorData是需要有Host地址的正确值；对于非数据依赖算子，Tensor的TensorData应该为空指针
    * @note 设置的所有输入数据类型，所有权归调用者管理，调用者需要保证输入指针生命周期指针长于Build产生的ContextHolder对象
    * @param outputs 输出指针数组
    * @return InferShapeContextBuilder对象用于链式调用
    */
  OpTilingContextBuilder &OutputTensors(const std::vector<gert::Tensor *> &outputs);

  /**
    * @brief 构建TilingContext对象
    * @return ContextHolder对象，包含TilingContext指针
    */
  ContextHolder<TilingContext> Build();

 private:
  std::unique_ptr<ContextBuilderImpl> impl_;
};
}  // namespace gert
#endif  // METADEF_INC_EXTERNAL_BASE_CONTEXT_BUILDER_TILING_CONTEXT_BUILDER_H_