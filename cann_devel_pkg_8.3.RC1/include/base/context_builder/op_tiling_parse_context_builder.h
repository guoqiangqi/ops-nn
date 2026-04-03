/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef METADEF_INC_EXTERNAL_BASE_CONTEXT_BUILDER_TILING_PARSE_CONTEXT_BUILDER_H_
#define METADEF_INC_EXTERNAL_BASE_CONTEXT_BUILDER_TILING_PARSE_CONTEXT_BUILDER_H_
#include <memory>
#include <vector>
#include "base/context_builder/context_holder.h"
#include "base/context_builder/op_info.h"
#include "exe_graph/runtime/continuous_vector.h"
#include "exe_graph/runtime/tiling_parse_context.h"

namespace gert {
class ContextBuilderImpl;
/**
 * @brief TilingContextBuilder类用于构建算子执行上下文，包含Op信息、编译信息、平台信息、tiling数据、workspace内存等。
 * @note TilingContextBuilder类的实例化对象用于构造算子执行上下文。
 */
class OpTilingParseContextBuilder {
 public:
  OpTilingParseContextBuilder();
  ~OpTilingParseContextBuilder();
  /**
    * @brief 获取当前Op的信息
    * @return OpInfo对象的引用
    */
  OpInfo &MutableOpInfo();
  /**
    * @brief 设置Op的compileJson指针
    * @note 设置的所有输入数据类型，所有权归调用者管理，调用者需要保证输入指针生命周期指针长于Build产生的ContextHolder对象
    * @param compile_json 编译信息json文件指针
    * @return TilingContextBuilder对象用于链式调用
    */
  OpTilingParseContextBuilder &CompiledJson(const ge::char_t *compiled_json);
  /**
    * @brief 设置Op的compileInfo指针
    * @note 设置的所有输入数据类型，所有权归调用者管理，调用者需要保证输入指针生命周期指针长于Build产生的ContextHolder对象
    * @param compile_info 编译信息指针
    * @return TilingContextBuilder对象用于链式调用
    */
  OpTilingParseContextBuilder &CompileInfo(const void *compile_info);
  /**
   * @brief 设置Op的平台信息
   * @note 设置的所有输入数据类型，所有权归调用者管理，调用者需要保证输入指针生命周期指针长于Build产生的ContextHolder对象
   * @param platform_info 平台信息指针
   * @return TilingContextBuilder对象用于链式调用
   */
  OpTilingParseContextBuilder &PlatformInfo(const void *platform_info);
  /**
    * @brief 构建TilingContext对象
    * @return ContextHolder对象，包含TilingContext指针
    */
  ContextHolder<TilingParseContext> Build();

 private:
  std::unique_ptr<ContextBuilderImpl> impl_;
};
}  // namespace gert
#endif  // METADEF_INC_EXTERNAL_BASE_CONTEXT_BUILDER_TILING_PARSE_CONTEXT_BUILDER_H_