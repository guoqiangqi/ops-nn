/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef NN_TENSOR_DESC_WEAK_API_H
#define NN_TENSOR_DESC_WEAK_API_H

#include "graph/tensor.h"
#include "graph/types.h"
#include "version/ge-compiler_version.h"

#if GE_COMPILER_VERSION_NUM >= 90300000U
// TensorDesc origin-dtype 接口的弱镜像（GetOriginDataType/SetOriginDataType 为 9.3.0 新增成员函数，
// GE >=903 宏隔离只保编译不保运行：9.3.0 编出的 so 携带强 undefined 符号，9.2.0 运行库加载即失败）。
// 用 asm 标签把符号钉到 GE 真实导出的 mangled name 上并声明为 weak——
//   9.3.0 运行库：弱引用绑定 libgraph 强定义，正常执行；
//   9.2.0 运行库：符号缺失，解析为 nullptr，调用侧判空降级，插件照常加载。
// 函数名/签名/mangled name 必须与 9.3.0 graph/tensor.h 声明及 nm 输出逐字一致，修改前先用 nm 复核。
extern "C" {
void ge_weak_SetOriginDataType(ge::TensorDesc* /*this*/, ge::DataType)
    __asm__("_ZN2ge10TensorDesc17SetOriginDataTypeENS_8DataTypeE") __attribute__((weak));
ge::DataType ge_weak_GetOriginDataType(const ge::TensorDesc* /*this*/)
    __asm__("_ZNK2ge10TensorDesc17GetOriginDataTypeEv") __attribute__((weak));
}
#endif

#endif // NN_TENSOR_DESC_WEAK_API_H
