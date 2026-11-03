/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// ascend950(arch35) kernel UT 的独立源目录占位 tiling def：本目录用例直接包含
// op_kernel/arch35 的真实 tiling 数据头与 kernel 实现，无需 ut.cmake 注入或生成 tiling 宏；
// 此文件存在时 ut.cmake 固定 -include 本文件（并跳过 tiling 头生成器），空内容即足够。
#ifndef INPLACE_SCATTER_ADD_ARCH35_TILING_DEF_H_
#define INPLACE_SCATTER_ADD_ARCH35_TILING_DEF_H_

#endif // INPLACE_SCATTER_ADD_ARCH35_TILING_DEF_H_
