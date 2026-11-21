/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file foreach_exp_tiling_data.h
 * \brief tiling data struct for foreach_exp
 */

#ifndef FOREACH_EXP_TILING_DATA_H
#define FOREACH_EXP_TILING_DATA_H

constexpr int32_t FOREACH_EXP_MAX_TENSOR_NUM = 256;

// prefix 放在结构体最前面，使其在 GM 中的地址就是 tiling 指针本身（SIMT 侧按 GM 直接读取）。
// prefix[i] = 前 i 张 tensor 的元素总数（prefix[0] = 0，prefix[tensorCount] = totalElements）。
struct ForeachExpTilingData {
    int64_t prefix[FOREACH_EXP_MAX_TENSOR_NUM + 1] = {0};
    int32_t needCoreNum = 0;
    int32_t tensorCount = 0;
    int64_t totalElements = 0;
    int32_t tileElements = 0;
};

#endif // FOREACH_EXP_TILING_DATA_H
