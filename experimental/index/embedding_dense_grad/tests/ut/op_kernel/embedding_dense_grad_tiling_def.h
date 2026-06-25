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
 * \file embedding_dense_grad_tiling_def.h
 * \brief kernel UT 用 tiling 定义：复用真实 op_kernel 的平铺结构体，
 *        提供 CPU 模型版 GET_TILING_DATA_WITH_STRUCT（memcpy），并标记 __CCE_UT_TEST__
 *        （kernel 入口据此跳过 REGISTER_TILING_DEFAULT —— 该宏在 CPU 模型展开非法）。
 */

#ifndef __EMBEDDING_DENSE_GRAD_TILING_DEF_H__
#define __EMBEDDING_DENSE_GRAD_TILING_DEF_H__

#include <cstdint>
#include <cstring>
#include "kernel_tiling/kernel_tiling.h"
#include "embedding_dense_grad_tiling_data.h"

#define __CCE_UT_TEST__

template <typename T>
inline void InitTilingData(uint8_t* tiling, T* const_data)
{
    memcpy(const_data, tiling, sizeof(T));
}

#define GET_TILING_DATA_WITH_STRUCT(tiling_struct, tiling_data, tiling_arg) \
    tiling_struct tiling_data;                                              \
    InitTilingData<tiling_struct>(tiling_arg, &tiling_data)

#endif // __EMBEDDING_DENSE_GRAD_TILING_DEF_H__
