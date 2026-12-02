/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QUANT_BATCH_MATMUL_V3_TILING_DEF_H
#define QUANT_BATCH_MATMUL_V3_TILING_DEF_H

#include <cstdint>
#include <cstring>

#include "kernel_tiling/kernel_tiling.h"
#include "quant_batch_matmul_v3_kernel_tiling_data.h"

#if defined(ASCENDC_CPU_DEBUG) && defined(__CCE_KT_TEST__) && __CCE_AICORE__ == 310
#include "blaze_cpu_local_memory.h"
#endif

constexpr uint16_t MAX_TENSOR_CONT = 256;
constexpr uint16_t MAX_CORE_CONT = 64;

template <typename T>
inline void InitQuantBatchMatmulV3TilingData(uint8_t* tiling, T* const_data)
{
    memcpy(const_data, tiling, sizeof(T));
}

#define GET_TILING_DATA(tiling_data, tiling_arg) \
    QuantBatchMatmulV3TilingData tiling_data;    \
    InitQuantBatchMatmulV3TilingData(tiling_arg, &tiling_data)

#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
#define GET_TILING_DATA_WITH_STRUCT(tiling_struct, tiling_data, tiling_arg) \
    tiling_struct tiling_data;                                              \
    InitQuantBatchMatmulV3TilingData(tiling_arg, &tiling_data);
#else
#define GET_TILING_DATA_WITH_STRUCT(tiling_struct, tiling_data, tiling_arg) GET_TILING_DATA(tiling_data, tiling_arg)
#endif
#endif // QUANT_BATCH_MATMUL_V3_TILING_DEF_H
