/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef _FUSED_QUANT_MAT_MUL_TILING_DEF_H_
#define _FUSED_QUANT_MAT_MUL_TILING_DEF_H_

#include "kernel_tiling/kernel_tiling.h"
#include "../quant_batch_matmul_v3/quant_batch_matmul_v3_kernel_tiling_data.h"
#include "arch35/fused_quant_mat_mul_tiling_data.h"

#define __aicore__

constexpr uint16_t MAX_TENSOR_CONT = 256;
constexpr uint16_t MAX_CORE_CONT = 64;

inline void InitFusedQuantMatmulTilingData(uint8_t* tiling, QuantBatchMatmulV3TilingData* const_data)
{
    memcpy(const_data, tiling, sizeof(QuantBatchMatmulV3TilingData));
}

#define GET_TILING_DATA(tiling_data, tiling_arg)                                       \
    QuantBatchMatmulV3TilingData tiling_data;                                                 \
    InitFusedQuantMatmulTilingData(tiling_arg, &tiling_data)

inline void InitFusedQuantMatmulTilingData4Swiglu(uint8_t* tiling, FusedQuantMatmulSwigluTilingData* const_data)
{
    memcpy(const_data, tiling, sizeof(FusedQuantMatmulSwigluTilingData));
}

#define GET_TILING_DATA_WITH_STRUCT(tiling_struct, tiling_data, tiling_arg)                                       \
    tiling_struct tiling_data;                                                 \
    InitFusedQuantMatmulTilingData4Swiglu(tiling_arg, &tiling_data)

#endif  // _FUSED_QUANT_MAT_MUL_TILING_DEF_H_