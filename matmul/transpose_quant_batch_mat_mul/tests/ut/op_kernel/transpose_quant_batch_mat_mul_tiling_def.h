/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef _TRANSPOSE_QUANT_BATCH_MAT_MUL_TILING_DEF_H_
#define _TRANSPOSE_QUANT_BATCH_MAT_MUL_TILING_DEF_H_

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"
#include "stub_fun.h"
#include "kernel_operator.h"
#include "../mat_mul_v3/arch35/mat_mul_tiling_data.h"

#ifndef __biasbuf__
#define __biasbuf__
#endif

using float8_e4m3_t = fp8_e4m3fn_t;
using float8_e5m2_t = fp8_e5m2_t;
using float4_e1m2x2_t = fp4x2_e1m2_t;
using float4_e2m1x2_t = fp4x2_e2m1_t;
using float8_e8m0_t = fp8_e8m0_t;

// copy_gm_to_cbuf_v2 9参数重载 (带 cache_mode 参数)
// CANN stub_fun.h 只提供了 8 参数版本，tensor_api 的 asc_copy_gm2l1_impl 需要此重载
#ifndef COPY_GM_TO_CBUF_V2_WITH_CACHE_MODE
#define COPY_GM_TO_CBUF_V2_WITH_CACHE_MODE
inline void copy_gm_to_cbuf_v2(void* dst, void* src, uint8_t sid, uint32_t n_burst, uint32_t len_burst,
                               uint8_t pad_func_mode, uint8_t cache_mode, uint64_t src_stride, uint32_t dst_stride)
{}
#endif

#ifndef POS_LOWEST
constexpr int32_t POS_LOWEST = 0;
#endif

#ifndef POS_HIGHEST
constexpr int32_t POS_HIGHEST = 1;
#endif

template <class A_TYPE, class B_TYPE, class SCALE_TYPE, class C_TYPE, class BIAS_TYPE, class aLayout, class bLayout,
          class cLayout, uint64_t = 0, uint64_t = 0, uint64_t = 0>
inline void TqbmmMxTensorApiKernel(int, int, int, int, int, int, int)
{}

inline void InitTqbmmTilingData(void* tiling, void* const_data)
{
    memcpy(const_data, tiling, sizeof(BatchMatMulV3TilingData));
}

#define REGISTER_TILING_DEFAULT(tiling_struct)
#define GET_TILING_DATA(tiling_data, tiling_arg) \
    BatchMatMulV3TilingData tiling_data;         \
    InitTqbmmTilingData(tiling_arg, &tiling_data);
#endif
