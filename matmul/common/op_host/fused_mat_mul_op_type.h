/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "fused_mat_mul_impl.h"

#if (defined(__NPU_ARCH__) &&                                                                           \
     (__NPU_ARCH__ == 2201 || __NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)) || \
    __FIXED_POINT_ONLY_CUBE_TO_L0C__
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && !__FIXED_POINT_ONLY_CUBE_TO_L0C__
template <int LOADMODE, int SPLITCOREMODE, int FIXOPTI, int MIXND2NZ, int SPECIALOPT, int FP32ADDMM, int IS_BATCH,
          int BMM_L1_FULL, int BMM_MULTI, int BMM_LOAD, int BMM_OUT, int BMM_MIX>
#else
template <int8_t API_LEVEL, int8_t TRANS_MODEL, int8_t BATCH_ITER_MODEL, int8_t MODEL, int8_t FULL_LOAD,
          int8_t L0C2OUT_MODEL, int8_t OPTYPE, int8_t INNER_PRECISE>
#endif
__global__ __aicore__ void fused_mat_mul(GM_ADDR x1GM, GM_ADDR x2GM, GM_ADDR biasGM, GM_ADDR x3GM, GM_ADDR yGM,
                                         GM_ADDR workspaceGM, GM_ADDR tilingGM)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && !__FIXED_POINT_ONLY_CUBE_TO_L0C__
    FusedMatMulA2<LOADMODE, SPLITCOREMODE, FIXOPTI, MIXND2NZ, SPECIALOPT, FP32ADDMM, IS_BATCH, BMM_L1_FULL, BMM_MULTI,
                  BMM_LOAD, BMM_OUT, BMM_MIX>(x1GM, x2GM, biasGM, x3GM, yGM, workspaceGM, tilingGM);
#else
    FusedMatMulArch35<API_LEVEL, TRANS_MODEL, BATCH_ITER_MODEL, MODEL, FULL_LOAD, L0C2OUT_MODEL, OPTYPE, INNER_PRECISE>(
        x1GM, x2GM, biasGM, x3GM, yGM, workspaceGM, tilingGM);
#endif
}
#endif
#pragma once

#include <string_view>

namespace optiling {
inline bool IsFusedMatMulOp(const char* opType)
{
    if (opType == nullptr) {
        return false;
    }
    const std::string_view type(opType);
    return type == "FusedMatMul" || type == "FusedBatchMatMul";
}
} // namespace optiling
