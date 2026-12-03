/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "utils/init_global_memory.h"
#include "arch35/group_norm_regbase_welford.h"
#include "arch35/group_norm_regbase_two_pass.h"
#include "arch35/group_norm_regbase_two_pass_generalized.h"
#include "arch35/group_norm_regbase_welford_generalized.h"

namespace {
#define TILINGKEY_WELFORD_PERF 1100
#define TILINGKEY_TWOPASS_PERF 1110
#define TILINGKEY_WELFORD_GENERALIZED 1120
#define TILINGKEY_TWOPASS_GENERALIZED 1130
#define TILINGKEY_EMPTY 1140

template <typename T>
__aicore__ inline void FillEmptyStatistics(GM_ADDR mean, GM_ADDR variance, uint64_t numStats, uint64_t tileSize)
{
    AscendC::TPipe pipe;
    AscendC::GlobalTensor<T> meanGm;
    AscendC::GlobalTensor<T> varianceGm;
    meanGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(mean));
    varianceGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(variance));
    const uint64_t stride = tileSize * AscendC::GetBlockNum();
    for (uint64_t offset = tileSize * AscendC::GetBlockIdx(); offset < numStats; offset += stride) {
        uint64_t count = numStats - offset < tileSize ? numStats - offset : tileSize;
        auto meanTile = meanGm[offset];
        auto varianceTile = varianceGm[offset];
        AscendC::Fill(meanTile, count, static_cast<T>(0));
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Fill(varianceTile, count, static_cast<T>(__builtin_nanf("")));
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}
} // namespace

extern "C" __global__ __aicore__ void group_norm(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean,
                                                 GM_ADDR variance, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    // 根据tiling key分派全载或分块归约模板。
    if (TILING_KEY_IS(TILINGKEY_EMPTY)) {
        FillEmptyStatistics<DTYPE_X>(mean, variance, tilingData.elemNum, tilingData.processSize);
    } else if (TILING_KEY_IS(TILINGKEY_WELFORD_PERF)) {
        GroupNorm::GroupNormWelford<DTYPE_X, DTYPE_X> op;
        op.Init(x, gamma, beta, y, mean, variance, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(TILINGKEY_TWOPASS_PERF)) {
        GroupNorm::GroupNormTwoPass<DTYPE_X, DTYPE_X> op;
        op.Init(x, gamma, beta, y, mean, variance, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(TILINGKEY_WELFORD_GENERALIZED)) {
        GroupNorm::GroupNormWelfordGeneralized<DTYPE_X, DTYPE_X> op;
        op.Init(x, gamma, beta, y, mean, variance, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(TILINGKEY_TWOPASS_GENERALIZED)) {
        GroupNorm::GroupNormTwoPassGeneralized<DTYPE_X, DTYPE_X> op;
        op.Init(x, gamma, beta, y, mean, variance, &tilingData);
        op.Process();
    }
}
