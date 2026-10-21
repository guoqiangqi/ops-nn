/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BN_TRAINING_REDUCE_TAILA_CANDIDATE_H_
#define BN_TRAINING_REDUCE_TAILA_CANDIDATE_H_

#include "kernel_operator.h"
#include "simt_api/common_functions.h"
#include "bn_training_reduce_taila_candidate_core.h"

namespace NsBNTrainingReduce {
constexpr uint32_t kExperimentalTailAThreads = 1024U;

template <typename T>
__simt_vf__ __aicore__ __launch_bounds__(kExperimentalTailAThreads) inline void ExperimentalTailAVf(
    const __gm__ T* input, __gm__ float* sum, __gm__ float* squareSum, uint64_t reduction, uint64_t channels,
    uint32_t coreIdx, uint32_t activeCores)
{
    if (coreIdx >= activeCores) {
        return;
    }
    const uint64_t first = static_cast<uint64_t>(coreIdx) + static_cast<uint64_t>(threadIdx.x) * activeCores;
    const uint64_t step = static_cast<uint64_t>(kExperimentalTailAThreads) * activeCores;
    for (uint64_t c = first; c < channels; c += step) {
        ExperimentalTailAAccumulateChannel(input, sum, squareSum, reduction, channels, c);
    }
}

template <typename T, bool templateType, bool isEmptyTensor, bool isTailR, bool isDeterministic>
__aicore__ inline bool TryRunExperimentalTailA(GM_ADDR x, GM_ADDR sum, GM_ADDR squareSum,
                                               const BNTrainingReduceTilingData& td)
{
    if (!ExperimentalTailARouteEligible<templateType, isEmptyTensor, isTailR, isDeterministic>(td)) {
        return false;
    }
    const uint32_t coreIdx = AscendC::GetBlockIdx();
    if (coreIdx < static_cast<uint32_t>(td.usedCoreNum)) {
        asc_vf_call<ExperimentalTailAVf<T>>(
            dim3(kExperimentalTailAThreads), reinterpret_cast<const __gm__ T*>(x), reinterpret_cast<__gm__ float*>(sum),
            reinterpret_cast<__gm__ float*>(squareSum), static_cast<uint64_t>(td.axisShape[1]),
            static_cast<uint64_t>(td.axisShape[2]), coreIdx, static_cast<uint32_t>(td.usedCoreNum));
    }
    // Same flags/TD on every block; all return before any old workspace,
    // kernel/TPipe construction, InitGroup/GetUserWorkspace or SyncAll.
    return true;
}
} // namespace NsBNTrainingReduce
#endif
