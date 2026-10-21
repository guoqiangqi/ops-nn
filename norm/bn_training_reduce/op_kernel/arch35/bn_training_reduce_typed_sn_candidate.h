/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/** Experimental isolated candidate; not a production numerical patch. */
#ifndef BN_TRAINING_REDUCE_TYPED_SN_CANDIDATE_H_
#define BN_TRAINING_REDUCE_TYPED_SN_CANDIDATE_H_

#include "kernel_operator.h"
#include "simt_api/common_functions.h"
#include "bn_training_reduce_typed_sn_candidate_core.h"

namespace NsBNTrainingReduce {

constexpr uint32_t kExperimentalTypedSnThreads = 1024U;

template <typename T>
__simt_vf__ __aicore__ __launch_bounds__(kExperimentalTypedSnThreads) inline void ExperimentalTypedSnVf(
    const __gm__ T* input, __gm__ float* sum, __gm__ float* squareSum, uint64_t nCount, uint64_t channels,
    uint64_t spatial, uint32_t coreIdx, uint32_t activeCores)
{
    if (coreIdx >= activeCores) {
        return;
    }
    const uint64_t firstChannel = static_cast<uint64_t>(coreIdx) + static_cast<uint64_t>(threadIdx.x) * activeCores;
    const uint64_t channelStep = static_cast<uint64_t>(kExperimentalTypedSnThreads) * activeCores;
    for (uint64_t c = firstChannel; c < channels; c += channelStep) {
        ExperimentalTypedSnAccumulateChannel(input, sum, squareSum, nCount, channels, spatial, c);
    }
}

template <typename T, bool templateType, bool isEmptyTensor, bool isTailR, bool isDeterministic>
__aicore__ inline bool TryRunExperimentalTypedSn(GM_ADDR x, GM_ADDR sum, GM_ADDR squareSum,
                                                 const BNTrainingReduceTilingData& td)
{
    if (!ExperimentalTypedSnRouteEligible<templateType, isEmptyTensor, isTailR, isDeterministic,
                                          std::is_same_v<T, float>>(td)) {
        return false;
    }
    // The predicate uses identical compile-time flags and TD on every block.
    // Every block returns true, even if it owns no C. No old TPipe/workspace,
    // group computation, GetUserWorkspace or SyncAll has started at this point.
    const uint32_t coreIdx = AscendC::GetBlockIdx();
    if (coreIdx < static_cast<uint32_t>(td.usedCoreNum)) {
        asc_vf_call<ExperimentalTypedSnVf<T>>(
            dim3(kExperimentalTypedSnThreads), reinterpret_cast<const __gm__ T*>(x),
            reinterpret_cast<__gm__ float*>(sum), reinterpret_cast<__gm__ float*>(squareSum),
            static_cast<uint64_t>(td.axisShape[1]), static_cast<uint64_t>(td.axisShape[2]),
            static_cast<uint64_t>(td.axisShape[3]), coreIdx, static_cast<uint32_t>(td.usedCoreNum));
    }
    return true;
}

} // namespace NsBNTrainingReduce

#endif
