/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BN_TRAINING_REDUCE_SHORT_C1_H_
#define BN_TRAINING_REDUCE_SHORT_C1_H_

#include "kernel_operator.h"
#include "simt_api/common_functions.h"
#include "bn_training_reduce_short_c1_core.h"

namespace NsBNTrainingReduce {
constexpr uint32_t kShortC1Threads = 32U;

template <typename T>
__simt_vf__ __aicore__ __launch_bounds__(kShortC1Threads) inline void ShortC1PacketVf(const __gm__ T* input,
                                                                                      __gm__ float* sum,
                                                                                      __gm__ float* squareSum,
                                                                                      uint32_t reduction)
{
    if (threadIdx.x == 0) {
        ShortC1PacketAccumulate(input, sum, squareSum, reduction);
    }
}

template <typename T, bool isTailR>
__aicore__ inline bool TryRunShortC1Packet(GM_ADDR x, GM_ADDR sum, GM_ADDR squareSum,
                                           const BNTrainingReduceTilingData& td)
{
    if (!ShortC1PacketEligible<isTailR>(td)) {
        return false;
    }
    if (AscendC::GetBlockIdx() == 0) {
        asc_vf_call<ShortC1PacketVf<T>>(
            dim3(kShortC1Threads), reinterpret_cast<const __gm__ T*>(x), reinterpret_cast<__gm__ float*>(sum),
            reinterpret_cast<__gm__ float*>(squareSum), static_cast<uint32_t>(td.axisShape[1]));
    }
    // Same shape/stride decision on every block. Exactly block0/thread0 writes
    // both outputs; every block returns before generic workspace or SyncAll.
    return true;
}
} // namespace NsBNTrainingReduce
#endif
