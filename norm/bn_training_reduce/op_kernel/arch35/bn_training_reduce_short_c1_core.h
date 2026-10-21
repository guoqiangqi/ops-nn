/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BN_TRAINING_REDUCE_SHORT_C1_CORE_H_
#define BN_TRAINING_REDUCE_SHORT_C1_CORE_H_

#include "bn_training_reduce_tiling_data.h"

#if defined(BNREDUCE_ORDER_CANDIDATE_HOST_DIAGNOSTIC)
#define BNREDUCE_SHORT_C1_AICORE
#define BNREDUCE_SHORT_C1_CALLEE
#define BNREDUCE_SHORT_C1_GM
#else
#define BNREDUCE_SHORT_C1_AICORE __aicore__
#define BNREDUCE_SHORT_C1_CALLEE __simt_callee__
#define BNREDUCE_SHORT_C1_GM __gm__
#endif

namespace NsBNTrainingReduce {

template <bool isTailR>
BNREDUCE_SHORT_C1_AICORE inline bool ShortC1PacketEligible(const BNTrainingReduceTilingData& td)
{
    if constexpr (!isTailR) {
        return false;
    }
    return td.axisNum == 2 && td.axisShape[0] == 1 && td.axisShape[1] >= 8 && td.axisShape[1] < 16 &&
           td.axisStride[0] == td.axisShape[1] && td.axisStride[1] == 1 && td.usedCoreNum > 0;
}

// Scalar output is a contiguous full reduction. For 8<=R<16 the frozen
// reference uses one FP32 packet of eight and a serial scalar remainder.
// Keep every product/add separately rounded, including the packet merge.
template <typename T>
BNREDUCE_SHORT_C1_CALLEE inline void ShortC1PacketAccumulate(const BNREDUCE_SHORT_C1_GM T* input,
                                                             BNREDUCE_SHORT_C1_GM float* sum,
                                                             BNREDUCE_SHORT_C1_GM float* squareSum, uint32_t reduction)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
    volatile float packetSum[8] = {};
    volatile float packetSquare[8] = {};
    for (uint32_t r = 0; r < 8; ++r) {
        const float value = static_cast<float>(input[r]);
        volatile float product = value * value;
        packetSum[r] = 0.0F + value;
        packetSquare[r] = 0.0F + product;
    }
    volatile float scalarSum = 0.0F;
    volatile float scalarSquare = 0.0F;
    for (uint32_t r = 8; r < reduction; ++r) {
        const float value = static_cast<float>(input[r]);
        volatile float product = value * value;
        scalarSum = scalarSum + value;
        scalarSquare = scalarSquare + product;
    }
    volatile float s04 = packetSum[0] + packetSum[4];
    volatile float s15 = packetSum[1] + packetSum[5];
    volatile float s26 = packetSum[2] + packetSum[6];
    volatile float s37 = packetSum[3] + packetSum[7];
    volatile float sEven = s04 + s26;
    volatile float sOdd = s15 + s37;
    volatile float packetTotal = sEven + sOdd;
    volatile float q04 = packetSquare[0] + packetSquare[4];
    volatile float q15 = packetSquare[1] + packetSquare[5];
    volatile float q26 = packetSquare[2] + packetSquare[6];
    volatile float q37 = packetSquare[3] + packetSquare[7];
    volatile float qEven = q04 + q26;
    volatile float qOdd = q15 + q37;
    volatile float packetSquareTotal = qEven + qOdd;
    sum[0] = scalarSum + packetTotal;
    squareSum[0] = scalarSquare + packetSquareTotal;
}
} // namespace NsBNTrainingReduce

#undef BNREDUCE_SHORT_C1_AICORE
#undef BNREDUCE_SHORT_C1_CALLEE
#undef BNREDUCE_SHORT_C1_GM
#endif
