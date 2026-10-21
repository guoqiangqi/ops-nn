/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BN_TRAINING_REDUCE_TAILA_CANDIDATE_CORE_H_
#define BN_TRAINING_REDUCE_TAILA_CANDIDATE_CORE_H_

#include <cstdint>
#include <limits>
#include "bn_training_reduce_tiling_data.h"

#if defined(BNREDUCE_ORDER_CANDIDATE_HOST_DIAGNOSTIC)
#define BNREDUCE_TAILA_AICORE
#define BNREDUCE_TAILA_CALLEE
#define BNREDUCE_TAILA_GM
#else
#define BNREDUCE_TAILA_AICORE __aicore__
#define BNREDUCE_TAILA_CALLEE __simt_callee__
#define BNREDUCE_TAILA_GM __gm__
#endif

namespace NsBNTrainingReduce {

// Current host normalizes logical [R,C] to TD [1,R,C]. axisNum2 is not
// accepted: in the alternating host pattern it denotes tailR, not tailA.
BNREDUCE_TAILA_AICORE inline bool ExperimentalTailAShapeEligible(const BNTrainingReduceTilingData& td)
{
    if (td.axisNum != 3 || td.axisShape[0] != 1 || td.axisShape[1] < 1 || td.axisShape[2] <= 1 || td.usedCoreNum <= 0) {
        return false;
    }
    const uint64_t r = static_cast<uint64_t>(td.axisShape[1]);
    const uint64_t c = static_cast<uint64_t>(td.axisShape[2]);
    constexpr uint64_t maxElems = static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) / sizeof(float);
    if (c > maxElems || r > maxElems / c) {
        return false;
    }
    return td.axisStride[2] == 1 && td.axisStride[1] == static_cast<int64_t>(c) &&
           td.axisStride[0] == static_cast<int64_t>(r * c);
}

template <bool templateType, bool isEmptyTensor, bool isTailR, bool isDeterministic>
BNREDUCE_TAILA_AICORE inline bool ExperimentalTailARouteEligible(const BNTrainingReduceTilingData& td)
{
    // key0 normal, or key9 deterministic group. key1 and all tailR stay old.
    if constexpr (isEmptyTensor || isTailR || (templateType != isDeterministic)) {
        return false;
    } else {
        return ExperimentalTailAShapeEligible(td);
    }
}

// Experimental packet8-prefix/serial-C-tail model supported by the new15
// finite signatures. It does not identify a unique native TF implementation;
// squareSum alone still matches15 of the tested conditional models.
template <typename T>
BNREDUCE_TAILA_CALLEE inline void ExperimentalTailAAccumulateChannel(const BNREDUCE_TAILA_GM T* input,
                                                                     BNREDUCE_TAILA_GM float* sum,
                                                                     BNREDUCE_TAILA_GM float* squareSum,
                                                                     uint64_t reduction, uint64_t channels,
                                                                     uint64_t channel)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
    volatile float s0 = 0.0F, s1 = 0.0F, s2 = 0.0F, s3 = 0.0F;
    volatile float q0 = 0.0F, q1 = 0.0F, q2 = 0.0F, q3 = 0.0F;
    uint64_t r = 0;
    if (reduction >= 16 && channel < (channels / 8) * 8) {
        const uint64_t unrolled = (reduction / 4) * 4;
        for (; r < unrolled; r += 4) {
            const float v0 = static_cast<float>(input[r * channels + channel]);
            const float v1 = static_cast<float>(input[(r + 1) * channels + channel]);
            const float v2 = static_cast<float>(input[(r + 2) * channels + channel]);
            const float v3 = static_cast<float>(input[(r + 3) * channels + channel]);
            volatile float p0 = v0 * v0, p1 = v1 * v1, p2 = v2 * v2, p3 = v3 * v3;
            s0 = s0 + v0;
            s1 = s1 + v1;
            s2 = s2 + v2;
            s3 = s3 + v3;
            q0 = q0 + p0;
            q1 = q1 + p1;
            q2 = q2 + p2;
            q3 = q3 + p3;
        }
        s0 = s0 + s1;
        s0 = s0 + s2;
        s0 = s0 + s3;
        q0 = q0 + q1;
        q0 = q0 + q2;
        q0 = q0 + q3;
    }
    // Packet-prefix R tail starts after merge; C-tail starts from r=0.
    for (; r < reduction; ++r) {
        const float value = static_cast<float>(input[r * channels + channel]);
        volatile float product = value * value;
        s0 = s0 + value;
        q0 = q0 + product;
    }
    sum[channel] = s0;
    squareSum[channel] = q0;
}

} // namespace NsBNTrainingReduce

#undef BNREDUCE_TAILA_AICORE
#undef BNREDUCE_TAILA_CALLEE
#undef BNREDUCE_TAILA_GM
#endif
