/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BN_TRAINING_REDUCE_ORDER_CANDIDATE_CORE_H_
#define BN_TRAINING_REDUCE_ORDER_CANDIDATE_CORE_H_

#include <cstdint>
#include <limits>
#include "bn_training_reduce_tiling_data.h"

// 仅供隔离实验副本。HOST_DIAGNOSTIC仅去掉地址空间/设备属性，复用实际候选函数体。
#if defined(BNREDUCE_ORDER_CANDIDATE_HOST_DIAGNOSTIC)
#define BNREDUCE_ORDER_AICORE
#define BNREDUCE_ORDER_CALLEE
#define BNREDUCE_ORDER_GM
#else
#define BNREDUCE_ORDER_AICORE __aicore__
#define BNREDUCE_ORDER_CALLEE __simt_callee__
#define BNREDUCE_ORDER_GM __gm__
#endif

namespace NsBNTrainingReduce {

// 路由/输入dtype约束在入口if constexpr执行；这里仅检查真实TD的形状和stride。
BNREDUCE_ORDER_AICORE inline bool ExperimentalSnF32ShapeEligible(const BNTrainingReduceTilingData& td)
{
    if (td.axisNum != 4 || td.axisShape[0] != 1 || td.axisShape[1] <= 1 || td.axisShape[2] <= 1 ||
        td.axisShape[3] <= 1 || td.usedCoreNum <= 0) {
        return false;
    }
    const uint64_t n = static_cast<uint64_t>(td.axisShape[1]);
    const uint64_t c = static_cast<uint64_t>(td.axisShape[2]);
    const uint64_t s = static_cast<uint64_t>(td.axisShape[3]);
    constexpr uint64_t maxElems = static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) / sizeof(float);
    if (c > maxElems / s) {
        return false;
    }
    const uint64_t cs = c * s;
    if (n > maxElems / cs) {
        return false;
    }
    return td.axisStride[3] == 1 && td.axisStride[2] == static_cast<int64_t>(s) &&
           td.axisStride[1] == static_cast<int64_t>(cs) && td.axisStride[0] == static_cast<int64_t>(n * cs);
}

// generic S外/N内假设。不是已证实的所有TF shape/tree，也不是精确数学oracle。
// volatile F32存取+clang fp指令明确要求分步舍入；实际IR/指令仍必须单独验收。
BNREDUCE_ORDER_CALLEE inline void ExperimentalSnF32AccumulateChannel(const BNREDUCE_ORDER_GM float* input,
                                                                     BNREDUCE_ORDER_GM float* sum,
                                                                     BNREDUCE_ORDER_GM float* squareSum,
                                                                     uint64_t nCount, uint64_t channels,
                                                                     uint64_t spatial, uint64_t channel)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
    volatile float sumAcc = 0.0F;
    volatile float squareAcc = 0.0F;
    for (uint64_t s = 0; s < spatial; ++s) {
        for (uint64_t n = 0; n < nCount; ++n) {
            const float value = input[(n * channels + channel) * spatial + s];
            // 先F32 Mul结果落到volatile float，再载入参与F32 Add；不使用sum缩放。
            volatile float squareTerm = value * value;
            sumAcc = sumAcc + value;
            squareAcc = squareAcc + squareTerm;
        }
    }
    sum[channel] = sumAcc;
    squareSum[channel] = squareAcc;
}

} // namespace NsBNTrainingReduce

#undef BNREDUCE_ORDER_AICORE
#undef BNREDUCE_ORDER_CALLEE
#undef BNREDUCE_ORDER_GM

#endif // BN_TRAINING_REDUCE_ORDER_CANDIDATE_CORE_H_
