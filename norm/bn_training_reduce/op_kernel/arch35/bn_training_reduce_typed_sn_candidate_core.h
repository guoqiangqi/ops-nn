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
#ifndef BN_TRAINING_REDUCE_TYPED_SN_CANDIDATE_CORE_H_
#define BN_TRAINING_REDUCE_TYPED_SN_CANDIDATE_CORE_H_

#include "bn_training_reduce_order_candidate_core.h"

#if defined(BNREDUCE_ORDER_CANDIDATE_HOST_DIAGNOSTIC)
#define BNREDUCE_TYPED_SN_AICORE
#define BNREDUCE_TYPED_SN_CALLEE
#define BNREDUCE_TYPED_SN_GM
#else
#define BNREDUCE_TYPED_SN_AICORE __aicore__
#define BNREDUCE_TYPED_SN_CALLEE __simt_callee__
#define BNREDUCE_TYPED_SN_GM __gm__
#endif

namespace NsBNTrainingReduce {

// F32 normal-tailR stays exclusively with the preceding, unchanged f7 branch.
// Group-tailR includes deterministic key13; its fixed per-channel chain needs
// neither group partials nor scheduling-dependent merges.
template <bool templateType, bool isEmptyTensor, bool isTailR, bool isDeterministic, bool isFloat>
BNREDUCE_TYPED_SN_AICORE inline bool ExperimentalTypedSnRouteEligible(const BNTrainingReduceTilingData& td)
{
    if constexpr (isEmptyTensor || !isTailR || (!templateType && (isDeterministic || isFloat))) {
        return false;
    } else {
        return ExperimentalSnF32ShapeEligible(td);
    }
}

// The input type alone controls conversion. F16/BF16 expand to F32 before
// multiply or accumulation, exactly as the frozen Golden's dtype semantics.
// No case, value, range, channel-list, threshold or output-dependent routing.
template <typename T>
BNREDUCE_TYPED_SN_CALLEE inline void ExperimentalTypedSnAccumulateChannel(const BNREDUCE_TYPED_SN_GM T* input,
                                                                          BNREDUCE_TYPED_SN_GM float* sum,
                                                                          BNREDUCE_TYPED_SN_GM float* squareSum,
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
            const float value = static_cast<float>(input[(n * channels + channel) * spatial + s]);
            volatile float squareTerm = value * value;
            sumAcc = sumAcc + value;
            squareAcc = squareAcc + squareTerm;
        }
    }
    sum[channel] = sumAcc;
    squareSum[channel] = squareAcc;
}

} // namespace NsBNTrainingReduce

#undef BNREDUCE_TYPED_SN_AICORE
#undef BNREDUCE_TYPED_SN_CALLEE
#undef BNREDUCE_TYPED_SN_GM

#endif
