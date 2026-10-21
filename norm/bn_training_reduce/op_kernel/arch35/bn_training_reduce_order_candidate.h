/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BN_TRAINING_REDUCE_ORDER_CANDIDATE_H_
#define BN_TRAINING_REDUCE_ORDER_CANDIDATE_H_

#include "kernel_operator.h"
#include "simt_api/common_functions.h"
#include "bn_training_reduce_order_candidate_core.h"

namespace NsBNTrainingReduce {

constexpr uint32_t kExperimentalSnThreads = 1024U;

__simt_vf__ __aicore__ __launch_bounds__(kExperimentalSnThreads) inline void ExperimentalSnF32Vf(
    const __gm__ float* input, __gm__ float* sum, __gm__ float* squareSum, uint64_t nCount, uint64_t channels,
    uint64_t spatial, uint32_t coreIdx, uint32_t activeCores)
{
    if (coreIdx >= activeCores) {
        return;
    }
    // 核编号显式来自外层GetBlockIdx，不依赖SIMT blockIdx的隐式映射。
    const uint64_t firstChannel = static_cast<uint64_t>(coreIdx) + static_cast<uint64_t>(threadIdx.x) * activeCores;
    const uint64_t channelStep = static_cast<uint64_t>(kExperimentalSnThreads) * activeCores;
    for (uint64_t c = firstChannel; c < channels; c += channelStep) {
        ExperimentalSnF32AccumulateChannel(input, sum, squareSum, nCount, channels, spatial, c);
    }
}

// 不读/写workspace，不创建原kernel的TPipe。每C仅有一个线程写两个最终输出。
// early return只在非group/nonempty/tailR/F32入口且完整TD谓词成立后发生。
__aicore__ inline bool TryRunExperimentalSnF32(GM_ADDR x, GM_ADDR sum, GM_ADDR squareSum,
                                               const BNTrainingReduceTilingData& td)
{
    if (!ExperimentalSnF32ShapeEligible(td)) {
        return false;
    }
    const uint32_t coreIdx = AscendC::GetBlockIdx();
    if (coreIdx < static_cast<uint32_t>(td.usedCoreNum)) {
        asc_vf_call<ExperimentalSnF32Vf>(
            dim3(kExperimentalSnThreads), reinterpret_cast<const __gm__ float*>(x),
            reinterpret_cast<__gm__ float*>(sum), reinterpret_cast<__gm__ float*>(squareSum),
            static_cast<uint64_t>(td.axisShape[1]), static_cast<uint64_t>(td.axisShape[2]),
            static_cast<uint64_t>(td.axisShape[3]), coreIdx, static_cast<uint32_t>(td.usedCoreNum));
    }
    return true;
}

} // namespace NsBNTrainingReduce

#endif // BN_TRAINING_REDUCE_ORDER_CANDIDATE_H_
