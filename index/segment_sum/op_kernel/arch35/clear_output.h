/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file clear_output.h
 * \brief
 */

#ifndef CLEAR_OUTPUT_H
#define CLEAR_OUTPUT_H

#include "kernel_operator.h"
#include "segment_sum_struct.h"

namespace SegmentSum
{
using namespace AscendC;

template <typename T>
class AllClear
{
public:
    __aicore__ inline AllClear(){};
    __aicore__ inline void Init(GM_ADDR output, const SegmentSumSimdTilingData* tilingData, TPipe& pipeIn);
    __aicore__ inline void Process();
    __aicore__ inline void SyncALLCores();

    const SegmentSumSimdTilingData* tilingData_;
    GlobalTensor<T> outputGm_;
    uint32_t blockIdx_;
    int64_t curCoreProcessNumForClear_;
};

template <typename T>
__aicore__ inline void AllClear<T>::Init(GM_ADDR output, const SegmentSumSimdTilingData* tilingData, TPipe& pipeIn)
{   tilingData_ = tilingData;
    blockIdx_ = GetBlockIdx();
    if (blockIdx_ >= tilingData_->usedCoreNumForClear) {
        return;
    }

    // shield global memory address between different core
    uint64_t intraCoreOffset = blockIdx_ * tilingData_->normalCoreClearNum;

    // shield normal core and tail core
    curCoreProcessNumForClear_ = (blockIdx_ == tilingData_->usedCoreNumForClear - 1) ? tilingData_->tailCoreClearNum : tilingData_->normalCoreClearNum;

    outputGm_.SetGlobalBuffer((__gm__ T*)output + intraCoreOffset);
}

template <typename T>
__aicore__ inline void AllClear<T>::Process()
{
    if (blockIdx_ >= tilingData_->usedCoreNumForClear) {
        return;
    }

    InitOutput<T>(outputGm_, curCoreProcessNumForClear_, 0);
}

template <typename T>
__aicore__ inline void AllClear<T>::SyncALLCores()
{
    SyncAll();
}

}  // namespace SegmentSum

#endif  // CLEAR_OUTPUT_H