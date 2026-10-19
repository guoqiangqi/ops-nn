/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mlp_split_dim0_concat.h
 * \brief MlpSplitDim0Concat kernel 实现：按 splitNum 分组切分行搬运并拼接
 */
#ifndef _MLP_SPLIT_DIM0_CONCAT_H_
#define _MLP_SPLIT_DIM0_CONCAT_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

using namespace AscendC;

namespace split_dim0_concat {

template <typename InType>
class SplitDim0Concat {
public:
    __aicore__ SplitDim0Concat(const SplitDim0ConcatTilingData& tiling) : tiling_(tiling) {}

    __aicore__ void Process(GM_ADDR input, GM_ADDR out, TPipe& pipe_)
    {
        // only vector can go through
        if (g_coreType == AIC) {
            return;
        }
        // get block id
        blockIdx_ = GetBlockIdx();
        auto group_id = blockIdx_ / tiling_.coreNumOneGroup;
        blockIdxInGroup_ = blockIdx_ - group_id * tiling_.coreNumOneGroup;

        inputGm_.SetGlobalBuffer((__gm__ InType*)input);
        outputGm_.SetGlobalBuffer((__gm__ InType*)out);

        // get rows for this core
        inRowsPerCore_ = tiling_.rowSplit;
        if (blockIdxInGroup_ >= tiling_.formerCoreNum) {
            inRowsPerCore_ = tiling_.tailRowSplit;
        }
        inCuRowsInGroup_ = blockIdxInGroup_ * tiling_.rowSplit;
        if (blockIdxInGroup_ > tiling_.formerCoreNum) {
            inCuRowsInGroup_ = tiling_.rowSplit * tiling_.formerCoreNum +
                               (blockIdxInGroup_ - tiling_.formerCoreNum) * tiling_.tailRowSplit;
        }
        inCuRows_ = inCuRowsInGroup_ + (group_id * tiling_.outputRows);

        inCols_ = tiling_.inputCols;
        inColsAligned_ = (inCols_ + BLOCK_INPUT_NUM - 1) / BLOCK_INPUT_NUM * BLOCK_INPUT_NUM;

        // calc loop info
        rowsPerLoop_ = MAX_UB_USR_SPACE / sizeof(InType) / inColsAligned_;
        loopTimes_ = (inRowsPerCore_ + rowsPerLoop_ - 1) / rowsPerLoop_;
        tailRowsPerLoop_ = inRowsPerCore_ - (loopTimes_ - 1) * rowsPerLoop_;

        // // DEBUG
        // PRINTF("blockIdx_, group_id, blockIdxInGroup_, inCuRowsInGroup_, tiling_.splitNum, tiling_.formerCoreNum,
        // tiling_.remainCoreNum, inRowsPerCore_, inCuRows_, tiling_.rowSplit, tiling_.tailRowSplit, inCols_,
        // inColsAligned_, rowsPerLoop_, loopTimes_, tailRowsPerLoop_: %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d,
        // %d, %d, %d, %d \n",
        //         blockIdx_, group_id, blockIdxInGroup_, inCuRowsInGroup_, tiling_.splitNum, tiling_.formerCoreNum,
        //         tiling_.remainCoreNum, inRowsPerCore_, inCuRows_, tiling_.rowSplit, tiling_.tailRowSplit, inCols_,
        //         inColsAligned_, rowsPerLoop_, loopTimes_, tailRowsPerLoop_);

        // init tbuf
        pipe_.InitBuffer(inputBuf_, rowsPerLoop_ * inColsAligned_ * sizeof(InType));

        for (int loopIdx = 0; loopIdx < loopTimes_; ++loopIdx) {
            if (loopIdx > 0) {
                WaitFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
            }
            realRowsPerLoop_ = (loopIdx == loopTimes_ - 1 ? tailRowsPerLoop_ : rowsPerLoop_);
            cuRowsPerLoop_ = rowsPerLoop_ * loopIdx;

            // copy in
            inputUB_ = inputBuf_.Get<InType>(realRowsPerLoop_ * inColsAligned_);
            DataCopyPad(inputUB_, inputGm_[(inCuRows_ + cuRowsPerLoop_) * inCols_],
                        {static_cast<uint16_t>(realRowsPerLoop_), static_cast<uint32_t>(inCols_ * sizeof(InType)),
                         /*srcStride*/ 0, /*dstStride*/ 0, 0},
                        {true, 0, static_cast<uint8_t>((inColsAligned_ - inCols_)), 0});

            SetFlag<HardEvent::MTE2_MTE3>(eventIdMte2ToMte3);
            WaitFlag<HardEvent::MTE2_MTE3>(eventIdMte2ToMte3);

            // copy out
            int outRowOffset = inCuRowsInGroup_ + cuRowsPerLoop_;
            uint32_t dstStride = tiling_.inputCols * (tiling_.splitNum - 1) * sizeof(InType);
            DataCopyPad(
                outputGm_[outRowOffset * tiling_.outputCols + group_id * tiling_.inputCols], inputUB_,
                {static_cast<uint16_t>(realRowsPerLoop_), static_cast<uint32_t>(tiling_.inputCols * sizeof(InType)),
                 /*srcStride*/ 0, /*dstStride*/ dstStride, 0});
            // // DEBUG
            // PRINTF("blockIdx_, splitIdx, outRowOffset, srcStride: %d, %d, %d, %d \n",
            //         blockIdx_, splitIdx, outRowOffset, srcStride);

            if (loopIdx < loopTimes_ - 1) {
                SetFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
            }
        }
    }

private:
    const SplitDim0ConcatTilingData& tiling_;

    GlobalTensor<InType> inputGm_;
    GlobalTensor<InType> outputGm_;

    TBuf<> inputBuf_;
    LocalTensor<InType> inputUB_;

    int32_t blockIdx_ = 0;
    int32_t blockIdxInGroup_ = 0;

    // core level offsets
    int32_t inRowsPerCore_ = 0;
    int32_t inCuRows_ = 0;
    int32_t inCuRowsInGroup_ = 0;
    int32_t inCols_ = 0;
    int32_t inColsAligned_ = 0;

    // loop level offsets
    int32_t loopTimes_ = 0;
    int32_t rowsPerLoop_ = 0;
    int32_t tailRowsPerLoop_ = 0;
    int32_t realRowsPerLoop_ = 0;
    int32_t cuRowsPerLoop_ = 0;

    // some consts
    const uint32_t BLOCK_BYTES = 32;
    const uint32_t BLOCK_INPUT_NUM = BLOCK_BYTES / sizeof(InType);
    const uint32_t MAX_UB_USR_SPACE = 180 * 1024; // 180kb max for user

    event_t eventIdMte2ToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::MTE2_MTE3>());
    event_t eventIdMte3ToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::MTE3_MTE2>());
};

} // namespace split_dim0_concat

#endif
