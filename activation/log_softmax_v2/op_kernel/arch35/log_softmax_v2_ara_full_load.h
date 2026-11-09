/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file log_softmax_v2_ara_full_load.h
 * \brief
 */

#ifndef SOFTMAX_V2_ARA_FULL_LOAD_H
#define SOFTMAX_V2_ARA_FULL_LOAD_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "op_kernel/platform_util.h"
#include "op_kernel/math_util.h"
#include "../../softmax_v2/arch35/softmax_v2_base.h"
#include "vf/log_softmax_v2_vf.h"

#ifndef INFINITY
#define INFINITY (__builtin_inff())
#endif

namespace LogSoftmaxV2Ops {
using namespace AscendC;
using namespace AscendC::Reg;
using namespace SoftmaxV2Ops;

using AscendC::Reg::LoadDist;
using AscendC::Reg::MaskMergeMode;
using AscendC::Reg::MaskReg;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreDist;

constexpr int64_t SCALE_COEF_TWO = 2;
constexpr int64_t SCALE_COEF_FOUR = 4;
constexpr int64_t SCALE_COEF_EIGHT = 8;

constexpr int64_t BIN_ADD_THRES = 8;
constexpr int64_t BIN_ADD_PADDING = 1;

constexpr uint16_t ROW_ZERO = 0;
constexpr uint16_t ROW_ONE = 1;
constexpr uint16_t ROW_TWO = 2;
constexpr uint16_t ROW_THREE = 3;
constexpr uint16_t ROW_FOUR = 4;
constexpr uint16_t ROW_FIVE = 5;
constexpr uint16_t ROW_SIX = 6;
constexpr uint16_t ROW_SEVEN = 7;

template <typename T1, typename T2>
class LogSoftmaxV2ARA {
    static constexpr int32_t BUFFER_NUM = 2;
    static constexpr int32_t BUFFER_DEPTH = 1;

    static constexpr uint16_t VECTOR_LENGTH = Ops::Base::GetVRegSize();
    static constexpr uint32_t VL_FP32 = VECTOR_LENGTH / sizeof(float);
    static constexpr int64_t BLOCK_SIZE = Ops::Base::GetUbBlockSize();

public:
    __aicore__ inline LogSoftmaxV2ARA(){};

    __aicore__ inline LogSoftmaxV2ARA(const SoftmaxV2ARATilingData* tilingDataIn) { tilingData_ = tilingDataIn; }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, TPipe* pipeIn)
    {
        pipe_ = pipeIn;

        xGm_.SetGlobalBuffer((__gm__ T1*)x);
        yGm_.SetGlobalBuffer((__gm__ T2*)y);

        int64_t xShapeLen = tilingData_->tileA0Len * tilingData_->totalRLen;
        pipe_->InitBuffer(xQueue_, BUFFER_NUM, xShapeLen * sizeof(T1));
        pipe_->InitBuffer(yQueue_, BUFFER_NUM, xShapeLen * sizeof(float));

        pipe_->InitBuffer(xTmpBuf_,
                          tilingData_->tileA0Len * (tilingData_->totalRLen + BIN_ADD_PADDING) * sizeof(float));
        pipe_->InitBuffer(xReduceBuf_, tilingData_->tileA0Len * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        int64_t blockIdx = GetBlockIdx();
        int64_t beginIdx = blockIdx * tilingData_->tilesPerCore;
        int64_t endIdx = beginIdx + tilingData_->tilesPerCore;
        endIdx = endIdx > tilingData_->totalTiles ? tilingData_->totalTiles : endIdx;

        for (int64_t curIdx = beginIdx; curIdx < endIdx; curIdx++) {
            int64_t curA0Idx = curIdx % tilingData_->a0Outer;
            int64_t curA1Idx = curIdx / tilingData_->a0Outer;

            uint32_t curTileA0Len = curA0Idx == (tilingData_->a0Outer - 1) ? tilingData_->tileA0Tail :
                                                                             tilingData_->tileA0Len;

            int64_t xOffset =
                // a1 offset
                curA1Idx * tilingData_->totalRLen * tilingData_->totalA0Len +
                // a0 offset
                curA0Idx * tilingData_->tileA0Len;

            CopyInX(xOffset, tilingData_->totalRLen, curTileA0Len);
            Compute(tilingData_->totalRLen, curTileA0Len);
            CopyOutY(xOffset, tilingData_->totalRLen, curTileA0Len);
        }
    }

private:
    __aicore__ inline void CopyInX(int64_t xGmOffset, int64_t curTileRLen, uint32_t curTileA0Len)
    {
        LocalTensor<T1> xLocal = xQueue_.AllocTensor<T1>();
        DataCopyPadExtParams<T1> dataCopyPadExtParams;
        dataCopyPadExtParams.isPad = false;
        dataCopyPadExtParams.leftPadding = 0;
        dataCopyPadExtParams.rightPadding = 0;
        dataCopyPadExtParams.paddingValue = 0;
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = curTileRLen;
        copyInParams.blockLen = curTileA0Len * sizeof(T1);
        copyInParams.srcStride = (tilingData_->totalA0Len - curTileA0Len) * sizeof(T1);
        copyInParams.dstStride = (tilingData_->tileA0Len - curTileA0Len) * sizeof(T1) / BLOCK_SIZE;
        DataCopyPad<T1, PaddingMode::Normal>(xLocal, xGm_[xGmOffset], copyInParams, dataCopyPadExtParams);
        xQueue_.EnQue(xLocal);
    }

    __aicore__ inline void Compute(int64_t curTileRLen, uint32_t curTileA0Len)
    {
        LocalTensor<T1> x = xQueue_.DeQue<T1>();
        __ubuf__ T1* xLocal = (__ubuf__ T1*)x.GetPhyAddr();

        LocalTensor<float> xTmpTensor = xTmpBuf_.Get<float>();
        __ubuf__ float* xTmpLocal = (__ubuf__ float*)xTmpTensor.GetPhyAddr();

        uint16_t loopA0Num = Ops::Base::CeilDiv(curTileA0Len, VL_FP32);

        uint32_t tileA0Len = tilingData_->tileA0Len;
        asc_vf_call<AraShiftVectorVF<T1>>(xTmpLocal, xLocal, static_cast<uint16_t>(curTileRLen),
                                          static_cast<uint16_t>(curTileA0Len), loopA0Num, tileA0Len);
        xQueue_.FreeTensor<T1>(x);

        LocalTensor<float> y = yQueue_.AllocTensor<float>();
        __ubuf__ float* yLocal = (__ubuf__ float*)y.GetPhyAddr();

        LocalTensor<float> xReduceTensor = xReduceBuf_.Get<float>();
        __ubuf__ float* xReduceLocal = (__ubuf__ float*)xReduceTensor.GetPhyAddr();

        VFReduceSum(xReduceLocal, xTmpLocal, yLocal, curTileRLen, curTileA0Len);

        asc_vf_call<AraCalculateOutputVF<T2>>(yLocal, xTmpLocal, xReduceLocal, static_cast<uint16_t>(curTileRLen),
                                              static_cast<uint16_t>(curTileA0Len), loopA0Num, tileA0Len);

        yQueue_.EnQue(y);
    }

    __aicore__ inline void VFReduceSum(__ubuf__ float* xReduceLocal, __ubuf__ float* xTmpLocal, __ubuf__ float* yInUb,
                                       uint16_t curTileRLen, uint16_t curTileA0Len)
    {
        if (tilingData_->totalRLen <= SCALE_COEF_TWO) {
            uint32_t rStride = tilingData_->tileA0Len;
            uint16_t rLoopCount = tilingData_->totalRLen;

            uint16_t aLoopCount = Ops::Base::CeilDiv(static_cast<uint32_t>(curTileA0Len), VL_FP32);

            asc_vf_call<AraSumRLessThan2VF>(xTmpLocal, xReduceLocal, static_cast<uint32_t>(curTileA0Len), rStride,
                                            rLoopCount, aLoopCount);
        } else if (tilingData_->totalRLen <= SCALE_COEF_FOUR) {
            uint32_t remainderOffset = SCALE_COEF_TWO * tilingData_->tileA0Len;
            uint32_t aLength = tilingData_->tileA0Len;
            uint32_t validNumInXUb = tilingData_->totalRLen * tilingData_->tileA0Len;

            uint16_t remainderTailCount = tilingData_->totalRLen - SCALE_COEF_TWO;
            uint32_t remainderTailOffset0 = (ROW_ZERO > remainderTailCount) ? validNumInXUb : remainderOffset;
            uint32_t remainderTailOffset1 = (ROW_ONE > remainderTailCount) ? validNumInXUb : remainderOffset + aLength;

            uint16_t aLoopCount = Ops::Base::CeilDiv(static_cast<uint32_t>(curTileA0Len), VL_FP32);
            asc_vf_call<AraSumRLessThan4VF>(xTmpLocal, xReduceLocal, static_cast<uint32_t>(curTileA0Len), aLoopCount,
                                            validNumInXUb, aLength, remainderTailOffset0, remainderTailOffset1);
        } else if (tilingData_->totalRLen <= SCALE_COEF_EIGHT) {
            uint32_t remainderOffset = SCALE_COEF_FOUR * tilingData_->tileA0Len;
            uint32_t aLength = tilingData_->tileA0Len;
            uint32_t validNumInXUb = tilingData_->totalRLen * tilingData_->tileA0Len;

            uint16_t remainderTailCount = tilingData_->totalRLen - SCALE_COEF_FOUR;
            uint32_t remainderTailOffset0 = (ROW_ZERO > remainderTailCount) ? validNumInXUb : remainderOffset;
            uint32_t remainderTailOffset1 = (ROW_ONE > remainderTailCount) ? validNumInXUb : remainderOffset + aLength;
            uint32_t remainderTailOffset2 = (ROW_TWO > remainderTailCount) ? validNumInXUb :
                                                                             remainderOffset + ROW_TWO_OFFSET * aLength;
            uint32_t remainderTailOffset3 = (ROW_THREE > remainderTailCount) ?
                                                validNumInXUb :
                                                remainderOffset + ROW_THREE_OFFSET * aLength;

            uint16_t aLoopCount = Ops::Base::CeilDiv(static_cast<uint32_t>(curTileA0Len), VL_FP32);
            asc_vf_call<AraSumRLessThan8VF>(xTmpLocal, xReduceLocal, static_cast<uint32_t>(curTileA0Len), aLoopCount,
                                            validNumInXUb, aLength, remainderTailOffset0, remainderTailOffset1,
                                            remainderTailOffset2, remainderTailOffset3);
        } else {
            uint16_t remainderLoopCount = tilingData_->remainderLoopCount;
            uint16_t remainderLoopCountTmp = remainderLoopCount - 1;
            uint16_t quotientLoopCount = tilingData_->quotientLoopCount;

            uint32_t remainderOffset = tilingData_->remainderOffset;
            uint32_t baseLineOffset = tilingData_->baseLineOffset;
            uint32_t aLength = tilingData_->tileA0Len;

            uint16_t binaryAddKLoop = tilingData_->binaryAddK;
            uint16_t binaryAddInnerLoop = tilingData_->binaryAddInnerLoop;
            uint16_t binaryAddLastLoop = tilingData_->binaryAddLast;

            uint32_t validNumInXUb = tilingData_->validNumInXUb;

            uint16_t remainderTailCount = tilingData_->remainderTailCount;
            uint32_t quotientTailOffset = tilingData_->quotientTailOffset;
            uint32_t remainderTailOffset = tilingData_->remainderTailOffset;
            uint32_t remainderTailOffset0 = tilingData_->remainderTailOffset0;
            uint32_t remainderTailOffset1 = tilingData_->remainderTailOffset1;
            uint32_t remainderTailOffset2 = tilingData_->remainderTailOffset2;
            uint32_t remainderTailOffset3 = tilingData_->remainderTailOffset3;
            uint32_t remainderTailOffset4 = tilingData_->remainderTailOffset4;
            uint32_t remainderTailOffset5 = tilingData_->remainderTailOffset5;
            uint32_t remainderTailOffset6 = tilingData_->remainderTailOffset6;
            uint32_t remainderTailOffset7 = tilingData_->remainderTailOffset7;

            uint16_t aLoopCount = Ops::Base::CeilDiv(static_cast<uint32_t>(curTileA0Len), VL_FP32);
            asc_vf_call<AraSumRMoreThan8VF>(
                xTmpLocal, yInUb, xReduceLocal, static_cast<uint32_t>(curTileA0Len), aLoopCount, remainderLoopCount,
                remainderLoopCountTmp, quotientLoopCount, remainderOffset, baseLineOffset, aLength, binaryAddKLoop,
                binaryAddInnerLoop, binaryAddLastLoop, validNumInXUb, quotientTailOffset, remainderTailOffset0,
                remainderTailOffset1, remainderTailOffset2, remainderTailOffset3, remainderTailOffset4,
                remainderTailOffset5, remainderTailOffset6, remainderTailOffset7);
        }
    }

    // TwoRowAddWithTail 保留：本类内当前无调用点（历史遗留实现），未纳入 vec_scope 整改范围
    __aicore__ inline void TwoRowAddWithTail(RegTensor<float>& dst, __ubuf__ float* input, MaskReg& preg,
                                             uint32_t offset1, uint32_t offset2, uint32_t offset3, uint32_t offset4,
                                             RegTensor<float>& rem, RegTensor<float>& nextRow,
                                             RegTensor<float>& remNextRow)
    {
        LoadAlign(dst, ((__ubuf__ float*)(input) + (offset1)));
        LoadAlign(rem, ((__ubuf__ float*)(input) + (offset2)));
        Add(dst, dst, rem, preg);
        LoadAlign(nextRow, ((__ubuf__ float*)(input) + (offset3)));
        LoadAlign(remNextRow, ((__ubuf__ float*)(input) + (offset4)));
        Add(nextRow, nextRow, remNextRow, preg);
        Add(dst, dst, nextRow, preg);
    }

    __aicore__ inline void CopyOutY(int64_t yGmOffset, int64_t curTileRLen, uint32_t curTileA0Len)
    {
        LocalTensor<T2> y = yQueue_.DeQue<T2>();
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = curTileRLen;
        copyInParams.blockLen = curTileA0Len * sizeof(T2);
        copyInParams.srcStride = (tilingData_->tileA0Len - curTileA0Len) * sizeof(T2) / BLOCK_SIZE;
        copyInParams.dstStride = (tilingData_->totalA0Len - curTileA0Len) * sizeof(T2);
        DataCopyPad<T2, PaddingMode::Normal>(yGm_[yGmOffset], y, copyInParams);
        yQueue_.FreeTensor(y);
    }

private:
    const SoftmaxV2ARATilingData* tilingData_;

    TPipe* pipe_;

    TQue<QuePosition::VECIN, BUFFER_DEPTH> xQueue_;
    TQue<QuePosition::VECOUT, BUFFER_DEPTH> yQueue_;

    TBuf<TPosition::VECCALC> xTmpBuf_;
    TBuf<TPosition::VECCALC> xReduceBuf_;

    GlobalTensor<T2> yGm_;
    GlobalTensor<T1> xGm_;
};
} // namespace LogSoftmaxV2Ops

#endif
