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
 * \file add_rms_norm_dynamic_quant_regbase_single_row.h
 * \brief
 */

#ifndef ADD_RMS_NORM_DYNAMIC_QUANT_REGBASE_SINGLE_ROW_KERNEL_H_
#define ADD_RMS_NORM_DYNAMIC_QUANT_REGBASE_SINGLE_ROW_KERNEL_H_

#include "add_rms_norm_dynamic_quant_regbase_common.h"
#include "../../norm_common/reduce_common_regbase.h"

namespace AddRmsNormDynamicQuant {
constexpr uint32_t BUFFER_NUM = 1;
constexpr int32_t ROW_FACTOR = 128;
constexpr uint32_t FLOAT_BLOCK_ELEM = 8;
constexpr uint32_t ELEM_PER_BLK_FP16 = 16;
constexpr float DYNAMIC_QUANT_DIVIDEND = 127.0;
constexpr float DYNAMIC_QUANT_DIVIDEND_INT4 = 7.0;

template <typename T_X, typename T_Y>
class KernelAddRmsNormDynamicQuantRegbaseSingleRow {
using T_SMOOTH_SCALE = T_X;
public:
    __aicore__ inline KernelAddRmsNormDynamicQuantRegbaseSingleRow(TPipe* pipe)
    {
        Ppipe = pipe;
    }

    __aicore__ inline void Init(
        GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR smooth1, GM_ADDR smooth2, GM_ADDR beta, GM_ADDR y1, GM_ADDR y2,
        GM_ADDR x, GM_ADDR outScale1, GM_ADDR outScale2, GM_ADDR workspace,
        const AddRmsNormDynamicQuantRegbaseTilingData* tiling)
    {
        this->InitBaseParams(tiling);
        this->InitInGlobalTensors(x1, x2, gamma, smooth1, smooth2, beta);
        this->InitOutGlobalTensors(y1, y2, x, outScale1, outScale2);

        /*
          UB = 3 * alignedCol * sizeof(T)
              + 2 * alignedCol * sizeof(float)
              + Count(bias) * alignedCol * sizeof(T)
              + 512Btyes(256 + reduceOut)
        */
        Ppipe->InitBuffer(inRowsQue, BUFFER_NUM, 2 * this->numLastDimAligned * sizeof(T_X)); // 2 * D * 2
        Ppipe->InitBuffer(yQue, BUFFER_NUM, this->numLastDimAligned * sizeof(T_X));          // D * 2

        Ppipe->InitBuffer(xBufFp32, this->numLastDimAligned * sizeof(float)); // D * 4
        Ppipe->InitBuffer(yBufFp32, this->numLastDimAligned * sizeof(float)); // D * 4
        Ppipe->InitBuffer(smoothBuf, this->numLastDimAligned * sizeof(T_X));    // D * 2

        // 2 dynamic quant operator required 2 scale buffer.
        Ppipe->InitBuffer(scalesQue, BUFFER_NUM, 2 * ROW_FACTOR * sizeof(float));
    }

    __aicore__ inline void Process()
    {   
    }

private:
    __aicore__ inline void InitBaseParams(const AddRmsNormDynamicQuantRegbaseTilingData* tilingData)
    {
        this->numFirstDim = tilingData->numM;
        this->numCore = GetBlockNum();
        this->numLastDim = tilingData->numN;
        this->numLastDimAligned = CeilAlign(this->numLastDim, BLOCK_SIZE / sizeof(T_Y));

        this->firstDimPerCore = tilingData->mPerCore;
        this->firstDimPerCoreTail = tilingData->mLastCore;
        this->firstDimPerLoop = tilingData->baseM;

        this->lastDimLoopNum = 1;
        this->lastDimSliceLen = this->numLastDimAligned;
        this->lastDimSliceLenTail = 0;
        this->aveNum = tilingData->avgFactor;
        this->eps = tilingData->epsilon;

        this->blockIdx_ = GetBlockIdx();
        if (this->blockIdx_ == (this->numCore - 1)) {
            this->rowWork = this->firstDimPerCoreTail;
            this->rowStep = this->firstDimPerLoop <= this->rowWork ? this->firstDimPerLoop : this->rowWork;

        } else {
            this->rowWork = this->firstDimPerCore;
            this->rowStep = this->firstDimPerLoop;
        }
        this->rowTail_ = (this->rowWork % this->rowStep == 0) ? this->rowStep : (this->rowWork % this->rowStep);
        this->gmOffset_ = this->firstDimPerCore * this->numLastDim;
        
        this->smooth1Exist = tilingData->hasSmoothScale1;
        this->smooth2Exist = tilingData->hasSmoothScale2;
        this->betaExist = tilingData->hasBeta;
        this->y2Scale2Exist = tilingData->hasSmoothScale2;
    }

    __aicore__ inline void InitInGlobalTensors(
        GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR smooth1, GM_ADDR smooth2, GM_ADDR beta)
    {
        uint64_t gmLen = this->rowWork * this->numLastDim;
        x1Gm.SetGlobalBuffer((__gm__ T_X*)(x1) + this->blockIdx_ * this->gmOffset_, gmLen);
        x2Gm.SetGlobalBuffer((__gm__ T_X*)(x2) + this->blockIdx_ * this->gmOffset_, gmLen);
        gammaGm.SetGlobalBuffer((__gm__ T_X*)(gamma), this->numLastDim);
        if (this->smooth1Exist) {
            smooth1Gm.SetGlobalBuffer((__gm__ T_SMOOTH_SCALE*)(smooth1), this->numLastDim);
        }
        if (this->smooth2Exist) {
            smooth2Gm.SetGlobalBuffer((__gm__ T_SMOOTH_SCALE*)(smooth2), this->numLastDim);
        }
        if (this->betaExist) {
            betaGm.SetGlobalBuffer((__gm__ T_X*)(beta), this->numLastDim);
        }
    }

    __aicore__ inline void InitOutGlobalTensors(
        GM_ADDR y1, GM_ADDR y2, GM_ADDR x, GM_ADDR outScale1, GM_ADDR outScale2)
    {
        uint64_t gmLen = this->rowWork * this->numLastDim;
        y1Gm.SetGlobalBuffer((__gm__ T_Y*)(y1) + this->blockIdx_ * this->gmOffset_, gmLen);
        if (this->y2Scale2Exist) {
            y2Gm.SetGlobalBuffer((__gm__ T_Y*)(y2) + this->blockIdx_ * this->gmOffset_, gmLen);
        }
        xGm.SetGlobalBuffer((__gm__ T_X*)(x) + this->blockIdx_ * this->gmOffset_, gmLen);
        outScale1Gm.SetGlobalBuffer((__gm__ float*)(outScale1) + this->blockIdx_ * this->firstDimPerCore, this->rowWork);
        if (this->y2Scale2Exist) {
            outScale2Gm.SetGlobalBuffer((__gm__ float*)(outScale2) + this->blockIdx_ * this->firstDimPerCore, this->rowWork);
        }
    }

private:
    TPipe* Ppipe = nullptr;
    TQue<QuePosition::VECIN, BUFFER_NUM> inRowsQue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> yQue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> scalesQue;
    TBuf<TPosition::VECCALC> xBufFp32;
    TBuf<TPosition::VECCALC> yBufFp32;
    TBuf<TPosition::VECCALC> smoothBuf;

    GlobalTensor<T_X> x2Gm;
    GlobalTensor<T_X> x1Gm;
    GlobalTensor<T_X> smooth1Gm;
    GlobalTensor<T_X> gammaGm;
    GlobalTensor<T_X> smooth2Gm;
    GlobalTensor<T_X> betaGm;
    GlobalTensor<T_Y> y1Gm;
    GlobalTensor<T_Y> y2Gm;
    GlobalTensor<T_X> xGm;
    GlobalTensor<float> outScale1Gm;
    GlobalTensor<float> outScale2Gm;

    uint64_t numFirstDim;
    uint64_t numCore;
    uint64_t numLastDim;
    uint64_t firstDimPerCore;
    uint64_t numLastDimAligned;
    uint64_t firstDimPerCoreTail;
    uint64_t firstDimPerLoop;
    uint64_t lastDimLoopNum;
    uint64_t lastDimSliceLen;
    uint64_t lastDimSliceLenTail;

    float aveNum;
    float eps;

    uint64_t gmOffset_;
    uint64_t blockIdx_;
    uint64_t rowTail_;
    uint64_t rowStep;
    uint64_t rowWork;

    bool smooth1Exist;
    bool smooth2Exist;
    bool betaExist;
    bool y2Scale2Exist;
};

} // namespace AddRmsNormDynamicQuant

#endif // __ADD_RMS_NORM_DYNAMIC_QUANT_SINGLE_ROW_KERNEL_H_
