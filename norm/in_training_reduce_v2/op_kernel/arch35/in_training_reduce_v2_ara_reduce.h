/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file in_training_reduce_v2_ara_reduce.h
 * \brief NHWC ARA reduce：输入抽象为 [N, R, C]，输出为扁平 [N, C] 的 fp32 双统计量。
 */

#ifndef IN_TRAINING_REDUCE_V2_ARA_REDUCE_H_
#define IN_TRAINING_REDUCE_V2_ARA_REDUCE_H_

#include "in_training_reduce_v2_common.h"

namespace INTrainingReduceV2Ops {
using namespace AscendC;
using AscendC::Reg::CreateMask;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::LoadDist;
using AscendC::Reg::LocalMemBar;
using AscendC::Reg::MaskPattern;
using AscendC::Reg::MaskReg;
using AscendC::Reg::MemType;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreAlign;
using AscendC::Reg::UpdateMask;

constexpr uint32_t ARA_PAIRWISE_GROUP = 4;
static_assert(sizeof(decltype(DataCopyExtParams::srcStride)) >= sizeof(int64_t),
              "ARA GM source stride requires a 64-bit DataCopyExtParams field");

template <typename T_X>
class INTrainingReduceV2ARAReduce {
public:
    using T_SUM = float;

    __aicore__ inline explicit INTrainingReduceV2ARAReduce(const INTrainingReduceV2ARAReduceTilingData* tilingData)
    {
        blockIdx_ = GetBlockIdx();
        numR_ = tilingData->numR;
        numC_ = tilingData->numC;
        totalTiles_ = tilingData->totalTiles;
        tilesPerCore_ = tilingData->tilesPerCore;
        cOuter_ = tilingData->cOuter;
        tileCLen_ = tilingData->tileCLen;
        tileCTail_ = tilingData->tileCTail;
        rFactor_ = tilingData->rFactor;
        numChunks_ = tilingData->numChunks;
        totalRows_ = tilingData->totalRows;
        totalElements_ = tilingData->totalElements;
        inputBufferBytes_ = tilingData->inputBufferBytes;
        outputBufferBytes_ = tilingData->outputBufferBytes;
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR sum, GM_ADDR squareSum)
    {
        xGm_.SetGlobalBuffer((__gm__ T_X*)x, totalElements_);
        sumGm_.SetGlobalBuffer((__gm__ T_SUM*)sum, totalRows_);
        squareSumGm_.SetGlobalBuffer((__gm__ T_SUM*)squareSum, totalRows_);

        pipe_.InitBuffer(inQueueX_, DOUBLE_BUFFER_NUM, inputBufferBytes_);
        pipe_.InitBuffer(outQueueSum_, 1, outputBufferBytes_);
        pipe_.InitBuffer(outQueueSquareSum_, 1, outputBufferBytes_);
    }

    __aicore__ inline void Process()
    {
        uint64_t beginTile = blockIdx_ * tilesPerCore_;
        if (beginTile >= totalTiles_) {
            return;
        }
        uint64_t endTile = beginTile +
                           (tilesPerCore_ < totalTiles_ - beginTile ? tilesPerCore_ : totalTiles_ - beginTile);

        for (uint64_t tileIdx = beginTile; tileIdx < endTile; ++tileIdx) {
            uint64_t nIdx = tileIdx / cOuter_;
            uint64_t cTileIdx = tileIdx % cOuter_;
            uint32_t currentC = static_cast<uint32_t>(cTileIdx + 1 == cOuter_ ? tileCTail_ : tileCLen_);
            uint64_t cOffset = cTileIdx * tileCLen_;

            LocalTensor<T_SUM> sumLocal = outQueueSum_.AllocTensor<T_SUM>();
            LocalTensor<T_SUM> squareSumLocal = outQueueSquareSum_.AllocTensor<T_SUM>();
            InitAccumulators(sumLocal, squareSumLocal);

            for (uint64_t chunkIdx = 0; chunkIdx < numChunks_; ++chunkIdx) {
                uint32_t currentR = static_cast<uint32_t>(
                    chunkIdx + 1 == numChunks_ ? numR_ - (numChunks_ - 1) * rFactor_ : rFactor_);
                uint64_t xOffset = nIdx * numR_ * numC_ + chunkIdx * rFactor_ * numC_ + cOffset;
                uint32_t rowStride = ops::CeilAlign(static_cast<uint32_t>(currentC * sizeof(T_X)),
                                                    static_cast<uint32_t>(BLOCK_SIZE)) /
                                     sizeof(T_X);
                CopyInX(xOffset, currentR, currentC, rowStride);
                LocalTensor<T_X> xLocal = inQueueX_.DeQue<T_X>();
                AccumulateChunk(xLocal, sumLocal, squareSumLocal, currentR, currentC, rowStride);
                inQueueX_.FreeTensor(xLocal);
            }

            outQueueSum_.EnQue<T_SUM>(sumLocal);
            outQueueSquareSum_.EnQue<T_SUM>(squareSumLocal);
            CopyOut(nIdx * numC_ + cOffset, currentC);
        }
    }

private:
    __aicore__ inline void InitAccumulators(LocalTensor<T_SUM>& sumLocal, LocalTensor<T_SUM>& squareSumLocal)
    {
        __ubuf__ float* sumUb = (__ubuf__ float*)sumLocal.GetPhyAddr();
        __ubuf__ float* squareSumUb = (__ubuf__ float*)squareSumLocal.GetPhyAddr();
        uint16_t cLoops = static_cast<uint16_t>((tileCLen_ + VL_FP32 - 1) / VL_FP32);
        __VEC_SCOPE__
        {
            RegTensor<float> zero;
            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            Duplicate(zero, static_cast<float>(0.0), pregFull);
            for (uint16_t cLoop = 0; cLoop < cLoops; ++cLoop) {
                uint32_t offset = cLoop * VL_FP32;
                StoreAlign(sumUb + offset, zero, pregFull);
                StoreAlign(squareSumUb + offset, zero, pregFull);
            }
        }
    }

    __aicore__ inline void CopyInX(uint64_t offset, uint32_t currentR, uint32_t currentC, uint32_t rowStride)
    {
        LocalTensor<T_X> xLocal = inQueueX_.AllocTensor<T_X>();
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(currentR),
            static_cast<uint32_t>(currentC * sizeof(T_X)),
            CalcINTrainingReduceV2ARASrcStrideBytes(numC_, currentC, sizeof(T_X)),
            static_cast<int64_t>(0),
            0,
        };
        DataCopyPadExtParams<T_X> padParams{
            currentC != rowStride,
            static_cast<uint8_t>(0),
            static_cast<uint8_t>(0),
            static_cast<T_X>(0.0),
        };
        DataCopyPad(xLocal, xGm_[offset], copyParams, padParams);
        inQueueX_.EnQue(xLocal);
    }

    __aicore__ inline void AccumulateChunk(LocalTensor<T_X>& xLocal, LocalTensor<T_SUM>& sumLocal,
                                           LocalTensor<T_SUM>& squareSumLocal, uint32_t currentR, uint32_t currentC,
                                           uint32_t rowStride)
    {
        __ubuf__ T_X* xUb = (__ubuf__ T_X*)xLocal.GetPhyAddr();
        __ubuf__ float* sumUb = (__ubuf__ float*)sumLocal.GetPhyAddr();
        __ubuf__ float* squareSumUb = (__ubuf__ float*)squareSumLocal.GetPhyAddr();
        uint16_t cLoops = static_cast<uint16_t>((currentC + VL_FP32 - 1) / VL_FP32);
        uint16_t rowGroups = static_cast<uint16_t>(currentR / ARA_PAIRWISE_GROUP);
        uint16_t rowTail = static_cast<uint16_t>(currentR % ARA_PAIRWISE_GROUP);

        __VEC_SCOPE__
        {
            RegTensor<float> globalSum;
            RegTensor<float> globalSquareSum;
            RegTensor<float> sumAcc0;
            RegTensor<float> sumAcc1;
            RegTensor<float> sumAcc2;
            RegTensor<float> sumAcc3;
            RegTensor<float> squareAcc0;
            RegTensor<float> squareAcc1;
            RegTensor<float> squareAcc2;
            RegTensor<float> squareAcc3;
            RegTensor<float> xReg;
            RegTensor<float> squareReg;
            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            uint32_t sregC = currentC;

            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            for (uint16_t cLoop = 0; cLoop < cLoops; ++cLoop) {
                MaskReg pregC = UpdateMask<float>(sregC);
                uint32_t cOffset = cLoop * VL_FP32;
                LoadAlign(globalSum, sumUb + cOffset);
                LoadAlign(globalSquareSum, squareSumUb + cOffset);
                Duplicate(sumAcc0, static_cast<float>(0.0), pregFull);
                Duplicate(sumAcc1, static_cast<float>(0.0), pregFull);
                Duplicate(sumAcc2, static_cast<float>(0.0), pregFull);
                Duplicate(sumAcc3, static_cast<float>(0.0), pregFull);
                Duplicate(squareAcc0, static_cast<float>(0.0), pregFull);
                Duplicate(squareAcc1, static_cast<float>(0.0), pregFull);
                Duplicate(squareAcc2, static_cast<float>(0.0), pregFull);
                Duplicate(squareAcc3, static_cast<float>(0.0), pregFull);

                for (uint16_t group = 0; group < rowGroups; ++group) {
                    uint32_t rowBase = static_cast<uint32_t>(group) * ARA_PAIRWISE_GROUP;
                    LoadAndAccumulate(xUb, xReg, squareReg, sumAcc0, squareAcc0, pregC, pregFull,
                                      rowBase * rowStride + cOffset);
                    LoadAndAccumulate(xUb, xReg, squareReg, sumAcc1, squareAcc1, pregC, pregFull,
                                      (rowBase + 1) * rowStride + cOffset);
                    LoadAndAccumulate(xUb, xReg, squareReg, sumAcc2, squareAcc2, pregC, pregFull,
                                      (rowBase + 2) * rowStride + cOffset);
                    LoadAndAccumulate(xUb, xReg, squareReg, sumAcc3, squareAcc3, pregC, pregFull,
                                      (rowBase + 3) * rowStride + cOffset);
                }

                uint32_t tailBase = static_cast<uint32_t>(rowGroups) * ARA_PAIRWISE_GROUP;
                if (rowTail > 0) {
                    LoadAndAccumulate(xUb, xReg, squareReg, sumAcc0, squareAcc0, pregC, pregFull,
                                      tailBase * rowStride + cOffset);
                }
                if (rowTail > 1) {
                    LoadAndAccumulate(xUb, xReg, squareReg, sumAcc1, squareAcc1, pregC, pregFull,
                                      (tailBase + 1) * rowStride + cOffset);
                }
                if (rowTail > 2) {
                    LoadAndAccumulate(xUb, xReg, squareReg, sumAcc2, squareAcc2, pregC, pregFull,
                                      (tailBase + 2) * rowStride + cOffset);
                }

                Add(sumAcc0, sumAcc0, sumAcc1, pregFull);
                Add(sumAcc2, sumAcc2, sumAcc3, pregFull);
                Add(sumAcc0, sumAcc0, sumAcc2, pregFull);
                Add(squareAcc0, squareAcc0, squareAcc1, pregFull);
                Add(squareAcc2, squareAcc2, squareAcc3, pregFull);
                Add(squareAcc0, squareAcc0, squareAcc2, pregFull);
                Add(globalSum, globalSum, sumAcc0, pregFull);
                Add(globalSquareSum, globalSquareSum, squareAcc0, pregFull);
                StoreAlign(sumUb + cOffset, globalSum, pregFull);
                StoreAlign(squareSumUb + cOffset, globalSquareSum, pregFull);
            }
        }
    }

    __aicore__ inline void LoadAndAccumulate(__ubuf__ T_X* xUb, RegTensor<float>& xReg, RegTensor<float>& squareReg,
                                             RegTensor<float>& sumAcc, RegTensor<float>& squareAcc, MaskReg& pregC,
                                             MaskReg& pregFull, uint32_t offset)
    {
        LoadTensorForDtypeTIn<T_X>(xUb, xReg, pregC, offset);
        // fp32 直载不消费 pregC；用 zeroing mask 显式清掉尾 C 的无效 lane。
        ShiftLefts((RegTensor<uint32_t>&)xReg, (RegTensor<uint32_t>&)xReg, static_cast<int16_t>(0), pregC);
        Add(sumAcc, sumAcc, xReg, pregFull);
        Mul(squareReg, xReg, xReg, pregFull);
        Add(squareAcc, squareAcc, squareReg, pregFull);
    }

    __aicore__ inline void CopyOut(uint64_t offset, uint32_t currentC)
    {
        LocalTensor<T_SUM> sumLocal = outQueueSum_.DeQue<T_SUM>();
        LocalTensor<T_SUM> squareSumLocal = outQueueSquareSum_.DeQue<T_SUM>();
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(1),
            static_cast<uint32_t>(currentC * sizeof(T_SUM)),
            static_cast<uint32_t>(0),
            static_cast<uint32_t>(0),
            0,
        };
        DataCopyPad(sumGm_[offset], sumLocal, copyParams);
        DataCopyPad(squareSumGm_[offset], squareSumLocal, copyParams);
        outQueueSum_.FreeTensor(sumLocal);
        outQueueSquareSum_.FreeTensor(squareSumLocal);
    }

private:
    TPipe pipe_;
    GlobalTensor<T_X> xGm_;
    GlobalTensor<T_SUM> sumGm_;
    GlobalTensor<T_SUM> squareSumGm_;
    TQue<QuePosition::VECIN, 1> inQueueX_;
    TQue<QuePosition::VECOUT, 1> outQueueSum_;
    TQue<QuePosition::VECOUT, 1> outQueueSquareSum_;

    uint64_t blockIdx_{0};
    uint64_t numR_{0};
    uint64_t numC_{0};
    uint64_t totalTiles_{0};
    uint64_t tilesPerCore_{0};
    uint64_t cOuter_{0};
    uint64_t tileCLen_{0};
    uint64_t tileCTail_{0};
    uint64_t rFactor_{0};
    uint64_t numChunks_{0};
    uint64_t totalRows_{0};
    uint64_t totalElements_{0};
    uint64_t inputBufferBytes_{0};
    uint64_t outputBufferBytes_{0};
};
} // namespace INTrainingReduceV2Ops

#endif // IN_TRAINING_REDUCE_V2_ARA_REDUCE_H_
