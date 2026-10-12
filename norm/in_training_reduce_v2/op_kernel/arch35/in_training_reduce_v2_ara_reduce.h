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
constexpr uint32_t ARA_GATHER_MAX_CHANNELS = 8;
static_assert(sizeof(decltype(DataCopyExtParams::srcStride)) >= sizeof(int64_t),
              "ARA GM source stride requires a 64-bit DataCopyExtParams field");

template <typename T_X>
__simd_callee__ inline void AraLoadAndAccumulate(__ubuf__ T_X* xUb, RegTensor<float>& xReg, RegTensor<float>& squareReg,
                                                 RegTensor<float>& sumAcc, RegTensor<float>& squareAcc, MaskReg& pregC,
                                                 MaskReg& pregFull, uint32_t offset)
{
    if constexpr (IsSameType<T_X, float>::value) {
        LoadAlign(xReg, xUb + offset);
    } else {
        RegTensor<T_X> xIn;
        LoadAlign<T_X, LoadDist::DIST_UNPACK_B16>(xIn, xUb + offset);
        Cast<float, T_X, castTraitB162B32>(xReg, xIn, pregC);
    }
    // fp32 直载不消费 pregC；用 zeroing mask 显式清掉尾 C 的无效 lane。
    ShiftLefts((RegTensor<uint32_t>&)xReg, (RegTensor<uint32_t>&)xReg, static_cast<int16_t>(0), pregC);
    Add(sumAcc, sumAcc, xReg, pregFull);
    Mul(squareReg, xReg, xReg, pregFull);
    Add(squareAcc, squareAcc, squareReg, pregFull);
}

__simd_vf__ inline void AraInitAccumulatorsVf(__ubuf__ float* sumUb, __ubuf__ float* squareSumUb, uint16_t cLoops)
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

template <typename T_X, uint16_t ROW_TAIL>
__simd_vf__ inline void AraAccumulateChunkVf(__ubuf__ T_X* xUb, __ubuf__ float* sumUb, __ubuf__ float* squareSumUb,
                                             uint16_t cLoops, uint16_t rowGroups, uint32_t currentC, uint32_t rowStride)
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
            AraLoadAndAccumulate<T_X>(xUb, xReg, squareReg, sumAcc0, squareAcc0, pregC, pregFull,
                                      rowBase * rowStride + cOffset);
            AraLoadAndAccumulate<T_X>(xUb, xReg, squareReg, sumAcc1, squareAcc1, pregC, pregFull,
                                      (rowBase + 1) * rowStride + cOffset);
            AraLoadAndAccumulate<T_X>(xUb, xReg, squareReg, sumAcc2, squareAcc2, pregC, pregFull,
                                      (rowBase + 2) * rowStride + cOffset);
            AraLoadAndAccumulate<T_X>(xUb, xReg, squareReg, sumAcc3, squareAcc3, pregC, pregFull,
                                      (rowBase + 3) * rowStride + cOffset);
        }

        uint32_t tailBase = static_cast<uint32_t>(rowGroups) * ARA_PAIRWISE_GROUP;
        if constexpr (ROW_TAIL > 0) {
            AraLoadAndAccumulate<T_X>(xUb, xReg, squareReg, sumAcc0, squareAcc0, pregC, pregFull,
                                      tailBase * rowStride + cOffset);
        }
        if constexpr (ROW_TAIL > 1) {
            AraLoadAndAccumulate<T_X>(xUb, xReg, squareReg, sumAcc1, squareAcc1, pregC, pregFull,
                                      (tailBase + 1) * rowStride + cOffset);
        }
        if constexpr (ROW_TAIL > 2) {
            AraLoadAndAccumulate<T_X>(xUb, xReg, squareReg, sumAcc2, squareAcc2, pregC, pregFull,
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

// 小 C 时将64个不同 R位置收集到一个寄存器，避免每行只使用少量有效 lane。
// Gather/Cast 结构复用 batch_norm 的 GatherParamForDtypeT；GM 搬运和输出 owner 不变。
template <typename T_X>
__simd_vf__ inline void AraAccumulateSmallChannelsVf(__ubuf__ T_X* xUb, __ubuf__ float* sumUb,
                                                     __ubuf__ float* squareSumUb, uint32_t currentR, uint32_t currentC,
                                                     uint32_t rowStride)
{
    RegTensor<uint32_t> rowOffsets;
    RegTensor<uint32_t> offsets;
    RegTensor<float> xReg;
    RegTensor<float> squareReg;
    RegTensor<float> sumAcc;
    RegTensor<float> squareAcc;
    RegTensor<float> reducedSum;
    RegTensor<float> reducedSquare;
    RegTensor<float> globalSum;
    RegTensor<float> globalSquare;
    MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
    AscendC::Reg::Arange((RegTensor<int32_t>&)rowOffsets, static_cast<int32_t>(0));
    Muls(rowOffsets, rowOffsets, rowStride, pregFull);
    uint16_t repeats = static_cast<uint16_t>((currentR + VL_FP32 - 1) / VL_FP32);

    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    for (uint16_t channel = 0; channel < currentC; ++channel) {
        Duplicate(sumAcc, static_cast<float>(0.0), pregFull);
        Duplicate(squareAcc, static_cast<float>(0.0), pregFull);
        uint32_t remaining = currentR;
        for (uint16_t repeat = 0; repeat < repeats; ++repeat) {
            MaskReg pregR = UpdateMask<float>(remaining);
            // ZEROING 同时使无效 lane 的索引为0，所有索引都落在本次已搬入的 UB 范围内。
            Adds(offsets, rowOffsets, static_cast<uint32_t>(channel), pregR);
            __ubuf__ T_X* rowBase = xUb + static_cast<uint32_t>(repeat) * VL_FP32 * rowStride;
            if constexpr (IsSameType<T_X, float>::value) {
                AscendC::Reg::Gather(xReg, rowBase, offsets, pregR);
            } else {
                uint32_t activeRows = currentR - static_cast<uint32_t>(repeat) * VL_FP32 - remaining;
                RegTensor<uint16_t> offsetsB16;
                RegTensor<T_X> gathered;
                RegTensor<T_X> unpacked;
                MaskReg pregB16 = UpdateMask<T_X>(activeRows);
                AscendC::Reg::Pack(offsetsB16, offsets);
                AscendC::Reg::Gather(gathered, rowBase, offsetsB16, pregB16);
                AscendC::Reg::UnPack((RegTensor<uint32_t>&)unpacked, (RegTensor<uint16_t>&)gathered);
                Cast<float, T_X, castTraitB162B32>(xReg, unpacked, pregR);
            }
            ShiftLefts((RegTensor<uint32_t>&)xReg, (RegTensor<uint32_t>&)xReg, static_cast<int16_t>(0), pregR);
            Add(sumAcc, sumAcc, xReg, pregFull);
            Mul(squareReg, xReg, xReg, pregFull);
            Add(squareAcc, squareAcc, squareReg, pregFull);
        }
        AscendC::Reg::Reduce<AscendC::Reg::ReduceType::SUM>(reducedSum, sumAcc, pregFull);
        AscendC::Reg::Reduce<AscendC::Reg::ReduceType::SUM>(reducedSquare, squareAcc, pregFull);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(globalSum, sumUb + channel);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(globalSquare, squareSumUb + channel);
        Add(reducedSum, reducedSum, globalSum, pregFull);
        Add(reducedSquare, reducedSquare, globalSquare, pregFull);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(sumUb + channel, reducedSum, pregFull);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(squareSumUb + channel, reducedSquare, pregFull);
    }
}

template <typename T_X>
class INTrainingReduceV2ARAReduce {
public:
    using TSum = float;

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
        sumGm_.SetGlobalBuffer((__gm__ TSum*)sum, totalRows_);
        squareSumGm_.SetGlobalBuffer((__gm__ TSum*)squareSum, totalRows_);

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

            LocalTensor<TSum> sumLocal = outQueueSum_.AllocTensor<TSum>();
            LocalTensor<TSum> squareSumLocal = outQueueSquareSum_.AllocTensor<TSum>();
            InitAccumulators(sumLocal, squareSumLocal);

            for (uint64_t chunkIdx = 0; chunkIdx < numChunks_; ++chunkIdx) {
                uint32_t currentR = static_cast<uint32_t>(
                    chunkIdx + 1 == numChunks_ ? numR_ - (numChunks_ - 1) * rFactor_ : rFactor_);
                uint64_t xOffset = nIdx * numR_ * numC_ + chunkIdx * rFactor_ * numC_ + cOffset;
                uint32_t rowStride = numC_ <= ARA_GATHER_MAX_CHANNELS && numR_ >= VL_FP32 ?
                                         currentC :
                                         ops::CeilAlign(static_cast<uint32_t>(currentC * sizeof(T_X)),
                                                        static_cast<uint32_t>(BLOCK_SIZE)) /
                                             sizeof(T_X);
                CopyInX(xOffset, currentR, currentC, rowStride);
                LocalTensor<T_X> xLocal = inQueueX_.DeQue<T_X>();
                AccumulateChunk(xLocal, sumLocal, squareSumLocal, currentR, currentC, rowStride);
                inQueueX_.FreeTensor(xLocal);
            }

            outQueueSum_.EnQue<TSum>(sumLocal);
            outQueueSquareSum_.EnQue<TSum>(squareSumLocal);
            CopyOut(nIdx * numC_ + cOffset, currentC);
        }
    }

private:
    __aicore__ inline void InitAccumulators(LocalTensor<TSum>& sumLocal, LocalTensor<TSum>& squareSumLocal)
    {
        __ubuf__ float* sumUb = (__ubuf__ float*)sumLocal.GetPhyAddr();
        __ubuf__ float* squareSumUb = (__ubuf__ float*)squareSumLocal.GetPhyAddr();
        uint16_t cLoops = static_cast<uint16_t>((tileCLen_ + VL_FP32 - 1) / VL_FP32);
        asc_vf_call<AraInitAccumulatorsVf>(sumUb, squareSumUb, cLoops);
    }

    __aicore__ inline void CopyInX(uint64_t offset, uint32_t currentR, uint32_t currentC, uint32_t rowStride)
    {
        LocalTensor<T_X> xLocal = inQueueX_.AllocTensor<T_X>();
        // 小 C 的单个 C tile 覆盖全部通道，按连续 [R,C] 搬入，避免逐行短 DMA。
        bool contiguous = numC_ <= ARA_GATHER_MAX_CHANNELS && numR_ >= VL_FP32;
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(contiguous ? 1 : currentR),
            static_cast<uint32_t>((contiguous ? currentR : 1) * currentC * sizeof(T_X)),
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

    __aicore__ inline void AccumulateChunk(const LocalTensor<T_X>& xLocal, LocalTensor<TSum>& sumLocal,
                                           LocalTensor<TSum>& squareSumLocal, uint32_t currentR, uint32_t currentC,
                                           uint32_t rowStride)
    {
        __ubuf__ T_X* xUb = (__ubuf__ T_X*)xLocal.GetPhyAddr();
        __ubuf__ float* sumUb = (__ubuf__ float*)sumLocal.GetPhyAddr();
        __ubuf__ float* squareSumUb = (__ubuf__ float*)squareSumLocal.GetPhyAddr();
        uint16_t cLoops = static_cast<uint16_t>((currentC + VL_FP32 - 1) / VL_FP32);
        uint16_t rowGroups = static_cast<uint16_t>(currentR / ARA_PAIRWISE_GROUP);
        uint16_t rowTail = static_cast<uint16_t>(currentR % ARA_PAIRWISE_GROUP);

        if (numC_ <= ARA_GATHER_MAX_CHANNELS && numR_ >= VL_FP32) {
            asc_vf_call<AraAccumulateSmallChannelsVf<T_X>>(xUb, sumUb, squareSumUb, currentR, currentC, rowStride);
            return;
        }
        switch (rowTail) {
            case 0:
                asc_vf_call<AraAccumulateChunkVf<T_X, 0>>(xUb, sumUb, squareSumUb, cLoops, rowGroups, currentC,
                                                          rowStride);
                break;
            case 1:
                asc_vf_call<AraAccumulateChunkVf<T_X, 1>>(xUb, sumUb, squareSumUb, cLoops, rowGroups, currentC,
                                                          rowStride);
                break;
            case 2:
                asc_vf_call<AraAccumulateChunkVf<T_X, 2>>(xUb, sumUb, squareSumUb, cLoops, rowGroups, currentC,
                                                          rowStride);
                break;
            default:
                asc_vf_call<AraAccumulateChunkVf<T_X, 3>>(xUb, sumUb, squareSumUb, cLoops, rowGroups, currentC,
                                                          rowStride);
                break;
        }
    }

    __aicore__ inline void CopyOut(uint64_t offset, uint32_t currentC)
    {
        LocalTensor<TSum> sumLocal = outQueueSum_.DeQue<TSum>();
        LocalTensor<TSum> squareSumLocal = outQueueSquareSum_.DeQue<TSum>();
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(1),
            static_cast<uint32_t>(currentC * sizeof(TSum)),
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
    GlobalTensor<TSum> sumGm_;
    GlobalTensor<TSum> squareSumGm_;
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
