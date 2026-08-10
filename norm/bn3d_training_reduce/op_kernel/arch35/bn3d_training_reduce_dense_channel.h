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
 * \file bn3d_training_reduce_dense_channel.h
 * \brief DENSE_CHANNEL 路线：通道独占，跨 N 与全部空间轴归约，只保留 C。
 *
 * 与 INTrainingReduceV2 的结构差异：
 *   INTrainingReduceV2 输出 per-(n,c)，每行都要做一次水平 ReduceSum；
 *   本算子只输出 per-c，因此用一对 VL 宽的 fp32 向量累加器跨 N 和 R0 累加，
 *   整个通道结束后才做一次水平 ReduceSum。累加器跨 tile 存活在 UB（RegTensor 出了
 *   __VEC_SCOPE__ 就失效），进出 scope 用 DataCopy<float, DIST_NORM> 全宽读写。
 *
 * Σx 折叠原始 x，Σx² 先逐元素平方再折叠——(a+b)² ≠ a²+b²，两者必须各自持有独立累加器。
 * fp16 / bf16 输入先提升 fp32 再平方，禁止低精度下先平方。
 */
#ifndef BN3D_TRAINING_REDUCE_DENSE_CHANNEL_H_
#define BN3D_TRAINING_REDUCE_DENSE_CHANNEL_H_

#include "bn3d_training_reduce_common.h"

namespace BN3DTrainingReduceOps {
using namespace AscendC;

constexpr uint32_t ALIGN_32_FACTOR = 32;
// 累加器缓存：前 VL_FP32 个 fp32 存 Σx，后 VL_FP32 个存 Σx²，两段互不重叠。
constexpr uint32_t ACC_SLOT_NUM = 2;

template <typename T_X>
class BN3DTrainingReduceDenseChannel {
public:
    using T_SUM = float; // 两个输出恒 fp32

    __aicore__ inline explicit BN3DTrainingReduceDenseChannel(
        const BN3DTrainingReduceDenseChannelTilingData* tilingData)
    {
        blockIdx_ = GetBlockIdx();

        numN_ = tilingData->numN;
        numC_ = tilingData->numC;
        numR0_ = tilingData->numR0;
        r0Align_ = tilingData->r0Align;
        usedCoreNum_ = tilingData->usedCoreNum;
        cPerCore_ = tilingData->cPerCore;
        cRound_ = tilingData->cRound;
        nTile_ = static_cast<uint32_t>(tilingData->nTile);
        isSubR_ = tilingData->isSubR;
        r0Factor_ = static_cast<uint32_t>(tilingData->r0Factor);
        numChunks_ = static_cast<uint32_t>(tilingData->numChunks);
        tailLen_ = static_cast<uint32_t>(tilingData->tailLen);
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR sum, GM_ADDR squareSum)
    {
        // C == 0 时 Host 已短路，此处不会有归约任务；仍做防御性返回。
        if (usedCoreNum_ == 0) {
            return;
        }

        const uint64_t gmLen = numN_ * numC_ * numR0_;
        xGm_.SetGlobalBuffer((__gm__ T_X*)x, gmLen);
        sumGm_.SetGlobalBuffer((__gm__ T_SUM*)sum, numC_);
        squareSumGm_.SetGlobalBuffer((__gm__ T_SUM*)squareSum, numC_);

        // 输入 tile：全载路径为 nTile 行 × r0Align；sub-R 路径为单行的一个 r0Factor 分块。
        const uint64_t inTileElems = (isSubR_ != 0) ? static_cast<uint64_t>(r0Factor_) : (nTile_ * r0Align_);
        pipe_.InitBuffer(inQueueX_, DOUBLE_BUFFER_NUM,
                         ops::CeilAlign(inTileElems * sizeof(T_X), static_cast<uint64_t>(BLOCK_SIZE)));
        pipe_.InitBuffer(outQueueSum_, DOUBLE_BUFFER_NUM,
                         ops::CeilAlign(cRound_ * sizeof(T_SUM), static_cast<uint64_t>(BLOCK_SIZE)));
        pipe_.InitBuffer(outQueueSquareSum_, DOUBLE_BUFFER_NUM,
                         ops::CeilAlign(cRound_ * sizeof(T_SUM), static_cast<uint64_t>(BLOCK_SIZE)));
        pipe_.InitBuffer(accBuf_, ACC_SLOT_NUM * VL_FP32 * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        if (usedCoreNum_ == 0 || static_cast<uint64_t>(blockIdx_) >= usedCoreNum_) {
            return;
        }

        // 按通道分核：一个通道只由一个核负责，写回责任唯一，无跨核归并。
        const uint64_t cStart = static_cast<uint64_t>(blockIdx_) * cPerCore_;
        if (cStart >= numC_) {
            return;
        }
        const uint64_t cEnd = (cStart + cPerCore_ > numC_) ? numC_ : (cStart + cPerCore_);

        LocalTensor<float> accLocal = accBuf_.Get<float>();
        __local_mem__ float* accUb = (__local_mem__ float*)accLocal.GetPhyAddr();

        for (uint64_t cBase = cStart; cBase < cEnd; cBase += cRound_) {
            const uint32_t curRound = static_cast<uint32_t>(
                ((cBase + cRound_) > cEnd) ? (cEnd - cBase) : cRound_);

            LocalTensor<T_SUM> sumLocal = outQueueSum_.AllocTensor<T_SUM>();
            LocalTensor<T_SUM> squareSumLocal = outQueueSquareSum_.AllocTensor<T_SUM>();
            __local_mem__ float* sumUb = (__local_mem__ float*)sumLocal.GetPhyAddr();
            __local_mem__ float* squareSumUb = (__local_mem__ float*)squareSumLocal.GetPhyAddr();

            for (uint32_t j = 0; j < curRound; ++j) {
                const uint64_t c = cBase + j;
                ResetAcc(accUb);
                if (isSubR_ != 0) {
                    AccumulateChannelSubR(c, accUb);
                } else {
                    AccumulateChannelFull(c, accUb);
                }
                FinalizeChannel(accUb, sumUb, squareSumUb, j);
            }

            outQueueSum_.EnQue<T_SUM>(sumLocal);
            outQueueSquareSum_.EnQue<T_SUM>(squareSumLocal);
            CopyOutSumSquareSum(cBase, curRound);
        }
    }

private:
    // ---------- R0 全载：一次 DataCopyPad 搬 cnt 个 n 行 ----------
    // 同一通道跨 N 的步长是 numC * numR0，用 srcStride 跳过其他通道，避免逐行发搬运。
    __aicore__ inline void CopyInRows(uint64_t c, uint64_t nBase, uint16_t cnt)
    {
        LocalTensor<T_X> xLocal = inQueueX_.AllocTensor<T_X>();
        const uint64_t offset = nBase * numC_ * numR0_ + c * numR0_;
        DataCopyExtParams extParams{
            cnt,                                                                  // blockCount
            static_cast<uint32_t>(numR0_ * sizeof(T_X)),                          // blockLen
            static_cast<uint32_t>((numC_ - 1) * numR0_ * sizeof(T_X)),            // srcStride
            static_cast<uint32_t>((r0Align_ - numR0_) * sizeof(T_X) / ALIGN_32_FACTOR), // dstStride
            0                                                                     // rsv
        };
        DataCopyPadExtParams<T_X> padParams{false, static_cast<uint8_t>(0), static_cast<uint8_t>(0),
                                            static_cast<T_X>(0)};
        DataCopyPad(xLocal, xGm_[offset], extParams, padParams);
        inQueueX_.EnQue(xLocal);
    }

    __aicore__ inline void AccumulateChannelFull(uint64_t c, __local_mem__ float* accUb)
    {
        for (uint64_t nBase = 0; nBase < numN_; nBase += nTile_) {
            const uint16_t cnt =
                static_cast<uint16_t>(((nBase + nTile_) > numN_) ? (numN_ - nBase) : nTile_);
            CopyInRows(c, nBase, cnt);
            LocalTensor<T_X> xLocal = inQueueX_.DeQue<T_X>();
            __local_mem__ T_X* xUb = (__local_mem__ T_X*)xLocal.GetPhyAddr();
            AccumulateRows(xUb, accUb, cnt, static_cast<uint32_t>(r0Align_), static_cast<uint32_t>(numR0_));
            inQueueX_.FreeTensor(xLocal);
        }
    }

    // ---------- sub-R：单行 R0 超单次 UB 容量，按 r0Factor 分块搬入并累加 ----------
    __aicore__ inline void AccumulateChannelSubR(uint64_t c, __local_mem__ float* accUb)
    {
        for (uint64_t n = 0; n < numN_; ++n) {
            const uint64_t rowOffset = n * numC_ * numR0_ + c * numR0_;
            for (uint32_t k = 0; k < numChunks_; ++k) {
                const uint32_t curLen = (k == numChunks_ - 1) ? tailLen_ : r0Factor_;
                LocalTensor<T_X> xLocal = inQueueX_.AllocTensor<T_X>();
                DataCopyExtParams extParams{
                    1,                                          // blockCount
                    static_cast<uint32_t>(curLen * sizeof(T_X)), // blockLen
                    0,                                          // srcStride
                    0,                                          // dstStride
                    0                                           // rsv
                };
                DataCopyPadExtParams<T_X> padParams{false, static_cast<uint8_t>(0), static_cast<uint8_t>(0),
                                                    static_cast<T_X>(0)};
                DataCopyPad(xLocal, xGm_[rowOffset + static_cast<uint64_t>(k) * r0Factor_], extParams, padParams);
                inQueueX_.EnQue(xLocal);

                LocalTensor<T_X> xIn = inQueueX_.DeQue<T_X>();
                __local_mem__ T_X* xUb = (__local_mem__ T_X*)xIn.GetPhyAddr();
                AccumulateRows(xUb, accUb, 1, 0, curLen);
                inQueueX_.FreeTensor(xIn);
            }
        }
    }

    // ---------- VF：把 UB 中 rows 行、每行 validLen 个有效元素累进 UB 累加器 ----------
    __aicore__ inline void AccumulateRows(__local_mem__ T_X* xUb, __local_mem__ float* accUb, uint16_t rows,
                                          uint32_t rowStride, uint32_t validLen)
    {
        const uint16_t chunks = static_cast<uint16_t>((validLen + VL_FP32 - 1) / VL_FP32);
        __VEC_SCOPE__
        {
            RegTensor<float> accSum;
            RegTensor<float> accSq;
            RegTensor<float> x;
            RegTensor<float> xSquare;
            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();

            DataCopy<float, LoadDist::DIST_NORM>(accSum, accUb);
            DataCopy<float, LoadDist::DIST_NORM>(accSq, accUb + VL_FP32);

            for (uint16_t i = 0; i < rows; ++i) {
                const uint32_t baseOffset = i * rowStride;
                uint32_t width = validLen; // UpdateMask 按引用逐次消耗，故每行重置
                for (uint16_t k = 0; k < chunks; ++k) {
                    MaskReg preg = UpdateMask<float>(width);
                    LoadTensorForDtypeTIn<T_X>(xUb, x, preg, baseOffset + k * VL_FP32);
                    // 尾块无效 lane 先清零，再以全掩码累加。
                    // 不能直接用 preg 累加：ZEROING 语义会把累加器在无效 lane 上清掉。
                    ShiftLefts((RegTensor<uint32_t>&)x, (RegTensor<uint32_t>&)x, static_cast<int16_t>(0), preg);
                    Add(accSum, accSum, x, pregFull);
                    Mul(xSquare, x, x, pregFull); // 已清零的 lane 平方后仍为 0，不污染 Σx²
                    Add(accSq, accSq, xSquare, pregFull);
                }
            }

            DataCopy<float, StoreDist::DIST_NORM>(accUb, accSum, pregFull);
            DataCopy<float, StoreDist::DIST_NORM>(accUb + VL_FP32, accSq, pregFull);
        }
    }

    __aicore__ inline void ResetAcc(__local_mem__ float* accUb)
    {
        __VEC_SCOPE__
        {
            RegTensor<float> zero;
            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            Duplicate(zero, static_cast<float>(0.0), pregFull);
            DataCopy<float, StoreDist::DIST_NORM>(accUb, zero, pregFull);
            DataCopy<float, StoreDist::DIST_NORM>(accUb + VL_FP32, zero, pregFull);
        }
    }

    // 整个通道累加完毕后才做的唯一一次水平归约。
    __aicore__ inline void FinalizeChannel(__local_mem__ float* accUb, __local_mem__ float* sumUb,
                                           __local_mem__ float* squareSumUb, uint32_t slot)
    {
        __VEC_SCOPE__
        {
            RegTensor<float> accSum;
            RegTensor<float> accSq;
            RegTensor<float> vSum;
            RegTensor<float> vSquare;
            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();

            DataCopy<float, LoadDist::DIST_NORM>(accSum, accUb);
            DataCopy<float, LoadDist::DIST_NORM>(accSq, accUb + VL_FP32);
            ReduceSum(vSum, accSum, pregFull);
            ReduceSum(vSquare, accSq, pregFull);
            StoreOneFp32(sumUb, vSum, pregOne, slot);
            StoreOneFp32(squareSumUb, vSquare, pregOne, slot);
        }
    }

    __aicore__ inline void CopyOutSumSquareSum(uint64_t cBase, uint32_t cnt)
    {
        LocalTensor<T_SUM> sumLocal = outQueueSum_.DeQue<T_SUM>();
        LocalTensor<T_SUM> squareSumLocal = outQueueSquareSum_.DeQue<T_SUM>();
        DataCopyExtParams copyParams{
            1,                                          // blockCount
            static_cast<uint32_t>(cnt * sizeof(T_SUM)), // blockLen
            0,                                          // srcStride
            0,                                          // dstStride
            0                                           // rsv
        };
        // 两个输出地址完全独立，先后写回互不覆盖。
        DataCopyPad(sumGm_[cBase], sumLocal, copyParams);
        DataCopyPad(squareSumGm_[cBase], squareSumLocal, copyParams);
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
    TBuf<TPosition::VECCALC> accBuf_;

    int64_t blockIdx_{0};
    uint64_t numN_{0};
    uint64_t numC_{0};
    uint64_t numR0_{0};
    uint64_t r0Align_{0};
    uint64_t usedCoreNum_{0};
    uint64_t cPerCore_{0};
    uint64_t cRound_{0};
    uint32_t nTile_{0};
    uint64_t isSubR_{0};
    uint32_t r0Factor_{0};
    uint32_t numChunks_{0};
    uint32_t tailLen_{0};
};
} // namespace BN3DTrainingReduceOps
#endif // BN3D_TRAINING_REDUCE_DENSE_CHANNEL_H_
