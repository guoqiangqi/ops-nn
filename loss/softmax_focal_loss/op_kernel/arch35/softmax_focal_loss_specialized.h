/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SOFTMAX_FOCAL_LOSS_SPECIALIZED_H
#define SOFTMAX_FOCAL_LOSS_SPECIALIZED_H

#include "softmax_focal_loss_nd_vec.h"

namespace SoftmaxFocalLoss {

template <typename T, typename TW, uint64_t hasWeight>
__aicore__ inline void SoftmaxFocalLossND<T, TW, hasWeight>::DenseRowsVec(__ubuf__ T* pred, __ubuf__ int32_t* target,
                                                                          __ubuf__ TW* weight, __ubuf__ float* output,
                                                                          uint32_t count)
{
    uint16_t repeats = static_cast<uint16_t>((count + VL_FP32 - 1) / VL_FP32);
    float gamma = gamma_;
    float alpha = alpha_;
    __VEC_SCOPE__
    {
        RegTensor<float> p32;
        RegTensor<float> t32;
        RegTensor<float> w32;
        RegTensor<float> ce;
        RegTensor<float> fw;
        RegTensor<float> result;
        for (uint16_t i = 0; i < repeats; ++i) {
            MaskReg mask = UpdateMask<float>(count);
            auto offT = AscendC::Reg::CreateAddrReg<T>(i, VL_FP32);
            auto offW = AscendC::Reg::CreateAddrReg<TW>(i, VL_FP32);
            auto offF = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadPredTargetWeight<true>(p32, t32, w32, pred, target, weight, offT, offW, offF, mask);
            CeFwOfSeg(ce, fw, p32, t32, w32, gamma, alpha, mask);
            // A one-element reduction followed by accumulation into +0 normalizes signed zero.
            AscendC::Reg::Adds(ce, ce, 0.0f, mask);
            AscendC::Reg::Adds(fw, fw, 0.0f, mask);
            AscendC::Reg::Mul(result, ce, fw, mask);
            AscendC::Reg::StoreAlign(output, result, offF, mask);
        }
    }
}

template <typename T, typename TW, uint64_t hasWeight>
__aicore__ inline void SoftmaxFocalLossND<T, TW, hasWeight>::ProcessDenseRows()
{
    int64_t block = static_cast<int64_t>(GetBlockIdx());
    int64_t start = block * blockFactor_;
    int64_t count = block == realCoreNum_ - 1 ? tailBlockFactor_ : blockFactor_;
    for (int64_t off = 0; off < count; off += rowsPerTile_) {
        int64_t len = count - off;
        len = len > rowsPerTile_ ? rowsPerTile_ : len;
        LocalTensor<T> pred = predQue_.template AllocTensor<T>();
        LocalTensor<int32_t> target = targetQue_.template AllocTensor<int32_t>();
        DataCopyExtParams predCopy{1, static_cast<uint32_t>(len * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> predPad{false, 0, 0, 0};
        DataCopyPad(pred, predGm_[start + off], predCopy, predPad);
        DataCopyExtParams targetCopy{1, static_cast<uint32_t>(len * sizeof(int32_t)), 0, 0, 0};
        DataCopyPadExtParams<int32_t> targetPad{false, 0, 0, 0};
        DataCopyPad(target, targetGm_[start + off], targetCopy, targetPad);
        predQue_.template EnQue<T>(pred);
        targetQue_.template EnQue<int32_t>(target);

        LocalTensor<TW> weight;
        __ubuf__ TW* weightPtr = nullptr;
        if constexpr (hasWeight == 1) {
            weight = weightQue_.template AllocTensor<TW>();
            DataCopyExtParams weightCopy{1, static_cast<uint32_t>(len * sizeof(TW)), 0, 0, 0};
            DataCopyPadExtParams<TW> weightPad{false, 0, 0, 0};
            DataCopyPad(weight, weightGm_[start + off], weightCopy, weightPad);
            weightQue_.template EnQue<TW>(weight);
            weight = weightQue_.template DeQue<TW>();
            weightPtr = (__ubuf__ TW*)weight.GetPhyAddr();
        }
        pred = predQue_.template DeQue<T>();
        target = targetQue_.template DeQue<int32_t>();
        LocalTensor<float> yF32 = yF32Buf_.template Get<float>();
        DenseRowsVec((__ubuf__ T*)pred.GetPhyAddr(), (__ubuf__ int32_t*)target.GetPhyAddr(), weightPtr,
                     (__ubuf__ float*)yF32.GetPhyAddr(), static_cast<uint32_t>(len));
        predQue_.FreeTensor(pred);
        targetQue_.FreeTensor(target);
        if constexpr (hasWeight == 1) {
            weightQue_.FreeTensor(weight);
        }

        LocalTensor<T> output = yQue_.template AllocTensor<T>();
        if constexpr (sizeof(T) == sizeof(half)) {
            Cast(output, yF32, RoundMode::CAST_RINT, static_cast<int32_t>(len));
        } else {
            Copy(output, yF32, static_cast<int32_t>(len));
        }
        yQue_.template EnQue<T>(output);
        output = yQue_.template DeQue<T>();
        DataCopyExtParams outputCopy{1, static_cast<uint32_t>(len * sizeof(T)), 0, 0, 0};
        DataCopyPad(yGm_[start + off], output, outputCopy);
        yQue_.FreeTensor(output);
    }
}

template <typename T, typename TW, uint64_t hasWeight>
__aicore__ inline bool SoftmaxFocalLossND<T, TW, hasWeight>::UseExactSum(int64_t len) const
{
    int64_t blocks = (len + static_cast<int64_t>(VL_FP32) - 1) / static_cast<int64_t>(VL_FP32);
    int64_t logLen = 0;
    while ((static_cast<int64_t>(1) << logLen) < len) {
        ++logLen;
    }
    return blocks > 1 && blocks > logLen;
}

template <typename T, typename TW, uint64_t hasWeight>
__aicore__ inline void SoftmaxFocalLossND<T, TW, hasWeight>::StagePartial(int64_t chunk, bool exact)
{
    // Four 32B slots: CE hi, FW hi, CE lo, FW lo. Store the raw chunk expansion,
    // before MergeRowSlots2; merging it into zero here would add a rounding step.
    LocalTensor<float> source = exact ? dfBuf_.template Get<float>() : accBuf_.template Get<float>();
    uint32_t sourceStride = exact ? VL_FP32 * ROW_SLOT_ELEM : static_cast<uint32_t>(accStride_);
    auto src = (__ubuf__ float*)source.GetPhyAddr();
    LocalTensor<float> stage = yQue_.template AllocTensor<float>();
    auto dst = (__ubuf__ float*)stage.GetPhyAddr();
    uint32_t slotCount = ROW_SLOT_ELEM;
    __VEC_SCOPE__
    {
        RegTensor<float> value;
        MaskReg mask = UpdateMask<float>(slotCount);
        for (uint16_t slot = 0; slot < 4; ++slot) {
            if (exact || slot < 2) {
                AscendC::Reg::LoadAlign<float, LoadDist::DIST_BRC_B32>(value, src + slot * sourceStride);
            } else {
                AscendC::Reg::Duplicate(value, 0.0f);
            }
            AscendC::Reg::StoreAlign(dst + slot * ROW_SLOT_ELEM, value, mask);
        }
    }
    yQue_.template EnQue<float>(stage);
    stage = yQue_.template DeQue<float>();
    DataCopy(partialGm_[chunk * 4 * ROW_SLOT_ELEM], stage, 4 * ROW_SLOT_ELEM);
    yQue_.FreeTensor(stage);
}

template <typename T, typename TW, uint64_t hasWeight>
__aicore__ inline void SoftmaxFocalLossND<T, TW, hasWeight>::MergeCompensated(RegTensor<float>& hi,
                                                                              RegTensor<float>& lo,
                                                                              RegTensor<float>& partHi,
                                                                              RegTensor<float>& partLo, MaskReg mask)
{
    // Same ordered operations and NaN residual guards as MergeRowSlots2.
    RegTensor<float> sum;
    RegTensor<float> error;
    RegTensor<float> back;
    RegTensor<float> temp;
    RegTensor<float> zero;
    MaskReg finite;
    AscendC::Reg::Duplicate(zero, 0.0f);
    AscendC::Reg::Add(sum, hi, partHi, mask);
    AscendC::Reg::Sub(back, sum, hi, mask);
    AscendC::Reg::Sub(temp, sum, back, mask);
    AscendC::Reg::Sub(temp, hi, temp, mask);
    AscendC::Reg::Sub(error, partHi, back, mask);
    AscendC::Reg::Add(error, temp, error, mask);
    AscendC::Reg::Add(error, error, lo, mask);
    AscendC::Reg::Compare<float, AscendC::CMPMODE::EQ>(finite, error, error, mask);
    AscendC::Reg::Select(error, error, zero, finite);
    AscendC::Reg::Add(hi, sum, error, mask);
    AscendC::Reg::Sub(back, hi, sum, mask);
    AscendC::Reg::Sub(temp, hi, back, mask);
    AscendC::Reg::Sub(temp, sum, temp, mask);
    AscendC::Reg::Sub(lo, error, back, mask);
    AscendC::Reg::Add(lo, temp, lo, mask);
    AscendC::Reg::Compare<float, AscendC::CMPMODE::EQ>(finite, lo, lo, mask);
    AscendC::Reg::Select(lo, lo, zero, finite);
    AscendC::Reg::Add(sum, hi, partLo, mask);
    AscendC::Reg::Sub(back, sum, hi, mask);
    AscendC::Reg::Sub(temp, sum, back, mask);
    AscendC::Reg::Sub(temp, hi, temp, mask);
    AscendC::Reg::Sub(error, partLo, back, mask);
    AscendC::Reg::Add(error, temp, error, mask);
    AscendC::Reg::Add(error, error, lo, mask);
    AscendC::Reg::Compare<float, AscendC::CMPMODE::EQ>(finite, error, error, mask);
    AscendC::Reg::Select(error, error, zero, finite);
    AscendC::Reg::Add(hi, sum, error, mask);
    AscendC::Reg::Sub(back, hi, sum, mask);
    AscendC::Reg::Sub(temp, hi, back, mask);
    AscendC::Reg::Sub(temp, sum, temp, mask);
    AscendC::Reg::Sub(lo, error, back, mask);
    AscendC::Reg::Add(lo, temp, lo, mask);
    AscendC::Reg::Compare<float, AscendC::CMPMODE::EQ>(finite, lo, lo, mask);
    AscendC::Reg::Select(lo, lo, zero, finite);
}

template <typename T, typename TW, uint64_t hasWeight>
__aicore__ inline void SoftmaxFocalLossND<T, TW, hasWeight>::MergePartialBatch(__ubuf__ float* partials,
                                                                               __ubuf__ float* acc, uint16_t count,
                                                                               bool plainChunks, bool plainTail)
{
    uint32_t lanes = 2; // CE and FW use the same merge, independently in two lanes.
    __ubuf__ float* accLo = acc + accStride_;
    __VEC_SCOPE__
    {
        MaskReg mask = UpdateMask<float>(lanes);
        RegTensor<int32_t> index;
        RegTensor<float> hi;
        RegTensor<float> lo;
        RegTensor<float> partHi;
        RegTensor<float> partLo;
        AscendC::Reg::Arange(index, 0);
        AscendC::Reg::Gather(hi, acc, (RegTensor<uint32_t>&)index, mask);
        AscendC::Reg::Gather(lo, accLo, (RegTensor<uint32_t>&)index, mask);
        AscendC::Reg::Muls(index, index, static_cast<int32_t>(ROW_SLOT_ELEM), mask);
        for (uint16_t i = 0; i < count; ++i) {
            __ubuf__ float* chunk = partials + i * 4 * ROW_SLOT_ELEM;
            AscendC::Reg::Gather(partHi, chunk, (RegTensor<uint32_t>&)index, mask);
            if (plainChunks || (plainTail && i == count - 1)) {
                // Keep the ordinary ReduceSum/Add path for short chunks, including a short tail.
                AscendC::Reg::Add(hi, hi, partHi, mask);
            } else {
                AscendC::Reg::Gather(partLo, chunk + 2 * ROW_SLOT_ELEM, (RegTensor<uint32_t>&)index, mask);
                MergeCompensated(hi, lo, partHi, partLo, mask);
            }
        }
        AscendC::Reg::StoreAlign(acc, hi, mask);
        AscendC::Reg::StoreAlign(accLo, lo, mask);
    }
}

template <typename T, typename TW, uint64_t hasWeight>
__aicore__ inline void SoftmaxFocalLossND<T, TW, hasWeight>::MergePartials()
{
    LocalTensor<float> acc = accBuf_.template Get<float>();
    Duplicate(acc, 0.0f, 2);
    Duplicate(acc[accStride_], 0.0f, 2);
    // Reuse the now-free input queue. No extra UB allocation or change to the original chunk width.
    int64_t queueBytes = (rowsPerTile_ * colsPerChunk_ + VL_FP32) * sizeof(T);
    int64_t batchChunks = queueBytes / (4 * BLOCK_SIZE);
    constexpr int64_t MAX_BATCH_CHUNKS = 64;
    batchChunks = batchChunks > MAX_BATCH_CHUNKS ? MAX_BATCH_CHUNKS : batchChunks;
    bool plainChunks = !UseExactSum(colsPerChunk_);
    for (int64_t first = 0; first < chunkNum_; first += batchChunks) {
        int64_t count = chunkNum_ - first;
        count = count > batchChunks ? batchChunks : count;
        LocalTensor<float> parts = predQue_.template AllocTensor<float>();
        DataCopy(parts, partialGm_[first * 4 * ROW_SLOT_ELEM], static_cast<uint32_t>(count * 4 * ROW_SLOT_ELEM));
        predQue_.template EnQue<float>(parts);
        parts = predQue_.template DeQue<float>();
        bool plainTail = first + count == chunkNum_ && !UseExactSum(r_ - (chunkNum_ - 1) * colsPerChunk_);
        MergePartialBatch((__ubuf__ float*)parts.GetPhyAddr(), (__ubuf__ float*)acc.GetPhyAddr(),
                          static_cast<uint16_t>(count), plainChunks, plainTail);
        predQue_.FreeTensor(parts);
    }

    auto accPtr = (__ubuf__ float*)acc.GetPhyAddr();
    auto resultPtr = accPtr + 3 * accStride_;
    uint32_t one = 1;
    __VEC_SCOPE__
    {
        RegTensor<float> ce;
        RegTensor<float> fw;
        RegTensor<float> value;
        MaskReg mask = UpdateMask<float>(one);
        AscendC::Reg::LoadAlign<float, LoadDist::DIST_BRC_B32>(ce, accPtr);
        AscendC::Reg::LoadAlign<float, LoadDist::DIST_BRC_B32>(fw, accPtr + 1);
        if constexpr (sizeof(T) == sizeof(float)) {
            RegTensor<float> ceLo, fwLo;
            AscendC::Reg::LoadAlign<float, LoadDist::DIST_BRC_B32>(ceLo, accPtr + accStride_);
            AscendC::Reg::LoadAlign<float, LoadDist::DIST_BRC_B32>(fwLo, accPtr + accStride_ + 1);
            MultiplyWithResidual(value, ce, fw, ceLo, fwLo, mask);
        } else {
            AscendC::Reg::Mul(value, ce, fw, mask);
        }
        AscendC::Reg::StoreAlign(resultPtr, value, mask);
    }
}

template <typename T, typename TW, uint64_t hasWeight>
__aicore__ inline void SoftmaxFocalLossND<T, TW, hasWeight>::ProcessSplitRow()
{
    int64_t block = static_cast<int64_t>(GetBlockIdx());
    int64_t baseChunks = chunkNum_ / realCoreNum_;
    int64_t extraCores = chunkNum_ % realCoreNum_;
    int64_t first = block * baseChunks + (block < extraCores ? block : extraCores);
    int64_t count = baseChunks + (block < extraCores ? 1 : 0);
    LocalTensor<float> ce = ceBuf_.template Get<float>();
    LocalTensor<float> fw = fwBuf_.template Get<float>();
    LocalTensor<float> acc = accBuf_.template Get<float>();
    for (int64_t c = first; c < first + count; ++c) {
        int64_t len = r_ - c * colsPerChunk_;
        len = len > colsPerChunk_ ? colsPerChunk_ : len;
        CopyIn(0, c * colsPerChunk_, 1, len);
        ComputeCeFw(1, len);
        bool exact = UseExactSum(len);
        if (exact) {
            ExactRowSum2<false>((__ubuf__ float*)ce.GetPhyAddr(), (__ubuf__ float*)fw.GetPhyAddr(),
                                (__ubuf__ float*)acc.GetPhyAddr(), (__ubuf__ float*)acc[4 * accStride_].GetPhyAddr(),
                                (__ubuf__ float*)acc[accStride_].GetPhyAddr(),
                                (__ubuf__ float*)acc[5 * accStride_].GetPhyAddr(), 1, len);
        } else {
            uint32_t shape[2] = {1, static_cast<uint32_t>(StrideOfF32(len))};
            ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(acc, ce, shape, false);
            ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(acc[accStride_], fw, shape, false);
        }
        StagePartial(c, exact);
    }
    // Every launched core participates, after its disjoint workspace writes complete.
    PipeBarrier<PIPE_MTE3>();
    SyncAll();
    MergePartials();
    for (int64_t c = first; c < first + count; ++c) {
        int64_t len = r_ - c * colsPerChunk_;
        len = len > colsPerChunk_ ? colsPerChunk_ : len;
        CopyOutRow(0, c * colsPerChunk_, 1, len);
    }
}

} // namespace SoftmaxFocalLoss
#endif // SOFTMAX_FOCAL_LOSS_SPECIALIZED_H
