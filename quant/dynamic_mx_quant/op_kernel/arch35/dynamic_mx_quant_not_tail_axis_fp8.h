/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file dynamic_mx_quant_not_tail_axis_fp8.h
 * \brief
 */

#ifndef DYNAMIC_MX_QUANT_NOT_TAIL_AXIS_FP8_H
#define DYNAMIC_MX_QUANT_NOT_TAIL_AXIS_FP8_H

#include "dynamic_mx_quant_not_tail_axis_base_fp8.h"
#include "op_kernel/math_util.h"

namespace DynamicMxQuant {
using namespace AscendC;

template <typename T, typename U, const bool isTail>
class DynamicMxQuantNotTailAxisFP8 : public DynamicMxQuantBaseFP8<T, U, isTail> {
public:
    __aicore__ inline DynamicMxQuantNotTailAxisFP8(){};
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR y, GM_ADDR mxScale, GM_ADDR workspace, const DynamicMxQuantTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void SplitPostAxisCompute(int64_t dataLen, int64_t blockCount);
    __aicore__ inline void SplitPreAxisCompute(int64_t ubFactor, int64_t blockSizeIdx);
    template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
    __aicore__ inline void ComputeOCP(
        int64_t dataLen, int64_t blockCount, __ubuf__ T* xAddr, __ubuf__ bfloat16_t* bf16Addr, __ubuf__ uint8_t* mxScaleAddr, __ubuf__ uint8_t* yAddr);
    template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
    __aicore__ inline void ComputecuBLAS(
        int64_t dataLen, int64_t blockCount, __ubuf__ T* xAddr, __ubuf__ bfloat16_t* bf16Addr, __ubuf__ uint8_t* mxScaleAddr, __ubuf__ uint8_t* yAddr);
    __aicore__ inline bool IsTailLoopInUbDim(int64_t loopIdx);
    __aicore__ inline bool IsNeedPadAndTailInAxis(int64_t curLoopIdxInAllCore);

private:
    int64_t blockLoopOffset_ = 0;
    int64_t blockOffset_ = 0;
    int64_t scaleBlockOffset_ = 0;
    int64_t bufferSize_ = 0;
    TBuf<QuePosition::VECCALC> bf16ScratchBuffer_;
};

template <typename T, typename U, const bool isTail>
__aicore__ inline void DynamicMxQuantNotTailAxisFP8<T, U, isTail>::Init(
    GM_ADDR x, GM_ADDR y, GM_ADDR mxScale, GM_ADDR workspace, const DynamicMxQuantTilingData* tilingData)
{
    this->BaseInit(x, y, mxScale, workspace, tilingData);
    if (this->blockIdx_ >= this->usedCoreNum_) {
        return;
    }
    blockLoopOffset_ = this->blockIdx_ * this->blockFactor_;
    if (this->ubDim_ == DIM2) { // 非尾轴场景，切axis之后的轴合轴成的post
        scaleBlockOffset_ =
            blockLoopOffset_ / this->uo_ * this->postAxisSize_ + blockLoopOffset_ % this->uo_ * this->ubFactor_;
        if (this->isPad_) {
            int64_t fullAxisNum = blockLoopOffset_ / (this->uo_ * this->blockSizeNumInAxis_);
            int64_t blockLoopMod = blockLoopOffset_ % (this->uo_ * this->blockSizeNumInAxis_);
            blockOffset_ = fullAxisNum * (this->fullBlockSizeNumInAxis_ * this->blockSize_ + this->tailBlockSize_) *
                           this->postAxisSize_;
            if (blockLoopMod <= this->uo_ * this->fullBlockSizeNumInAxis_) {
                blockOffset_ += blockLoopMod / this->uo_ * this->blockSize_ * this->postAxisSize_ +
                                blockLoopMod % this->uo_ * this->ubFactor_;
            } else {
                blockOffset_ += this->fullBlockSizeNumInAxis_ * this->blockSize_ * this->postAxisSize_ +
                                (blockLoopMod - this->uo_ * this->fullBlockSizeNumInAxis_) * this->ubFactor_;
            }
        } else {
            blockOffset_ = blockLoopOffset_ / this->uo_ * this->postAxisSize_ * this->blockSize_ +
                           blockLoopOffset_ % this->uo_ * this->ubFactor_;
        }
        bufferSize_ = this->ubFactor_ * this->blockSize_ * sizeof(T);
    } else { // 尾轴场景，切axis之前的轴合轴成的pre
        scaleBlockOffset_ = blockLoopOffset_ * this->ubFactor_ * this->postAxisSize_;
        if (this->isPad_) {
            int64_t fullAxisNum = blockLoopOffset_ * this->ubFactor_ / this->blockSizeNumInAxis_;
            int64_t blockLoopMod = blockLoopOffset_ * this->ubFactor_ % this->blockSizeNumInAxis_;
            blockOffset_ = fullAxisNum * (this->fullBlockSizeNumInAxis_ * this->blockSize_ + this->tailBlockSize_) *
                               this->postAxisSize_ +
                           blockLoopMod * this->blockSize_ * this->postAxisSize_;
        } else {
            blockOffset_ = scaleBlockOffset_ * this->blockSize_;
        }
        bufferSize_ = this->ubFactor_ * this->blockSize_ * this->postAxisSize_ * sizeof(T);
    }

    this->xGm_.SetGlobalBuffer((__gm__ T*)(x) + blockOffset_);
    this->yGm_.SetGlobalBuffer((__gm__ uint8_t*)(y) + blockOffset_);
    this->mxScaleGm_.SetGlobalBuffer((__gm__ uint8_t*)(mxScale) + scaleBlockOffset_);
    this->workspaceGm_.SetGlobalBuffer((__gm__ uint8_t*)(workspace) + scaleBlockOffset_);

    bufferSize_ = Ops::Base::CeilAlign(bufferSize_, static_cast<int64_t>(Ops::Base::GetUbBlockSize()));
    this->pipe_.InitBuffer(this->inQueue_, DB_BUFFER, bufferSize_);
    this->pipe_.InitBuffer(this->mxScaleQueue_, DB_BUFFER, bufferSize_);
    this->pipe_.InitBuffer(this->outQueue_, DB_BUFFER, bufferSize_);
    if constexpr (IsSame<T, float>::value) {
        this->pipe_.InitBuffer(bf16ScratchBuffer_, bufferSize_ / sizeof(T) * sizeof(bfloat16_t));
    }
}

template <typename T, typename U, const bool isTail>
__aicore__ inline void DynamicMxQuantNotTailAxisFP8<T, U, isTail>::Process()
{
    if (this->blockIdx_ >= this->usedCoreNum_) {
        return;
    }
    int64_t loopNum = this->isTailBlock_ ? this->tailBlockFactor_ : this->blockFactor_;
    if (this->ubDim_ == DIM2) {
        int64_t xGmOffset = 0;
        int64_t scaleGmOffset = 0;
        for (int64_t loopIdx = 1; loopIdx <= loopNum; loopIdx++) {
            int64_t curLoopIdxInAllCore = loopIdx + blockLoopOffset_;
            bool isTailLoopInUbDim = IsTailLoopInUbDim(curLoopIdxInAllCore);
            int64_t dataLen = isTailLoopInUbDim ? this->tailUbFactor_ : this->ubFactor_;
            int64_t blockCount = IsNeedPadAndTailInAxis(curLoopIdxInAllCore) ? this->tailBlockSize_ : this->blockSize_;
            this->InitCopyParams(blockCount, dataLen);
            this->CopyIn(xGmOffset);
            SplitPostAxisCompute(dataLen, blockCount);
            this->CopyOut(xGmOffset, scaleGmOffset, dataLen);
            xGmOffset += dataLen;
            scaleGmOffset += dataLen;
            if (isTailLoopInUbDim) {
                xGmOffset += this->postAxisSize_ * (blockCount - 1);
            }
        }
    } else {
        int64_t blockSizeNumInPreCore = blockLoopOffset_ * this->ubFactor_;
        int64_t scaleDataLen = this->ubFactor_ * this->postAxisSize_;
        int64_t offset = 0;
        for (int64_t loopIdx = 0; loopIdx < loopNum - 1; loopIdx++) {
            int64_t blockSizeIdx = blockSizeNumInPreCore + loopIdx * this->ubFactor_;
            int64_t dataLen = this->CalcDataLen(this->ubFactor_, blockSizeIdx, scaleDataLen);
            this->InitCopyParams(1, dataLen);
            this->CopyIn(offset);
            SplitPreAxisCompute(this->ubFactor_, blockSizeIdx);
            this->CopyOut(offset, loopIdx * scaleDataLen, scaleDataLen);
            offset += dataLen;
        }
        int64_t ubFactor = this->isTailBlock_ ? this->tailUbFactor_ : this->ubFactor_;
        scaleDataLen = ubFactor * this->postAxisSize_;
        int64_t blockSizeIdx = blockSizeNumInPreCore + (loopNum - 1) * this->ubFactor_;
        int64_t dataLen = this->CalcDataLen(ubFactor, blockSizeIdx, scaleDataLen);
        this->InitCopyParams(1, dataLen);
        this->CopyIn(offset);
        SplitPreAxisCompute(ubFactor, blockSizeIdx);
        this->CopyOut(offset, (loopNum - 1) * this->ubFactor_ * this->postAxisSize_, scaleDataLen);
    }
}

template <typename T, typename U, const bool isTail>
__aicore__ inline bool DynamicMxQuantNotTailAxisFP8<T, U, isTail>::IsTailLoopInUbDim(int64_t curLoopIdxInAllCore)
{
    return curLoopIdxInAllCore >= this->uo_ && curLoopIdxInAllCore % this->uo_ == 0;
}

template <typename T, typename U, const bool isTail>
__aicore__ inline bool DynamicMxQuantNotTailAxisFP8<T, U, isTail>::IsNeedPadAndTailInAxis(int64_t curLoopIdxInAllCore)
{
    return this->isPad_ &&
           ((curLoopIdxInAllCore != 0 && curLoopIdxInAllCore % (this->blockSizeNumInAxis_ * this->uo_) == 0) ||
            (curLoopIdxInAllCore % (this->blockSizeNumInAxis_ * this->uo_)) >
                this->fullBlockSizeNumInAxis_ * this->uo_);
}

template <typename T, typename U, const bool isTail>
__aicore__ inline void DynamicMxQuantNotTailAxisFP8<T, U, isTail>::SplitPostAxisCompute(
    int64_t dataLen, int64_t blockCount)
{
    LocalTensor<T> x = this->inQueue_.template DeQue<T>();
    LocalTensor<uint8_t> mxScale = this->mxScaleQueue_.template AllocTensor<uint8_t>();
    LocalTensor<uint8_t> y = this->outQueue_.template AllocTensor<uint8_t>();
    auto xAddr = (__ubuf__ T*)x.GetPhyAddr();
    auto yAddr = (__ubuf__ uint8_t*)y.GetPhyAddr();
    auto mxScaleAddr = (__ubuf__ uint8_t*)mxScale.GetPhyAddr();
    __ubuf__ bfloat16_t* bf16Addr = nullptr;
    if constexpr (IsSame<T, float>::value) {
        LocalTensor<bfloat16_t> bf16Scratch = bf16ScratchBuffer_.Get<bfloat16_t>();
        uint32_t totalElems = static_cast<uint32_t>(dataLen * blockCount);
        Cast<bfloat16_t, float>(bf16Scratch, x, RoundMode::CAST_TRUNC, totalElems);
        PipeBarrier<PIPE_V>();
        bf16Addr = (__ubuf__ bfloat16_t*)bf16Scratch.GetPhyAddr();
    }
    if (this->scaleAlg_ == 0) {
        ComputeOCP<RoundMode::CAST_TRUNC, RoundMode::CAST_RINT>(dataLen, blockCount, xAddr, bf16Addr, mxScaleAddr, yAddr);
    } else {
        ComputecuBLAS<RoundMode::CAST_TRUNC, RoundMode::CAST_RINT>(dataLen, blockCount, xAddr, bf16Addr, mxScaleAddr, yAddr);
    }
    this->mxScaleQueue_.template EnQue(mxScale);
    this->outQueue_.template EnQue(y);
    this->inQueue_.template FreeTensor(x);
}

template <typename T, typename U, const bool isTail>
__aicore__ inline void DynamicMxQuantNotTailAxisFP8<T, U, isTail>::SplitPreAxisCompute(
    int64_t ubFactor, int64_t blockSizeIdx)
{
    LocalTensor<T> x = this->inQueue_.template DeQue<T>();
    LocalTensor<uint8_t> mxScale = this->mxScaleQueue_.template AllocTensor<uint8_t>();
    LocalTensor<uint8_t> y = this->outQueue_.template AllocTensor<uint8_t>();

    __ubuf__ bfloat16_t* bf16BaseAddr = nullptr;
    if constexpr (IsSame<T, float>::value) {
        LocalTensor<bfloat16_t> bf16Scratch = bf16ScratchBuffer_.Get<bfloat16_t>();
        uint32_t totalElems = static_cast<uint32_t>(bufferSize_ / sizeof(T));
        Cast<bfloat16_t, float>(bf16Scratch, x, RoundMode::CAST_TRUNC, totalElems);
        PipeBarrier<PIPE_V>();
        bf16BaseAddr = (__ubuf__ bfloat16_t*)bf16Scratch.GetPhyAddr();
    }

    int64_t offset = 0;
    for (int64_t i = 0; i < ubFactor; i++) {
        int64_t blockCount = this->BlockCountInCurCompute(blockSizeIdx + i + 1);
        auto xAddr = (__ubuf__ T*)x.GetPhyAddr() + offset;
        auto mxScaleAddr = (__ubuf__ uint8_t*)mxScale.GetPhyAddr() + i * this->postAxisSize_;
        auto yAddr = (__ubuf__ uint8_t*)y.GetPhyAddr() + offset;
        __ubuf__ bfloat16_t* bf16Addr = bf16BaseAddr ? bf16BaseAddr + offset : nullptr;
        offset += blockCount * this->postAxisSize_;
        if (this->scaleAlg_ == 0) {
            ComputeOCP<RoundMode::CAST_TRUNC, RoundMode::CAST_RINT>(
                this->postAxisSize_, blockCount, xAddr, bf16Addr, mxScaleAddr, yAddr);
        } else {
            ComputecuBLAS<RoundMode::CAST_TRUNC, RoundMode::CAST_RINT>(
                this->postAxisSize_, blockCount, xAddr, bf16Addr, mxScaleAddr, yAddr);
        }
    }
    this->mxScaleQueue_.template EnQue(mxScale);
    this->outQueue_.template EnQue(y);
    this->inQueue_.template FreeTensor(x);
}

template <typename T, typename U, const bool isTail>
template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
__aicore__ inline void DynamicMxQuantNotTailAxisFP8<T, U, isTail>::ComputeOCP(
    int64_t dataLen, int64_t blockCount, __ubuf__ T* xAddr, __ubuf__ bfloat16_t* bf16Addr, __ubuf__ uint8_t* mxScaleAddr, __ubuf__ uint8_t* yAddr)
{
    constexpr uint32_t vfNum16 = Ops::Base::GetVRegSize() / sizeof(T);     // 寄存器单次处理能处理的长度
    constexpr uint32_t vfNum32 = Ops::Base::GetVRegSize() / sizeof(float); // cast到FP32后单个寄存器中的元素个数
    uint16_t regLoop = static_cast<uint16_t>(dataLen) / static_cast<uint16_t>(vfNum16); // 当前loop需要处理的长度
    uint16_t tailVfLen = static_cast<uint16_t>(dataLen) % static_cast<uint16_t>(vfNum16);
    uint32_t loopNum0 = dataLen <= vfNum32 ? vfNum16 : vfNum32;
    uint32_t loopNum1 = dataLen <= vfNum32 ? 0 : (vfNum16 - vfNum32);
    uint32_t tailLoopNum0 = tailVfLen <= vfNum32 ? tailVfLen : vfNum32;
    uint32_t tailLoopNum1 = tailVfLen <= vfNum32 ? 0 : (tailVfLen - vfNum32);
    int64_t outDataLenAlign = this->ubDim_ == DIM2 ? (dataLen + FP8_OUT_ELE_PER_BLK - 1) / FP8_OUT_ELE_PER_BLK *
                                                         FP8_OUT_ELE_PER_BLK :
                                                     dataLen;
    uint16_t fp8Bf16MaxExp = 0;
    if constexpr (IsSame<U, fp8_e4m3fn_t>::value) {
        fp8Bf16MaxExp = FP8_E4M3_MAX_EXP;
    } else if constexpr (IsSame<U, fp8_e5m2_t>::value) {
        fp8Bf16MaxExp = FP8_E5M2_MAX_EXP;
    }
    if constexpr (isTail) {
        outDataLenAlign = 1;
    }
    __VEC_SCOPE__
    {
        Reg::RegTensor<T> x;
        Reg::RegTensor<bfloat16_t> xBF16;
        Reg::RegTensor<uint16_t> expU16;
        Reg::RegTensor<uint16_t> expMaxU16;
        Reg::RegTensor<uint16_t> maxEleU16;
        Reg::RegTensor<uint16_t> fp8MaxExpU16;
        Reg::RegTensor<uint16_t> fp8NanU16;
        Reg::RegTensor<uint16_t> shareExpU16;
        Reg::RegTensor<uint16_t> mxScaleBF16;

        Reg::RegTensor<uint16_t> reversedShareExpBF16;
        Reg::RegTensor<uint16_t> specialExpU16;
        Reg::RegTensor<uint16_t> biasU16;
        Reg::RegTensor<uint16_t> zeroU16;
        Reg::RegTensor<uint16_t> nanU16;
        Reg::RegTensor<uint16_t> yZeroU16;
        Reg::RegTensor<uint16_t> yOneU16;
        Reg::RegTensor<uint16_t> invalidMaskFp16;
        Reg::RegTensor<uint16_t> xSelectU16;

        Reg::RegTensor<uint8_t> mxScale;
        Reg::RegTensor<uint8_t> outZero;
        Reg::RegTensor<uint8_t> outOne;
        Reg::RegTensor<bfloat16_t> valueBF16;
        Reg::RegTensor<float> reversedShareExp0FP32;
        Reg::RegTensor<float> reversedShareExp1FP32;
        Reg::RegTensor<float> yZero;
        Reg::RegTensor<float> yOne;
        Reg::RegTensor<U> yZeroFP8;
        Reg::RegTensor<U> yOneFP8;

        Reg::UnalignReg u0;
        Reg::UnalignReg u1;
        Reg::MaskReg p0;
        Reg::MaskReg p1;
        Reg::MaskReg infMask;
        Reg::MaskReg zeroMask;
        Reg::MaskReg invalidDataMask;
        Reg::MaskReg specialDataMask;

        Reg::MaskReg maskAll =
            Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
        static constexpr Reg::CastTrait castTraitZero = {
            Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
            Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
        static constexpr Reg::CastTrait castTraitOne = {
            Reg::RegLayout::ONE, Reg::SatMode::UNKNOWN,
            Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
        static constexpr Reg::CastTrait castTrait32to8 = {
            Reg::RegLayout::ZERO, Reg::SatMode::SAT,
            Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
        static constexpr Reg::CastTrait castTraitHalf2Bf16 = {
            IsSame<T, half>::value ? Reg::RegLayout::UNKNOWN : Reg::RegLayout::ZERO,
            IsSame<T, half>::value ? Reg::SatMode::UNKNOWN : Reg::SatMode::NO_SAT,
            Reg::MaskMergeMode::ZEROING, RoundMode::CAST_TRUNC};

        Reg::Duplicate(maxEleU16, BF16_MAX_EXP);
        Reg::Duplicate(fp8MaxExpU16, fp8Bf16MaxExp);
        Reg::Duplicate(fp8NanU16, FP8_DEFAULT_MAX_EXP);
        Reg::Duplicate(biasU16, BF16_EXP_BIAS);
        Reg::Duplicate(zeroU16, 0);
        Reg::Duplicate(nanU16, BF16_NAN_CUSTOM);
        Reg::Duplicate(specialExpU16, BF16_SPECIAL_EXP_THRESHOLD);
        Reg::Duplicate(invalidMaskFp16, FP16_INVALID);

        uint32_t pnum = vfNum16;
        p0 = Reg::UpdateMask<uint16_t>(pnum);
        for (uint16_t i = 0; i < regLoop; i++) {
            this->template LoadData<RoundMode::CAST_TRUNC, roundMode>(xAddr, i * vfNum16, x, p0);
            if constexpr (IsSame<T, half>::value) {
                Reg::And(
                    xSelectU16, (Reg::RegTensor<uint16_t>&)x, invalidMaskFp16, p0);
                Reg::Compare<uint16_t, CMPMODE::NE>(
                    invalidDataMask, xSelectU16, invalidMaskFp16, p0);
                Reg::Cast<bfloat16_t, T, castTraitHalf2Bf16>(xBF16, x, p0);
                Reg::And(
                    expMaxU16, (Reg::RegTensor<uint16_t>&)xBF16, maxEleU16, p0);
                Reg::Select<uint16_t>(expMaxU16, expMaxU16, maxEleU16, invalidDataMask);
            } else if constexpr (IsSame<T, float>::value) {
                Reg::DataCopyUnAlignPre(u0, bf16Addr + i * vfNum16);
                Reg::DataCopyUnAlign(xBF16, u0, bf16Addr + i * vfNum16);
                Reg::And(
                    expMaxU16, (Reg::RegTensor<uint16_t>&)xBF16, maxEleU16, p0);
            } else {
                Reg::And(
                    expMaxU16, (Reg::RegTensor<uint16_t>&)x, maxEleU16, p0);
            }
            for (uint16_t j = 1; j < static_cast<uint16_t>(blockCount); j++) {
                this->template LoadData<RoundMode::CAST_TRUNC, roundMode>(
                    xAddr, j * dataLen + i * vfNum16, x, p0);
                if constexpr (IsSame<T, half>::value) {
                    Reg::And(
                        xSelectU16, (Reg::RegTensor<uint16_t>&)x, invalidMaskFp16, p0);
                    Reg::Compare<uint16_t, CMPMODE::NE>(
                        invalidDataMask, xSelectU16, invalidMaskFp16, p0);
                    Reg::Cast<bfloat16_t, T, castTraitHalf2Bf16>(xBF16, x, p0);
                    Reg::And(
                        expU16, (Reg::RegTensor<uint16_t>&)xBF16, maxEleU16, p0);
                    Reg::Select<uint16_t>(expU16, expU16, maxEleU16, invalidDataMask);
                } else if constexpr (IsSame<T, float>::value) {
                    Reg::DataCopyUnAlignPre(u0, bf16Addr + j * dataLen + i * vfNum16);
                    Reg::DataCopyUnAlign(xBF16, u0, bf16Addr + j * dataLen + i * vfNum16);
                    Reg::And(
                        expU16, (Reg::RegTensor<uint16_t>&)xBF16, maxEleU16, p0);
                } else {
                    Reg::And(
                        expU16, (Reg::RegTensor<uint16_t>&)x, maxEleU16, p0);
                }
                Reg::Max(expMaxU16, expMaxU16, expU16, p0);
            }
            Reg::Compare<uint16_t, CMPMODE::NE>(infMask, expMaxU16, maxEleU16, p0);
            Reg::Compare<uint16_t, CMPMODE::LE>(invalidDataMask, expMaxU16, fp8MaxExpU16, p0);
            Reg::Select<uint16_t>(expMaxU16, fp8MaxExpU16, expMaxU16, invalidDataMask);
            Reg::Sub(expMaxU16, expMaxU16, fp8MaxExpU16, p0);
            Reg::ShiftRights(mxScaleBF16, expMaxU16, BF16_SHR_NUM, p0);
            Reg::Select<uint16_t>(mxScaleBF16, mxScaleBF16, fp8NanU16, infMask);
            Reg::Pack(mxScale, mxScaleBF16);
            Reg::DataCopyUnAlign(mxScaleAddr, mxScale, u1, vfNum16);
            Reg::DataCopyUnAlignPost(mxScaleAddr, u1, 0);
            // 求1/scale
            Reg::Compare<uint16_t, CMPMODE::NE>(zeroMask, expMaxU16, zeroU16, p0);
            Reg::Compare<uint16_t, CMPMODE::EQ>(specialDataMask, expMaxU16, biasU16, p0);
            Reg::Sub(reversedShareExpBF16, biasU16, expMaxU16, p0);
            Reg::Select<uint16_t>(
                reversedShareExpBF16, reversedShareExpBF16, nanU16, infMask);
            Reg::Select<uint16_t>(
                reversedShareExpBF16, reversedShareExpBF16, zeroU16, zeroMask);
            Reg::Select<uint16_t>(
                reversedShareExpBF16, specialExpU16, reversedShareExpBF16, specialDataMask);

            // 求data value
            for (uint16_t j = 0; j < static_cast<uint16_t>(blockCount); j++) {
                this->template LoadData<toBf16RoundMode, roundMode, true>(
                    xAddr, j * dataLen + i * vfNum16, x, p0);
                if constexpr (IsSame<T, half>::value || IsSame<T, float>::value) {
                    // half: fp16 → fp32 ZERO/ONE 拆分 cast；float: 层位重解释（省掉 widen）
                    Reg::Cast<float, T, castTraitZero>(yZero, x, p0);
                    Reg::Cast<float, T, castTraitOne>(yOne, x, p0);
                    Reg::Cast<float, bfloat16_t, castTraitZero>(
                        reversedShareExp0FP32,
                        (Reg::RegTensor<bfloat16_t>&)reversedShareExpBF16, p0);
                    Reg::Cast<float, bfloat16_t, castTraitOne>(
                        reversedShareExp1FP32,
                        (Reg::RegTensor<bfloat16_t>&)reversedShareExpBF16, p0);
                    Reg::Mul(yZero, yZero, reversedShareExp0FP32, maskAll);
                    Reg::Mul(yOne, yOne, reversedShareExp1FP32, maskAll);
                } else {
                    Reg::Mul(
                        valueBF16, x,
                        (Reg::RegTensor<bfloat16_t>&)reversedShareExpBF16, p0);
                    Reg::Cast<float, bfloat16_t, castTraitZero>(yZero, valueBF16, maskAll);
                    Reg::Cast<float, bfloat16_t, castTraitOne>(yOne, valueBF16, maskAll);
                }
                Reg::Interleave(yZero, yOne, yZero, yOne);
                Reg::Cast<U, float, castTrait32to8>(yZeroFP8, yZero, maskAll);
                Reg::Cast<U, float, castTrait32to8>(yOneFP8, yOne, maskAll);
                Reg::Pack(yZeroU16, (Reg::RegTensor<uint32_t>&)yZeroFP8);
                Reg::Pack(outZero, yZeroU16);
                Reg::Pack(yOneU16, (Reg::RegTensor<uint32_t>&)yOneFP8);
                Reg::Pack(outOne, yOneU16);
                auto addr0 = yAddr + (j * outDataLenAlign + i * vfNum16);
                Reg::DataCopyUnAlign(addr0, outZero, u1, loopNum0);
                Reg::DataCopyUnAlignPost(addr0, u1, 0);
                auto addr1 = yAddr + (j * outDataLenAlign + i * vfNum16) + loopNum0;
                Reg::DataCopyUnAlign(addr1, outOne, u1, loopNum1);
                Reg::DataCopyUnAlignPost(addr1, u1, 0);
            }
        }

        uint32_t tailPnum = tailVfLen;
        p1 = Reg::UpdateMask<T>(tailPnum);
        if (tailVfLen != 0) {
            this->template LoadData<RoundMode::CAST_TRUNC, roundMode>(xAddr, regLoop * vfNum16, x, p1);
            if constexpr (IsSame<T, half>::value) {
                Reg::And(
                    xSelectU16, (Reg::RegTensor<uint16_t>&)x, invalidMaskFp16, p1);
                Reg::Compare<uint16_t, CMPMODE::NE>(
                    invalidDataMask, xSelectU16, invalidMaskFp16, p1);
                Reg::Cast<bfloat16_t, T, castTraitHalf2Bf16>(xBF16, x, p1);
                Reg::And(
                    expMaxU16, (Reg::RegTensor<uint16_t>&)xBF16, maxEleU16, p1);
                Reg::Select<uint16_t>(expMaxU16, expMaxU16, maxEleU16, invalidDataMask);
            } else if constexpr (IsSame<T, float>::value) {
                Reg::DataCopyUnAlignPre(u0, bf16Addr + regLoop * vfNum16);
                Reg::DataCopyUnAlign(xBF16, u0, bf16Addr + regLoop * vfNum16);
                Reg::And(
                    expMaxU16, (Reg::RegTensor<uint16_t>&)xBF16, maxEleU16, p1);
            } else {
                Reg::And(
                    expMaxU16, (Reg::RegTensor<uint16_t>&)x, maxEleU16, p1);
            }
            for (uint16_t j = 1; j < static_cast<uint16_t>(blockCount); j++) {
                this->template LoadData<RoundMode::CAST_TRUNC, roundMode>(
                    xAddr, regLoop * vfNum16 + j * dataLen, x, p1);
                if constexpr (IsSame<T, half>::value) {
                    Reg::And(
                        xSelectU16, (Reg::RegTensor<uint16_t>&)x, invalidMaskFp16, p1);
                    Reg::Compare<uint16_t, CMPMODE::NE>(
                        invalidDataMask, xSelectU16, invalidMaskFp16, p1);
                    Reg::Cast<bfloat16_t, T, castTraitHalf2Bf16>(xBF16, x, p1);
                    Reg::And(
                        expU16, (Reg::RegTensor<uint16_t>&)xBF16, maxEleU16, p1);
                    Reg::Select<uint16_t>(expU16, expU16, maxEleU16, invalidDataMask);
                } else if constexpr (IsSame<T, float>::value) {
                    Reg::DataCopyUnAlignPre(u0, bf16Addr + regLoop * vfNum16 + j * dataLen);
                    Reg::DataCopyUnAlign(xBF16, u0, bf16Addr + regLoop * vfNum16 + j * dataLen);
                    Reg::And(
                        expU16, (Reg::RegTensor<uint16_t>&)xBF16, maxEleU16, p1);
                } else {
                    Reg::And(
                        expU16, (Reg::RegTensor<uint16_t>&)x, maxEleU16, p1);
                }
                Reg::Max(expMaxU16, expMaxU16, expU16, p1);
            }
            Reg::Compare<uint16_t, CMPMODE::NE>(infMask, expMaxU16, maxEleU16, p1);
            Reg::Compare<uint16_t, CMPMODE::LE>(invalidDataMask, expMaxU16, fp8MaxExpU16, p1);
            Reg::Select<uint16_t>(expMaxU16, fp8MaxExpU16, expMaxU16, invalidDataMask);
            Reg::Sub(expMaxU16, expMaxU16, fp8MaxExpU16, p1);
            Reg::ShiftRights(mxScaleBF16, expMaxU16, BF16_SHR_NUM, p1);
            Reg::Select<uint16_t>(mxScaleBF16, mxScaleBF16, fp8NanU16, infMask);
            Reg::Pack(mxScale, mxScaleBF16);
            Reg::DataCopyUnAlign(mxScaleAddr, mxScale, u1, tailVfLen);
            Reg::DataCopyUnAlignPost(mxScaleAddr, u1, 0);
            // 求1/scale
            Reg::Compare<uint16_t, CMPMODE::NE>(zeroMask, expMaxU16, zeroU16, p1);
            Reg::Compare<uint16_t, CMPMODE::EQ>(specialDataMask, expMaxU16, biasU16, p1);
            Reg::Sub(reversedShareExpBF16, biasU16, expMaxU16, p1);
            Reg::Select<uint16_t>(
                reversedShareExpBF16, specialExpU16, reversedShareExpBF16, specialDataMask);
            Reg::Select<uint16_t>(
                reversedShareExpBF16, reversedShareExpBF16, nanU16, infMask);
            Reg::Select<uint16_t>(
                reversedShareExpBF16, reversedShareExpBF16, zeroU16, zeroMask);
            if constexpr (isTail) {
                Reg::Duplicate(reversedShareExpBF16, reversedShareExpBF16, p1);
            }
            // 求data value
            for (uint16_t j = 0; j < static_cast<uint16_t>(blockCount); j++) {
                this->template LoadData<toBf16RoundMode, roundMode, true>(
                    xAddr, regLoop * vfNum16 + j * dataLen, x, p1);
                if constexpr (IsSame<T, half>::value || IsSame<T, float>::value) {
                    Reg::Cast<float, T, castTraitZero>(yZero, x, p1);
                    Reg::Cast<float, T, castTraitOne>(yOne, x, p1);
                    Reg::Cast<float, bfloat16_t, castTraitZero>(
                        reversedShareExp0FP32,
                        (Reg::RegTensor<bfloat16_t>&)reversedShareExpBF16, p1);
                    Reg::Cast<float, bfloat16_t, castTraitOne>(
                        reversedShareExp1FP32,
                        (Reg::RegTensor<bfloat16_t>&)reversedShareExpBF16, p1);
                    Reg::Mul(yZero, yZero, reversedShareExp0FP32, maskAll);
                    Reg::Mul(yOne, yOne, reversedShareExp1FP32, maskAll);
                } else {
                    Reg::Mul(
                        valueBF16, x,
                        (Reg::RegTensor<bfloat16_t>&)reversedShareExpBF16, p1);
                    Reg::Cast<float, bfloat16_t, castTraitZero>(yZero, valueBF16, maskAll);
                    Reg::Cast<float, bfloat16_t, castTraitOne>(yOne, valueBF16, maskAll);
                }
                Reg::Interleave(yZero, yOne, yZero, yOne);
                Reg::Cast<U, float, castTrait32to8>(yZeroFP8, yZero, maskAll);
                Reg::Cast<U, float, castTrait32to8>(yOneFP8, yOne, maskAll);
                Reg::Pack(yZeroU16, (Reg::RegTensor<uint32_t>&)yZeroFP8);
                Reg::Pack(outZero, yZeroU16);
                Reg::Pack(yOneU16, (Reg::RegTensor<uint32_t>&)yOneFP8);
                Reg::Pack(outOne, yOneU16);
                auto addr0 = yAddr + (regLoop * vfNum16 + j * outDataLenAlign);
                Reg::DataCopyUnAlign(addr0, outZero, u1, tailLoopNum0);
                Reg::DataCopyUnAlignPost(addr0, u1, 0);
                auto addr1 = yAddr + (regLoop * vfNum16 + j * outDataLenAlign) + tailLoopNum0;
                Reg::DataCopyUnAlign(addr1, outOne, u1, tailLoopNum1);
                Reg::DataCopyUnAlignPost(addr1, u1, 0);
            }
        }
    }
}

template <typename T, typename U, const bool isTail>
template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
__aicore__ inline void DynamicMxQuantNotTailAxisFP8<T, U, isTail>::ComputecuBLAS(
    int64_t dataLen, int64_t blockCount, __ubuf__ T* xAddr, __ubuf__ bfloat16_t* bf16Addr, __ubuf__ uint8_t* mxScaleAddr, __ubuf__ uint8_t* yAddr)
{
    constexpr uint32_t vfNum16 = Ops::Base::GetVRegSize() / sizeof(T);     // 寄存器单次能处理的长度
    constexpr uint32_t vfNum32 = Ops::Base::GetVRegSize() / sizeof(float); // cast到FP32后单个寄存器中的元素个数
    uint16_t regLoop = static_cast<uint16_t>(dataLen) / static_cast<uint16_t>(vfNum32);
    uint16_t tailVfLen = static_cast<uint16_t>(dataLen) % static_cast<uint16_t>(vfNum32);
    uint32_t singleLoopNum = dataLen <= vfNum32 ? vfNum16 : vfNum32;
    uint32_t singleTailLoopNum = tailVfLen;
    int64_t outDataLenAlign = this->ubDim_ == DIM2 ? (dataLen + FP8_OUT_ELE_PER_BLK - 1) / FP8_OUT_ELE_PER_BLK *
                                                         FP8_OUT_ELE_PER_BLK :
                                                     dataLen;
    float invDtypeMax = 0;
    if constexpr (IsSame<U, fp8_e4m3fn_t>::value) {
        invDtypeMax = FP8_E4M3_INV_MAX; // 1.0f / 448.0f
    } else if constexpr (IsSame<U, fp8_e5m2_t>::value) {
        invDtypeMax = FP8_E5M2_INV_MAX; // 1.0f / 57344.0f
    }
    if constexpr (isTail) {
        outDataLenAlign = 1;
    }
    __VEC_SCOPE__
    {
        Reg::RegTensor<T> x;
        Reg::RegTensor<bfloat16_t> xBF16;
        Reg::RegTensor<uint16_t> absMaskBF16;
        Reg::RegTensor<uint16_t> fullZero;
        Reg::RegTensor<uint32_t> zeroU32;
        Reg::RegTensor<uint32_t> manMaskFP32;
        Reg::RegTensor<uint32_t> fp8NanFP32;
        Reg::RegTensor<uint32_t> biasU32;
        Reg::RegTensor<uint32_t> nanU32;

        Reg::RegTensor<uint16_t> expScaleMxYZeroBF16;
        Reg::RegTensor<uint16_t> expMaxReShareExpYOneFP16;
        Reg::RegTensor<uint32_t> expMaxAdd1FP32;
        Reg::RegTensor<uint32_t> expAndReShareExpFP32;
        Reg::RegTensor<uint32_t> manMxScaleFP32;

        Reg::RegTensor<float> yZero;
        Reg::RegTensor<float> yOne;
        Reg::RegTensor<float> reversedShareExp0FP32;
        Reg::RegTensor<float> reversedShareExp1FP32;
        Reg::RegTensor<bfloat16_t> valueBF16;
        Reg::RegTensor<U> yZeroFP8;
        Reg::RegTensor<uint8_t> outZeromxScaleFp8;

        Reg::UnalignReg u0;
        Reg::UnalignReg u1;
        Reg::MaskReg infMask;
        Reg::MaskReg zeroMask;
        Reg::MaskReg p0;
        Reg::MaskReg p1;
        Reg::MaskReg p2;
        Reg::MaskReg p3;
        Reg::MaskReg preMaskScale = Reg::CreateMask<uint32_t>();
        Reg::MaskReg maskAll =
            Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();

        static constexpr Reg::CastTrait castTraitZero = {
            Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
            Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
        static constexpr Reg::CastTrait castTraitOne = {
            Reg::RegLayout::ONE, Reg::SatMode::UNKNOWN,
            Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
        static constexpr Reg::CastTrait castTrait32to8 = {
            Reg::RegLayout::ZERO, Reg::SatMode::SAT,
            Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
        static constexpr Reg::CastTrait castTraitHalf2Float = {
            Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
            Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

        Reg::Duplicate(absMaskBF16, BF16_ABS_MASK);
        Reg::Duplicate(zeroU32, 0);
        Reg::Duplicate(manMaskFP32, FP32_MAN_MASK);
        Reg::Duplicate(fp8NanFP32, FP8_MAX_EXP_IN_FP32);
        Reg::Duplicate(biasU32, FP32_EXP_BIAS_CUBLAS);
        Reg::Duplicate(nanU32, FP32_NAN_PACK);
        Reg::Duplicate(fullZero, 0);

        uint32_t pnum = vfNum32;
        p0 = Reg::UpdateMask<T>(pnum);
        for (uint16_t i = 0; i < regLoop; i++) {
            if constexpr (IsSame<T, float>::value) {
                Reg::DataCopyUnAlignPre(u0, bf16Addr + i * vfNum32);
                Reg::DataCopyUnAlign(xBF16, u0, bf16Addr + i * vfNum32);
                Reg::And(
                    (Reg::RegTensor<uint16_t>&)expMaxReShareExpYOneFP16,
                    (Reg::RegTensor<uint16_t>&)xBF16, absMaskBF16, p0);
            } else {
                this->template LoadData<RoundMode::CAST_TRUNC, roundMode>(xAddr, i * vfNum32, x, p0);
                Reg::And(
                    (Reg::RegTensor<uint16_t>&)expMaxReShareExpYOneFP16,
                    (Reg::RegTensor<uint16_t>&)x, absMaskBF16, p0);
            }
            for (uint16_t j = 1; j < static_cast<uint16_t>(blockCount); j++) {
                if constexpr (IsSame<T, float>::value) {
                    Reg::DataCopyUnAlignPre(u0, bf16Addr + j * dataLen + i * vfNum32);
                    Reg::DataCopyUnAlign(xBF16, u0, bf16Addr + j * dataLen + i * vfNum32);
                    Reg::And(
                        (Reg::RegTensor<uint16_t>&)expScaleMxYZeroBF16,
                        (Reg::RegTensor<uint16_t>&)xBF16, absMaskBF16, p0);
                } else {
                    this->template LoadData<RoundMode::CAST_TRUNC, roundMode>(
                        xAddr, j * dataLen + i * vfNum32, x, p0);
                    Reg::And(
                        (Reg::RegTensor<uint16_t>&)expScaleMxYZeroBF16,
                        (Reg::RegTensor<uint16_t>&)x, absMaskBF16, p0);
                }
                Reg::Max(
                    expMaxReShareExpYOneFP16,
                    (Reg::RegTensor<uint16_t>&)expMaxReShareExpYOneFP16,
                    (Reg::RegTensor<uint16_t>&)expScaleMxYZeroBF16, p0);
            }
            Reg::Interleave(
                expMaxReShareExpYOneFP16, fullZero, expMaxReShareExpYOneFP16, fullZero);
            Reg::Cast<float, T, castTraitHalf2Float>(
                (Reg::RegTensor<float>&)expMaxAdd1FP32,
                (Reg::RegTensor<T>&)expMaxReShareExpYOneFP16, preMaskScale);
            // 校验
            Reg::CompareScalar<uint32_t, CMPMODE::LT>(
                infMask, expMaxAdd1FP32, FP32_MAX_EXP, preMaskScale);
            Reg::Compare<uint32_t, CMPMODE::NE>(
                zeroMask, expMaxAdd1FP32, zeroU32, preMaskScale);
            Reg::Muls(
                (Reg::RegTensor<float>&)expMaxAdd1FP32,
                (Reg::RegTensor<float>&)expMaxAdd1FP32, invDtypeMax, preMaskScale);
            Reg::ShiftRights(
                expAndReShareExpFP32, expMaxAdd1FP32, FP32_SHR_NUM, preMaskScale); // Exp
            Reg::And(
                manMxScaleFP32, expMaxAdd1FP32, manMaskFP32, preMaskScale); // Man
            // 条件
            Reg::CompareScalar<uint32_t, CMPMODE::GT>(
                p1, expAndReShareExpFP32, FP32_NUMBER_ZERO, preMaskScale);
            Reg::CompareScalar<uint32_t, CMPMODE::LT>(
                p2, expAndReShareExpFP32, FP32_NUMBER_254, preMaskScale);
            Reg::CompareScalar<uint32_t, CMPMODE::GT>(
                p3, manMxScaleFP32, FP32_NUMBER_ZERO, preMaskScale);
            Reg::MaskAnd(p1, p1, p2, preMaskScale);
            Reg::MaskAnd(p1, p1, p3, preMaskScale);
            Reg::CompareScalar<uint32_t, CMPMODE::EQ>(
                p2, expAndReShareExpFP32, FP32_NUMBER_ZERO, preMaskScale);
            Reg::CompareScalar<uint32_t, CMPMODE::GT>(
                p3, manMxScaleFP32, FP32_NUMBER_HALF, preMaskScale);
            Reg::MaskAnd(p2, p2, p3, preMaskScale);
            Reg::MaskXor(p1, p1, p2, preMaskScale);
            // 向上取整
            Reg::Adds(expMaxAdd1FP32, expAndReShareExpFP32, 1, preMaskScale);
            Reg::Select(
                manMxScaleFP32, expMaxAdd1FP32, expAndReShareExpFP32, p1);
            // 校验
            Reg::Select<uint32_t>(
                manMxScaleFP32, manMxScaleFP32, fp8NanFP32, infMask);
            Reg::Select<uint32_t>(
                manMxScaleFP32, manMxScaleFP32, zeroU32, zeroMask);
            Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>(
                expScaleMxYZeroBF16, manMxScaleFP32);
            Reg::Pack<uint8_t, uint16_t, Reg::HighLowPart::LOWEST>(
                outZeromxScaleFp8, expScaleMxYZeroBF16);
            Reg::DataCopyUnAlign(mxScaleAddr, outZeromxScaleFp8, u1, vfNum32); // 从寄存器搬到UB
            Reg::DataCopyUnAlignPost(mxScaleAddr, u1, 0);
            // 求1/scale
            Reg::ShiftLefts(
                manMxScaleFP32, manMxScaleFP32, BF16_SHR_NUM, preMaskScale);
            Reg::Sub(
                expAndReShareExpFP32, biasU32, manMxScaleFP32, preMaskScale);
            // 校验
            Reg::Select<uint32_t>(
                expAndReShareExpFP32, expAndReShareExpFP32, nanU32, infMask);
            Reg::Select<uint32_t>(
                expAndReShareExpFP32, expAndReShareExpFP32, zeroU32, zeroMask);
            Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>(
                expMaxReShareExpYOneFP16, expAndReShareExpFP32);
            // 求data value
            for (uint16_t j = 0; j < static_cast<uint16_t>(blockCount); j++) {
                this->template LoadData<toBf16RoundMode, roundMode, true>(
                    xAddr, j * dataLen + i * vfNum32, x, p0);
                if constexpr (IsSame<T, half>::value || IsSame<T, float>::value) {
                    Reg::Cast<float, T, castTraitZero>(yZero, x, p0);
                    Reg::Cast<float, T, castTraitOne>(yOne, x, p0);
                    Reg::Cast<float, bfloat16_t, castTraitZero>(
                        reversedShareExp0FP32,
                        (Reg::RegTensor<bfloat16_t>&)expMaxReShareExpYOneFP16, p0);
                    Reg::Cast<float, bfloat16_t, castTraitOne>(
                        reversedShareExp1FP32,
                        (Reg::RegTensor<bfloat16_t>&)expMaxReShareExpYOneFP16, p0);
                    Reg::Mul(yZero, yZero, reversedShareExp0FP32, maskAll);
                    Reg::Mul(yOne, yOne, reversedShareExp1FP32, maskAll);
                } else {
                    Reg::Mul(
                        valueBF16, x,
                        (Reg::RegTensor<bfloat16_t>&)expMaxReShareExpYOneFP16, p0);
                    Reg::Cast<float, bfloat16_t, castTraitZero>(yZero, valueBF16, maskAll);
                    Reg::Cast<float, bfloat16_t, castTraitOne>(yOne, valueBF16, maskAll);
                }
                Reg::Interleave(yZero, yOne, yZero, yOne);
                Reg::Cast<U, float, castTrait32to8>(yZeroFP8, yZero, maskAll);
                Reg::Pack(expScaleMxYZeroBF16, (Reg::RegTensor<uint32_t>&)yZeroFP8);
                Reg::Pack(outZeromxScaleFp8, expScaleMxYZeroBF16);
                auto addr = yAddr + (j * outDataLenAlign + i * vfNum32);
                Reg::DataCopyUnAlign(addr, outZeromxScaleFp8, u1, singleLoopNum);
                Reg::DataCopyUnAlignPost(addr, u1, 0);
            }
        }

        uint32_t tailPnum = tailVfLen;
        p0 = Reg::UpdateMask<T>(tailPnum);
        if (tailVfLen != 0) {
            if constexpr (IsSame<T, float>::value) {
                Reg::DataCopyUnAlignPre(u0, bf16Addr + regLoop * vfNum32);
                Reg::DataCopyUnAlign(xBF16, u0, bf16Addr + regLoop * vfNum32);
                Reg::And(
                    (Reg::RegTensor<uint16_t>&)expMaxReShareExpYOneFP16,
                    (Reg::RegTensor<uint16_t>&)xBF16, absMaskBF16, p0);
            } else {
                this->template LoadData<RoundMode::CAST_TRUNC, roundMode>(xAddr, regLoop * vfNum32, x, p0);
                Reg::And(
                    (Reg::RegTensor<uint16_t>&)expMaxReShareExpYOneFP16,
                    (Reg::RegTensor<uint16_t>&)x, absMaskBF16, p0);
            }
            for (uint16_t j = 1; j < static_cast<uint16_t>(blockCount); j++) {
                if constexpr (IsSame<T, float>::value) {
                    Reg::DataCopyUnAlignPre(u0, bf16Addr + regLoop * vfNum32 + j * dataLen);
                    Reg::DataCopyUnAlign(xBF16, u0, bf16Addr + regLoop * vfNum32 + j * dataLen);
                    Reg::And(
                        (Reg::RegTensor<uint16_t>&)expScaleMxYZeroBF16,
                        (Reg::RegTensor<uint16_t>&)xBF16, absMaskBF16, p0);
                } else {
                    this->template LoadData<RoundMode::CAST_TRUNC, roundMode>(
                        xAddr, regLoop * vfNum32 + j * dataLen, x, p0);
                    Reg::And(
                        (Reg::RegTensor<uint16_t>&)expScaleMxYZeroBF16,
                        (Reg::RegTensor<uint16_t>&)x, absMaskBF16, p0);
                }
                Reg::Max(
                    expMaxReShareExpYOneFP16,
                    (Reg::RegTensor<uint16_t>&)expMaxReShareExpYOneFP16,
                    (Reg::RegTensor<uint16_t>&)expScaleMxYZeroBF16, p0);
            }
            Reg::Interleave(
                expMaxReShareExpYOneFP16, fullZero, expMaxReShareExpYOneFP16, fullZero);
            Reg::Cast<float, T, castTraitHalf2Float>(
                (Reg::RegTensor<float>&)expMaxAdd1FP32,
                (Reg::RegTensor<T>&)expMaxReShareExpYOneFP16, preMaskScale);
            // 校验
            Reg::CompareScalar<uint32_t, CMPMODE::LT>(
                infMask, expMaxAdd1FP32, FP32_MAX_EXP, preMaskScale);
            Reg::Compare<uint32_t, CMPMODE::NE>(
                zeroMask, expMaxAdd1FP32, zeroU32, preMaskScale);
            Reg::Muls(
                (Reg::RegTensor<float>&)expMaxAdd1FP32,
                (Reg::RegTensor<float>&)expMaxAdd1FP32, invDtypeMax, preMaskScale);
            Reg::ShiftRights(
                expAndReShareExpFP32, expMaxAdd1FP32, FP32_SHR_NUM, preMaskScale); // Exp
            Reg::And(
                manMxScaleFP32, expMaxAdd1FP32, manMaskFP32, preMaskScale); // Man
            // 条件
            Reg::CompareScalar<uint32_t, CMPMODE::GT>(
                p1, expAndReShareExpFP32, FP32_NUMBER_ZERO, preMaskScale);
            Reg::CompareScalar<uint32_t, CMPMODE::LT>(
                p2, expAndReShareExpFP32, FP32_NUMBER_254, preMaskScale);
            Reg::CompareScalar<uint32_t, CMPMODE::GT>(
                p3, manMxScaleFP32, FP32_NUMBER_ZERO, preMaskScale);
            Reg::MaskAnd(p1, p1, p2, preMaskScale);
            Reg::MaskAnd(p1, p1, p3, preMaskScale);
            Reg::CompareScalar<uint32_t, CMPMODE::EQ>(
                p2, expAndReShareExpFP32, FP32_NUMBER_ZERO, preMaskScale);
            Reg::CompareScalar<uint32_t, CMPMODE::GT>(
                p3, manMxScaleFP32, FP32_NUMBER_HALF, preMaskScale);
            Reg::MaskAnd(p2, p2, p3, preMaskScale);
            Reg::MaskXor(p1, p1, p2, preMaskScale);
            // 向上取整
            Reg::Adds(expMaxAdd1FP32, expAndReShareExpFP32, 1, preMaskScale);
            Reg::Select(
                manMxScaleFP32, expMaxAdd1FP32, expAndReShareExpFP32, p1);
            // 校验
            Reg::Select<uint32_t>(
                manMxScaleFP32, manMxScaleFP32, fp8NanFP32, infMask);
            Reg::Select<uint32_t>(
                manMxScaleFP32, manMxScaleFP32, zeroU32, zeroMask);
            Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>(
                expScaleMxYZeroBF16, manMxScaleFP32);
            Reg::Pack<uint8_t, uint16_t, Reg::HighLowPart::LOWEST>(
                outZeromxScaleFp8, expScaleMxYZeroBF16);
            Reg::DataCopyUnAlign(mxScaleAddr, outZeromxScaleFp8, u1, tailVfLen); // 从寄存器搬到UB
            Reg::DataCopyUnAlignPost(mxScaleAddr, u1, 0);
            // 求1/scale
            Reg::ShiftLefts(
                manMxScaleFP32, manMxScaleFP32, BF16_SHR_NUM, preMaskScale);
            Reg::Sub(
                expAndReShareExpFP32, biasU32, manMxScaleFP32, preMaskScale);
            // 校验
            Reg::Select<uint32_t>(
                expAndReShareExpFP32, expAndReShareExpFP32, nanU32, infMask);
            Reg::Select<uint32_t>(
                expAndReShareExpFP32, expAndReShareExpFP32, zeroU32, zeroMask);
            Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>(
                expMaxReShareExpYOneFP16, expAndReShareExpFP32);
            if constexpr (isTail) {
                Reg::Duplicate(expMaxReShareExpYOneFP16, expMaxReShareExpYOneFP16, p0);
            }
            // 求data value
            for (uint16_t j = 0; j < static_cast<uint16_t>(blockCount); j++) {
                this->template LoadData<toBf16RoundMode, roundMode, true>(
                    xAddr, regLoop * vfNum32 + j * dataLen, x, p0);
                if constexpr (IsSame<T, half>::value || IsSame<T, float>::value) {
                    Reg::Cast<float, T, castTraitZero>(yZero, x, p0);
                    Reg::Cast<float, T, castTraitOne>(yOne, x, p0);
                    Reg::Cast<float, bfloat16_t, castTraitZero>(
                        reversedShareExp0FP32,
                        (Reg::RegTensor<bfloat16_t>&)expMaxReShareExpYOneFP16, p0);
                    Reg::Cast<float, bfloat16_t, castTraitOne>(
                        reversedShareExp1FP32,
                        (Reg::RegTensor<bfloat16_t>&)expMaxReShareExpYOneFP16, p0);
                    Reg::Mul(yZero, yZero, reversedShareExp0FP32, maskAll);
                    Reg::Mul(yOne, yOne, reversedShareExp1FP32, maskAll);
                } else {
                    Reg::Mul(
                        valueBF16, x,
                        (Reg::RegTensor<bfloat16_t>&)expMaxReShareExpYOneFP16, p0);
                    Reg::Cast<float, bfloat16_t, castTraitZero>(yZero, valueBF16, maskAll);
                    Reg::Cast<float, bfloat16_t, castTraitOne>(yOne, valueBF16, maskAll);
                }
                Reg::Interleave(yZero, yOne, yZero, yOne);
                Reg::Cast<U, float, castTrait32to8>(yZeroFP8, yZero, maskAll);
                Reg::Pack(expScaleMxYZeroBF16, (Reg::RegTensor<uint32_t>&)yZeroFP8);
                Reg::Pack(outZeromxScaleFp8, expScaleMxYZeroBF16);
                auto addr = yAddr + (regLoop * vfNum32 + j * outDataLenAlign);
                Reg::DataCopyUnAlign(addr, outZeromxScaleFp8, u1, singleTailLoopNum);
                Reg::DataCopyUnAlignPost(addr, u1, 0);
            }
        }
    }
}
} // namespace DynamicMxQuant
#endif // DYNAMIC_MX_QUANT_NOT_TAIL_AXIS_FP8_H
