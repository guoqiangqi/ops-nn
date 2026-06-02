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
 * \file dynamic_mx_quant_not_tail_axis_optimize_fp8.h
 * \brief
 */

#ifndef DYNAMIC_MX_QUANT_NOT_TAIL_AXIS_OPTIMIZE_FP8_H
#define DYNAMIC_MX_QUANT_NOT_TAIL_AXIS_OPTIMIZE_FP8_H

#include "dynamic_mx_quant_not_tail_axis_base_fp8.h"
#include "op_kernel/math_util.h"

namespace DynamicMxQuant {
using namespace AscendC;

template <typename T, typename U, const bool isTail>
class DynamicMxQuantNotTailAxisOptimizeFP8 : public DynamicMxQuantBaseFP8<T, U, isTail> {
public:
    __aicore__ inline DynamicMxQuantNotTailAxisOptimizeFP8(){};
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR y, GM_ADDR mxScale, GM_ADDR workspace, const DynamicMxQuantTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void SplitPreAxisCompute(int64_t ubFactor, int64_t blockSizeIdx);
    template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
    __aicore__ inline void ComputeOCP(
        int64_t dataLen, int64_t blockCount, __ubuf__ T* xAddr, __ubuf__ uint8_t* mxScaleAddr, __ubuf__ uint8_t* yAddr);
    template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
    __aicore__ inline void ComputeCuBLAS(
        int64_t dataLen, int64_t blockCount, __ubuf__ T* xAddr, __ubuf__ uint8_t* mxScaleAddr, __ubuf__ uint8_t* yAddr);
    
    template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
    __aicore__ inline void ComputeOCPBf16(
        int64_t dataLen, int64_t blockCount, __ubuf__ bfloat16_t* xAddr, __ubuf__ uint8_t* mxScaleAddr, __ubuf__ uint8_t* yAddr);
    template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
    __aicore__ inline void ComputeCuBLASBf16(
        int64_t dataLen, int64_t blockCount, __ubuf__ bfloat16_t* xAddr, __ubuf__ uint8_t* mxScaleAddr, __ubuf__ uint8_t* yAddr);

private:
    TBuf<QuePosition::VECCALC> maxExpBuf_;
    TBuf<QuePosition::VECCALC> bf16ScratchBuffer_;
    int64_t blockLoopOffset_ = 0;
    int64_t blockOffset_ = 0;
    int64_t scaleBlockOffset_ = 0;
    int64_t bufferSize_ = 0;
};

template <typename T, typename U, const bool isTail>
__aicore__ inline void DynamicMxQuantNotTailAxisOptimizeFP8<T, U, isTail>::Init(
    GM_ADDR x, GM_ADDR y, GM_ADDR mxScale, GM_ADDR workspace, const DynamicMxQuantTilingData* tilingData)
{
    this->BaseInit(x, y, mxScale, workspace, tilingData);
    if (this->blockIdx_ >= this->usedCoreNum_) {
        return;
    }
    blockLoopOffset_ = this->blockIdx_ * this->blockFactor_;

    scaleBlockOffset_ = blockLoopOffset_ * this->ubFactor_ * this->postAxisSize_;
    if (this->isPad_) {
        int64_t blockLoopMod = blockLoopOffset_ * this->ubFactor_ % this->blockSizeNumInAxis_;
        int64_t fullAxisNum = blockLoopOffset_ * this->ubFactor_ / this->blockSizeNumInAxis_;
        blockOffset_ = fullAxisNum * (this->fullBlockSizeNumInAxis_ * this->blockSize_ + this->tailBlockSize_) *
                           this->postAxisSize_ +
                       blockLoopMod * this->blockSize_ * this->postAxisSize_;
    } else {
        blockOffset_ = this->blockSize_ * scaleBlockOffset_;
    }
    bufferSize_ = this->ubFactor_ * this->blockSize_ * this->postAxisSize_ * sizeof(T);

    this->xGm_.SetGlobalBuffer((__gm__ T*)(x) + blockOffset_);
    this->mxScaleGm_.SetGlobalBuffer((__gm__ uint8_t*)(mxScale) + scaleBlockOffset_);
    this->workspaceGm_.SetGlobalBuffer((__gm__ uint8_t*)(workspace) + scaleBlockOffset_);
    this->yGm_.SetGlobalBuffer((__gm__ uint8_t*)(y) + blockOffset_);

    bufferSize_ = Ops::Base::CeilAlign(bufferSize_, static_cast<int64_t>(Ops::Base::GetUbBlockSize()));
    this->pipe_.InitBuffer(this->inQueue_, DB_BUFFER, bufferSize_);
    this->pipe_.InitBuffer(this->mxScaleQueue_, DB_BUFFER, bufferSize_);
    this->pipe_.InitBuffer(this->outQueue_, DB_BUFFER, bufferSize_);
    this->pipe_.InitBuffer(maxExpBuf_, Ops::Base::GetVRegSize());
    if constexpr (IsSame<T, float>::value) {
        this->pipe_.InitBuffer(bf16ScratchBuffer_, bufferSize_ / sizeof(T) * sizeof(bfloat16_t));
    }
}

template <typename T, typename U, const bool isTail>
__aicore__ inline void DynamicMxQuantNotTailAxisOptimizeFP8<T, U, isTail>::Process()
{
    if (this->blockIdx_ >= this->usedCoreNum_) {
        return;
    }
    int64_t loopSize = this->isTailBlock_ ? this->tailBlockFactor_ : this->blockFactor_;
    int64_t blockSizeNumInPreCore = blockLoopOffset_ * this->ubFactor_;
    int64_t scaleDataLen = this->ubFactor_ * this->postAxisSize_;
    int64_t offset = 0;
    for (int64_t loopIter = 0; loopIter < loopSize - 1; loopIter++) {
        int64_t blockSizeIdx = blockSizeNumInPreCore + loopIter * this->ubFactor_;
        int64_t dataLen = this->CalcDataLen(this->ubFactor_, blockSizeIdx, scaleDataLen);
        this->InitCopyParams(1, dataLen);
        this->CopyIn(offset);
        SplitPreAxisCompute(this->ubFactor_, blockSizeIdx);
        this->CopyOut(offset, loopIter * scaleDataLen, scaleDataLen);
        offset += dataLen;
    }
    int64_t ubFactor = this->isTailBlock_ ? this->tailUbFactor_ : this->ubFactor_;
    scaleDataLen = ubFactor * this->postAxisSize_;
    int64_t blockSizeIdx = blockSizeNumInPreCore + (loopSize - 1) * this->ubFactor_;
    int64_t dataLen = this->CalcDataLen(ubFactor, blockSizeIdx, scaleDataLen);
    this->InitCopyParams(1, dataLen);
    this->CopyIn(offset);
    SplitPreAxisCompute(ubFactor, blockSizeIdx);
    this->CopyOut(offset, (loopSize - 1) * this->ubFactor_ * this->postAxisSize_, scaleDataLen);
}

template <typename T, typename U, const bool isTail>
__aicore__ inline void DynamicMxQuantNotTailAxisOptimizeFP8<T, U, isTail>::SplitPreAxisCompute(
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
        auto xAddr = (__ubuf__ T*)x.GetPhyAddr() + offset;
        auto mxScaleAddr = (__ubuf__ uint8_t*)mxScale.GetPhyAddr() + i * this->postAxisSize_;
        auto yAddr = (__ubuf__ uint8_t*)y.GetPhyAddr() + offset;
        int64_t blockCount = this->BlockCountInCurCompute(blockSizeIdx + i + 1);
        if (this->scaleAlg_) {
            if constexpr (IsSame<T, float>::value) {
                ComputeCuBLASBf16<RoundMode::CAST_TRUNC, RoundMode::CAST_RINT>(
                    this->postAxisSize_, blockCount, bf16BaseAddr + offset, mxScaleAddr, yAddr);
            } else if constexpr (IsSame<T, bfloat16_t>::value) {
                ComputeCuBLASBf16<RoundMode::CAST_TRUNC, RoundMode::CAST_RINT>(
                    this->postAxisSize_, blockCount, xAddr, mxScaleAddr, yAddr);
            } else {
                ComputeCuBLAS<RoundMode::CAST_TRUNC, RoundMode::CAST_RINT>(
                    this->postAxisSize_, blockCount, xAddr, mxScaleAddr, yAddr);
            }
        } else {
            if constexpr (IsSame<T, float>::value) {
                ComputeOCPBf16<RoundMode::CAST_TRUNC, RoundMode::CAST_RINT>(
                    this->postAxisSize_, blockCount, bf16BaseAddr + offset, mxScaleAddr, yAddr);
            } else if constexpr (IsSame<T, bfloat16_t>::value) {
                ComputeOCPBf16<RoundMode::CAST_TRUNC, RoundMode::CAST_RINT>(
                    this->postAxisSize_, blockCount, xAddr, mxScaleAddr, yAddr);
            } else {
                ComputeOCP<RoundMode::CAST_TRUNC, RoundMode::CAST_RINT>(
                    this->postAxisSize_, blockCount, xAddr, mxScaleAddr, yAddr);
            }
        }
        offset += blockCount * this->postAxisSize_;
    }
    this->inQueue_.template FreeTensor(x);
    this->mxScaleQueue_.template EnQue(mxScale);
    this->outQueue_.template EnQue(y);
}

template <typename T, typename U, const bool isTail>
template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
__aicore__ inline void DynamicMxQuantNotTailAxisOptimizeFP8<T, U, isTail>::ComputeOCP(
    int64_t dataLen, int64_t blockCount, __ubuf__ T* xAddr, __ubuf__ uint8_t* mxScaleAddr, __ubuf__ uint8_t* yAddr)
{
    constexpr uint32_t vfLen = Ops::Base::GetVRegSize() / sizeof(T);     // 寄存器单次处理能处理的长度
    constexpr uint32_t vfNum = Ops::Base::GetVRegSize() / sizeof(float); // cast到FP32后单个寄存器中的元素个数
    uint16_t rowsSingleLoop =
        static_cast<uint16_t>(min(blockCount, static_cast<int64_t>(vfLen) / dataLen)); // 单次处理能处理的行数
    uint16_t dataLenSingleLoop = rowsSingleLoop * static_cast<uint16_t>(dataLen);      // 单次处理长度
    uint16_t regLoop = Ceil(static_cast<uint16_t>(blockCount), rowsSingleLoop);        // 循环数
    uint16_t rowsTailLoop = static_cast<uint16_t>(blockCount) % rowsSingleLoop;        // 尾循环处理的行数
    uint32_t loopNum0 = dataLenSingleLoop <= vfNum ? dataLenSingleLoop : vfNum;
    uint32_t loopNum1 = dataLenSingleLoop <= vfNum ? 0 : (dataLenSingleLoop - vfNum);
    if (rowsTailLoop == 0) {
        rowsTailLoop = rowsSingleLoop;
    }
    uint16_t dataLenTailLoop = rowsTailLoop * static_cast<uint16_t>(dataLen); // 尾循环处理的长度
    uint32_t tailLoopNum0 = dataLenTailLoop <= vfNum ? dataLenTailLoop : vfNum;
    uint32_t tailLoopNum1 = dataLenTailLoop <= vfNum ? 0 : (dataLenTailLoop - vfNum);
    uint16_t loopSize =
        static_cast<uint16_t>(DIGIT_SIXTY_THREE - AscendC::ScalarCountLeadingZero(static_cast<uint64_t>(rowsSingleLoop))); // 求最大指数行的二分次数
    uint16_t rows = 1 << loopSize; // 最接近rowsSingleLoop的2次方数
    uint16_t expOffset = rows * static_cast<uint16_t>(dataLen);
    uint16_t fp8Bf16MaxExp = 0;
    if constexpr (IsSame<U, fp8_e4m3fn_t>::value) {
        fp8Bf16MaxExp = FP8_E4M3_MAX_EXP;
    } else if constexpr (IsSame<U, fp8_e5m2_t>::value) {
        fp8Bf16MaxExp = FP8_E5M2_MAX_EXP;
    }

    LocalTensor<uint16_t> maxExpTensor = maxExpBuf_.Get<uint16_t>();
    auto maxExpAddr = (__ubuf__ uint16_t*)maxExpTensor.GetPhyAddr();
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<T> x;
        AscendC::MicroAPI::RegTensor<bfloat16_t> xBF16;
        AscendC::MicroAPI::RegTensor<uint16_t> expU16;
        AscendC::MicroAPI::RegTensor<uint16_t> expMaxU16;
        AscendC::MicroAPI::RegTensor<uint16_t> maxEleU16;
        AscendC::MicroAPI::RegTensor<uint16_t> fp8NanU16;
        AscendC::MicroAPI::RegTensor<uint16_t> fp8MaxExpU16;
        AscendC::MicroAPI::RegTensor<uint16_t> shareExpU16;
        AscendC::MicroAPI::RegTensor<uint16_t> mxScaleBF16;
        AscendC::MicroAPI::RegTensor<uint8_t> mxScale;
        AscendC::MicroAPI::RegTensor<uint16_t> specialExpU16;
        AscendC::MicroAPI::RegTensor<uint16_t> reversedShareExpBF16;
        AscendC::MicroAPI::RegTensor<float> reversedShareExp0FP32;
        AscendC::MicroAPI::RegTensor<float> reversedShareExp1FP32;
        AscendC::MicroAPI::RegTensor<uint16_t> biasU16;
        AscendC::MicroAPI::RegTensor<uint16_t> zeroU16;
        AscendC::MicroAPI::RegTensor<uint16_t> nanU16;
        AscendC::MicroAPI::RegTensor<uint8_t> outZero;
        AscendC::MicroAPI::RegTensor<uint8_t> outOne;
        AscendC::MicroAPI::RegTensor<uint16_t> yZeroU16;
        AscendC::MicroAPI::RegTensor<uint16_t> yOneU16;
        AscendC::MicroAPI::RegTensor<float> yZero;
        AscendC::MicroAPI::RegTensor<float> yOne;
        AscendC::MicroAPI::RegTensor<U> yZeroFP8;
        AscendC::MicroAPI::RegTensor<U> yOneFP8;
        AscendC::MicroAPI::RegTensor<bfloat16_t> valueBF16;
        AscendC::MicroAPI::RegTensor<uint16_t> invalidMaskFp16;
        AscendC::MicroAPI::RegTensor<uint16_t> xSelectU16;
        AscendC::MicroAPI::UnalignReg u0;
        AscendC::MicroAPI::UnalignReg u1;
        AscendC::MicroAPI::MaskReg zeroMask;
        AscendC::MicroAPI::MaskReg infMask;
        AscendC::MicroAPI::MaskReg invalidDataMask;
        AscendC::MicroAPI::MaskReg specialDataMask;
        AscendC::MicroAPI::MaskReg maskAll = AscendC::MicroAPI::CreateMask<uint16_t, AscendC::MicroAPI::MaskPattern::ALL>();
        static constexpr AscendC::MicroAPI::CastTrait castTraitZero = {
            AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
        static constexpr AscendC::MicroAPI::CastTrait castTraitOne = {
            AscendC::MicroAPI::RegLayout::ONE, AscendC::MicroAPI::SatMode::UNKNOWN,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
        static constexpr AscendC::MicroAPI::CastTrait castTrait32to8 = {
            AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::SAT,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
        static constexpr AscendC::MicroAPI::CastTrait castTraitHalf2Bf16 = {
            IsSame<T, half>::value ? AscendC::MicroAPI::RegLayout::UNKNOWN : AscendC::MicroAPI::RegLayout::ZERO,
            IsSame<T, half>::value ? AscendC::MicroAPI::SatMode::UNKNOWN : AscendC::MicroAPI::SatMode::NO_SAT,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_TRUNC}; 
        AscendC::MicroAPI::Duplicate(fp8MaxExpU16, fp8Bf16MaxExp);
        AscendC::MicroAPI::Duplicate(maxEleU16, BF16_MAX_EXP);
        AscendC::MicroAPI::Duplicate(nanU16, BF16_NAN_CUSTOM);
        AscendC::MicroAPI::Duplicate(fp8NanU16, FP8_DEFAULT_MAX_EXP);
        AscendC::MicroAPI::Duplicate(biasU16, BF16_EXP_BIAS);
        AscendC::MicroAPI::Duplicate(zeroU16, 0);
        AscendC::MicroAPI::Duplicate(specialExpU16, BF16_SPECIAL_EXP_THRESHOLD);
        AscendC::MicroAPI::Duplicate(invalidMaskFp16, FP16_INVALID);

        uint32_t pnum = dataLenSingleLoop;
        uint32_t tailPnum = dataLenTailLoop;
        AscendC::MicroAPI::MaskReg pnumMask = AscendC::MicroAPI::UpdateMask<uint16_t>(pnum);
        AscendC::MicroAPI::MaskReg tailPnumMask = AscendC::MicroAPI::UpdateMask<uint16_t>(tailPnum);
        AscendC::MicroAPI::Duplicate(expMaxU16, 0);
        for (uint16_t i = 0; i < static_cast<uint16_t>(regLoop - 1); i++) {
            this->template LoadData<RoundMode::CAST_TRUNC, roundMode>(xAddr, i * dataLenSingleLoop, x,
                pnumMask);
            if constexpr (IsSame<T, half>::value) {
                AscendC::MicroAPI::And(
                    xSelectU16, (AscendC::MicroAPI::RegTensor<uint16_t>&)x, invalidMaskFp16, pnumMask);
                AscendC::MicroAPI::Compare<uint16_t, CMPMODE::NE>(
                    invalidDataMask, xSelectU16, invalidMaskFp16, pnumMask);
                AscendC::MicroAPI::Cast<bfloat16_t, T, castTraitHalf2Bf16>(xBF16, x, pnumMask);
                AscendC::MicroAPI::And(expU16, (AscendC::MicroAPI::RegTensor<uint16_t>&)xBF16,
                maxEleU16, pnumMask);
                AscendC::MicroAPI::Select<uint16_t>(expU16, expU16, maxEleU16, invalidDataMask);
            // } else if constexpr (IsSame<T, float>::value) {
            //     AscendC::MicroAPI::DataCopyUnAlignPre(u0, bf16Addr + i * dataLenSingleLoop);
            //     AscendC::MicroAPI::DataCopyUnAlign(xBF16, u0, bf16Addr + i * dataLenSingleLoop);
            //     AscendC::MicroAPI::And(expU16, (AscendC::MicroAPI::RegTensor<uint16_t>&)xBF16,
            //     maxEleU16, pnumMask);
            } else {
                AscendC::MicroAPI::And(expU16, (AscendC::MicroAPI::RegTensor<uint16_t>&)x,
                maxEleU16, pnumMask);
            }
            AscendC::MicroAPI::Max(expMaxU16, expMaxU16, expU16, pnumMask);
        }
        this->template LoadData<RoundMode::CAST_TRUNC, roundMode>(xAddr, (regLoop - 1) * dataLenSingleLoop, x,
            tailPnumMask);
        if constexpr (IsSame<T, half>::value) {
            AscendC::MicroAPI::And(
                    xSelectU16, (AscendC::MicroAPI::RegTensor<uint16_t>&)x, invalidMaskFp16, tailPnumMask);
            AscendC::MicroAPI::Compare<uint16_t, CMPMODE::NE>(
                    invalidDataMask, xSelectU16, invalidMaskFp16, tailPnumMask);
            AscendC::MicroAPI::Cast<bfloat16_t, T, castTraitHalf2Bf16>(xBF16, x, tailPnumMask);
            AscendC::MicroAPI::And(expU16, (AscendC::MicroAPI::RegTensor<uint16_t>&)xBF16,
            maxEleU16, tailPnumMask);
            AscendC::MicroAPI::Select<uint16_t>(expU16, expU16, maxEleU16, invalidDataMask);
        // } else if constexpr (IsSame<T, float>::value) {
        //     AscendC::MicroAPI::DataCopyUnAlignPre(u0, bf16Addr + (regLoop - 1) * dataLenSingleLoop);
        //     AscendC::MicroAPI::DataCopyUnAlign(xBF16, u0, bf16Addr + (regLoop - 1) * dataLenSingleLoop);
        //     AscendC::MicroAPI::And(expU16, (AscendC::MicroAPI::RegTensor<uint16_t>&)xBF16,
        //     maxEleU16, tailPnumMask);
        } else {
            AscendC::MicroAPI::And(expU16, (AscendC::MicroAPI::RegTensor<uint16_t>&)x,
            maxEleU16, tailPnumMask);
        }
        AscendC::MicroAPI::Max(expU16, expMaxU16, expU16, tailPnumMask);
        AscendC::MicroAPI::Copy<uint16_t, AscendC::MicroAPI::MaskMergeMode::MERGING>(expMaxU16, expU16,
            tailPnumMask);
        // 二分法求rowsSingleLoop行中的最大行
        AscendC::MicroAPI::DataCopy(maxExpAddr, expMaxU16, pnumMask);
        AscendC::MicroAPI::LocalMemBar<AscendC::MicroAPI::MemType::VEC_STORE, AscendC::MicroAPI::MemType::VEC_LOAD>();
        uint32_t maskNum = dataLenSingleLoop - expOffset;
        AscendC::MicroAPI::MaskReg mask = AscendC::MicroAPI::UpdateMask<uint16_t>(maskNum);
        AscendC::MicroAPI::DataCopyUnAlignPre(u0, maxExpAddr);
        AscendC::MicroAPI::DataCopyUnAlign(expMaxU16, u0, maxExpAddr);
        AscendC::MicroAPI::DataCopyUnAlignPre(u0, maxExpAddr + expOffset);
        AscendC::MicroAPI::DataCopyUnAlign(expU16, u0, maxExpAddr + expOffset);
        AscendC::MicroAPI::Max(expU16, expMaxU16, expU16, mask);
        AscendC::MicroAPI::Copy<uint16_t, AscendC::MicroAPI::MaskMergeMode::MERGING>(expMaxU16, expU16,
            mask);
        for (uint16_t i = 0; i < loopSize; i++) {
            AscendC::MicroAPI::DataCopy(maxExpAddr, expMaxU16, pnumMask);
            AscendC::MicroAPI::LocalMemBar<AscendC::MicroAPI::MemType::VEC_STORE, AscendC::MicroAPI::MemType::VEC_LOAD>();
            expOffset /= DIGIT_TWO;
            maskNum = expOffset;
            mask = AscendC::MicroAPI::UpdateMask<uint16_t>(maskNum);
            AscendC::MicroAPI::DataCopyUnAlignPre(u0, maxExpAddr);
            AscendC::MicroAPI::DataCopyUnAlign(expMaxU16, u0, maxExpAddr);
            AscendC::MicroAPI::DataCopyUnAlignPre(u0, maxExpAddr + expOffset);
            AscendC::MicroAPI::DataCopyUnAlign(expU16, u0, maxExpAddr + expOffset);
            AscendC::MicroAPI::Max(expMaxU16, expMaxU16, expU16, mask);
        }
        maskNum = static_cast<uint32_t>(dataLen);
        mask = AscendC::MicroAPI::UpdateMask<uint16_t>(maskNum);
        AscendC::MicroAPI::Compare<uint16_t, CMPMODE::NE>(infMask, expMaxU16, maxEleU16, mask);
        AscendC::MicroAPI::Compare<uint16_t, CMPMODE::LT>(invalidDataMask, expMaxU16, fp8MaxExpU16,
            mask);
        AscendC::MicroAPI::Select<uint16_t>(expMaxU16, fp8MaxExpU16, expMaxU16, invalidDataMask);
        AscendC::MicroAPI::Sub(expMaxU16, expMaxU16, fp8MaxExpU16, mask);
        AscendC::MicroAPI::ShiftRights(mxScaleBF16, expMaxU16, BF16_SHR_NUM, mask);
        AscendC::MicroAPI::Select<uint16_t>(mxScaleBF16, mxScaleBF16, fp8NanU16, infMask);
        AscendC::MicroAPI::Pack(mxScale, mxScaleBF16);
        AscendC::MicroAPI::DataCopyUnAlign(mxScaleAddr, mxScale, u1, dataLen);
        AscendC::MicroAPI::DataCopyUnAlignPost(mxScaleAddr, u1, 0);

        // 求1/scale
        AscendC::MicroAPI::Compare<uint16_t, CMPMODE::NE>(zeroMask, expMaxU16, zeroU16, mask);
        AscendC::MicroAPI::Compare<uint16_t, CMPMODE::EQ>(specialDataMask, expMaxU16, biasU16, mask);
        AscendC::MicroAPI::Sub(reversedShareExpBF16, biasU16, expMaxU16, mask);
        AscendC::MicroAPI::Select<uint16_t>(reversedShareExpBF16, reversedShareExpBF16, nanU16,
            infMask);
        AscendC::MicroAPI::Select<uint16_t>(reversedShareExpBF16, reversedShareExpBF16, zeroU16,
            zeroMask);
        AscendC::MicroAPI::Select<uint16_t>(reversedShareExpBF16, specialExpU16, reversedShareExpBF16,
            specialDataMask);

        auto scaleAddr = maxExpAddr;
        for (uint16_t i = 0; i < rowsSingleLoop; i++) {
            AscendC::MicroAPI::DataCopyUnAlign(scaleAddr, reversedShareExpBF16, u1, dataLen);
            AscendC::MicroAPI::DataCopyUnAlignPost(scaleAddr, u1, 0);
        }
        AscendC::MicroAPI::LocalMemBar<AscendC::MicroAPI::MemType::VEC_STORE, AscendC::MicroAPI::MemType::VEC_LOAD>();
        AscendC::MicroAPI::DataCopy(reversedShareExpBF16, maxExpAddr);
        // 求data value
        for (uint16_t i = 0; i < static_cast<uint16_t>(regLoop - 1); i++) {
            this->template LoadData<toBf16RoundMode, roundMode, true>(xAddr, i * dataLenSingleLoop, x,
                pnumMask);
            if constexpr (IsSame<T, half>::value) {
                AscendC::MicroAPI::Cast<float, T, castTraitZero>(yZero, x, pnumMask);
                AscendC::MicroAPI::Cast<float, T, castTraitOne>(yOne, x, pnumMask);
                AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitZero>(reversedShareExp0FP32, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)reversedShareExpBF16, pnumMask);
                AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitOne>(reversedShareExp1FP32, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)reversedShareExpBF16, pnumMask);
                AscendC::MicroAPI::Mul(yZero, yZero, reversedShareExp0FP32, maskAll);
                AscendC::MicroAPI::Mul(yOne, yOne, reversedShareExp1FP32, maskAll);
            } else {
                AscendC::MicroAPI::Mul(valueBF16, x,
                    (AscendC::MicroAPI::RegTensor<bfloat16_t>&)reversedShareExpBF16, pnumMask);
                AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitZero>(yZero, valueBF16, maskAll);
                AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitOne>(yOne, valueBF16, maskAll);
            }
            AscendC::MicroAPI::Interleave(yZero, yOne, yZero, yOne);
            AscendC::MicroAPI::Cast<U, float, castTrait32to8>(yZeroFP8, yZero, maskAll);
            AscendC::MicroAPI::Cast<U, float, castTrait32to8>(yOneFP8, yOne, maskAll);
            AscendC::MicroAPI::Pack(yZeroU16, (AscendC::MicroAPI::RegTensor<uint32_t>&)yZeroFP8);
            AscendC::MicroAPI::Pack(outZero, yZeroU16);
            AscendC::MicroAPI::Pack(yOneU16, (AscendC::MicroAPI::RegTensor<uint32_t>&)yOneFP8);
            AscendC::MicroAPI::Pack(outOne, yOneU16);
            auto addr0 = yAddr + i * dataLenSingleLoop;
            AscendC::MicroAPI::DataCopyUnAlign(addr0, outZero, u1, loopNum0);
            AscendC::MicroAPI::DataCopyUnAlignPost(addr0, u1, 0);
            auto addr1 = yAddr + i * dataLenSingleLoop + loopNum0;
            AscendC::MicroAPI::DataCopyUnAlign(addr1, outOne, u1, loopNum1);
            AscendC::MicroAPI::DataCopyUnAlignPost(addr1, u1, 0);
        }
        this->template LoadData<toBf16RoundMode, roundMode, true>(xAddr, (regLoop - 1) * dataLenSingleLoop, x,
            tailPnumMask);
        if constexpr (IsSame<T, half>::value) {
            AscendC::MicroAPI::Cast<float, T, castTraitZero>(yZero, x, tailPnumMask);
            AscendC::MicroAPI::Cast<float, T, castTraitOne>(yOne, x, tailPnumMask);
            AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitZero>(reversedShareExp0FP32, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)reversedShareExpBF16, tailPnumMask);
            AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitOne>(reversedShareExp1FP32, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)reversedShareExpBF16, tailPnumMask);
            AscendC::MicroAPI::Mul(yZero, yZero, reversedShareExp0FP32, maskAll);
            AscendC::MicroAPI::Mul(yOne, yOne, reversedShareExp1FP32, maskAll);
        } else {
            AscendC::MicroAPI::Mul(valueBF16, x,
                (AscendC::MicroAPI::RegTensor<bfloat16_t>&)reversedShareExpBF16, tailPnumMask);
            AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitZero>(yZero, valueBF16, maskAll);
            AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitOne>(yOne, valueBF16, maskAll);
        }
        AscendC::MicroAPI::Interleave(yZero, yOne, yZero, yOne);
        AscendC::MicroAPI::Cast<U, float, castTrait32to8>(yZeroFP8, yZero, maskAll);
        AscendC::MicroAPI::Cast<U, float, castTrait32to8>(yOneFP8, yOne, maskAll);
        AscendC::MicroAPI::Pack(yZeroU16, (AscendC::MicroAPI::RegTensor<uint32_t>&)yZeroFP8);
        AscendC::MicroAPI::Pack(outZero, yZeroU16);
        AscendC::MicroAPI::Pack(yOneU16, (AscendC::MicroAPI::RegTensor<uint32_t>&)yOneFP8);
        AscendC::MicroAPI::Pack(outOne, yOneU16);
        auto addr0 = yAddr + (regLoop - 1) * dataLenSingleLoop;
        AscendC::MicroAPI::DataCopyUnAlign(addr0, outZero, u1, tailLoopNum0);
        AscendC::MicroAPI::DataCopyUnAlignPost(addr0, u1, 0);
        auto addr1 = yAddr + (regLoop - 1) * dataLenSingleLoop + tailLoopNum0;
        AscendC::MicroAPI::DataCopyUnAlign(addr1, outOne, u1, tailLoopNum1);
        AscendC::MicroAPI::DataCopyUnAlignPost(addr1, u1, 0);
    }
}

template <typename T, typename U, const bool isTail>
template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
__aicore__ inline void DynamicMxQuantNotTailAxisOptimizeFP8<T, U, isTail>::ComputeCuBLAS(
    int64_t dataLen, int64_t blockCount, __ubuf__ T* xAddr, __ubuf__ uint8_t* mxScaleAddr, __ubuf__ uint8_t* yAddr)
{
    constexpr uint32_t vfLen = Ops::Base::GetVRegSize() / sizeof(T); // 寄存器单次处理能处理的长度
    uint16_t rowsSingleLoop =
        static_cast<uint16_t>(min(blockCount, static_cast<int64_t>(vfLen) / dataLen)); // 单次处理能处理的行数
    uint16_t dataLenSingleLoop = rowsSingleLoop * static_cast<uint16_t>(dataLen);      // 单次处理长度
    uint16_t regLoop = Ceil(static_cast<uint16_t>(blockCount), rowsSingleLoop);        // 循环数
    uint16_t rowsTailLoop = static_cast<uint16_t>(blockCount) % rowsSingleLoop;        // 尾循环处理的行数
    if (rowsTailLoop == 0) {
        rowsTailLoop = rowsSingleLoop;
    }
    uint16_t dataLenTailLoop = rowsTailLoop * static_cast<uint16_t>(dataLen); // 尾循环处理的长度
    uint16_t loopSize =
        static_cast<uint16_t>(DIGIT_SIXTY_THREE - AscendC::ScalarCountLeadingZero(static_cast<uint64_t>(rowsSingleLoop))); // 求最大指数行的二分次数
    uint16_t rows = 1 << loopSize; // 最接近rowsSingleLoop的2次方数
    uint16_t expOffset = rows * static_cast<uint16_t>(dataLen);
    uint32_t invDtypeMax = 0;
    if constexpr (IsSame<U, fp8_e4m3fn_t>::value) {
        invDtypeMax = 0x3b124925;
    } else if constexpr (IsSame<U, fp8_e5m2_t>::value) {
        invDtypeMax = 0x37924925;
    }

    LocalTensor<uint16_t> maxExpTensor = maxExpBuf_.Get<uint16_t>();
    auto maxExpAddr = (__ubuf__ uint16_t*)maxExpTensor.GetPhyAddr();
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<T> x;
        AscendC::MicroAPI::RegTensor<bfloat16_t> xBF16;

        AscendC::MicroAPI::RegTensor<uint32_t> absMaskFP32;
        AscendC::MicroAPI::RegTensor<uint32_t> maxFP32;
        AscendC::MicroAPI::RegTensor<uint32_t> invMaxFP32;
        AscendC::MicroAPI::RegTensor<uint32_t> zeroFP32;
        // 指数位
        AscendC::MicroAPI::RegTensor<uint32_t> expFP32;
        // 尾数位
        AscendC::MicroAPI::RegTensor<uint32_t> manFP32;
        AscendC::MicroAPI::RegTensor<uint32_t> scaleBias;
        AscendC::MicroAPI::RegTensor<uint32_t> extractExpFP32;
        AscendC::MicroAPI::RegTensor<uint16_t> tmpU16;
        AscendC::MicroAPI::MaskReg p0;
        AscendC::MicroAPI::MaskReg p1;
        AscendC::MicroAPI::MaskReg zeroMask;
        AscendC::MicroAPI::MaskReg infMask;

        AscendC::MicroAPI::RegTensor<uint16_t> expU16;
        AscendC::MicroAPI::RegTensor<uint16_t> expMaxU16;
        AscendC::MicroAPI::RegTensor<uint16_t> reversedShareExpBF16;
        AscendC::MicroAPI::RegTensor<float> reversedShareExp0FP32;
        AscendC::MicroAPI::RegTensor<float> reversedShareExp1FP32;
        AscendC::MicroAPI::RegTensor<uint32_t> nanU32;
        AscendC::MicroAPI::RegTensor<uint8_t> outZero;
        AscendC::MicroAPI::RegTensor<float> yZero;
        AscendC::MicroAPI::RegTensor<float> yOne;
        AscendC::MicroAPI::RegTensor<U> yZeroFP8;
        AscendC::MicroAPI::RegTensor<U> yOneFP8;
        AscendC::MicroAPI::UnalignReg u0;
        AscendC::MicroAPI::UnalignReg u1;

        static constexpr AscendC::MicroAPI::CastTrait castTraitZero = {
            AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
        static constexpr AscendC::MicroAPI::CastTrait castTraitOne = {
            AscendC::MicroAPI::RegLayout::ONE, AscendC::MicroAPI::SatMode::UNKNOWN,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
        static constexpr AscendC::MicroAPI::CastTrait castTrait32to8 = {
            AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::SAT,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
        static constexpr AscendC::MicroAPI::CastTrait castTraitHalf2Bf16 = {
            IsSame<T, half>::value ? AscendC::MicroAPI::RegLayout::UNKNOWN : AscendC::MicroAPI::RegLayout::ZERO,
            IsSame<T, half>::value ? AscendC::MicroAPI::SatMode::UNKNOWN : AscendC::MicroAPI::SatMode::NO_SAT,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_TRUNC};
        static constexpr AscendC::MicroAPI::CastTrait castTraitFp32ToBf16 = {
            AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::NO_SAT,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, toBf16RoundMode};
        AscendC::MicroAPI::Duplicate(nanU32, FP32_NAN_CUSTOM);
        AscendC::MicroAPI::Duplicate(tmpU16, BF16_MAX);
        AscendC::MicroAPI::Duplicate(absMaskFP32, FP32_MAX_EXP);
        AscendC::MicroAPI::Duplicate(invMaxFP32, invDtypeMax);
        AscendC::MicroAPI::Duplicate(zeroFP32, 0);
        AscendC::MicroAPI::Duplicate(manFP32, FP32_MAN_MASK);
        AscendC::MicroAPI::Duplicate(scaleBias, FP32_EXP_BIAS);

        uint32_t pnum = dataLenSingleLoop;
        uint32_t tailPnum = dataLenTailLoop;
        AscendC::MicroAPI::MaskReg pnumMask = AscendC::MicroAPI::UpdateMask<uint16_t>(pnum);
        AscendC::MicroAPI::MaskReg tailPnumMask = AscendC::MicroAPI::UpdateMask<uint16_t>(tailPnum);
        AscendC::MicroAPI::Duplicate(expMaxU16, 0);
        for (uint16_t i = 0; i < static_cast<uint16_t>(regLoop - 1); i++) {
            // if constexpr (IsSame<T, float>::value) {
            //     AscendC::MicroAPI::DataCopyUnAlignPre(u0, bf16Addr + i * dataLenSingleLoop);
            //     AscendC::MicroAPI::DataCopyUnAlign(xBF16, u0, bf16Addr + i * dataLenSingleLoop);
            //     AscendC::MicroAPI::And(
            //         expU16, (AscendC::MicroAPI::RegTensor<uint16_t>&)xBF16, tmpU16, pnumMask);
            // } else {
                this->template LoadData<RoundMode::UNKNOWN, roundMode>(xAddr, i * dataLenSingleLoop, x, pnumMask);
                AscendC::MicroAPI::And(
                    expU16, (AscendC::MicroAPI::RegTensor<uint16_t>&)x, tmpU16, pnumMask);
            // }
            AscendC::MicroAPI::Max(expMaxU16, expMaxU16, expU16, pnumMask);
        }
        // if constexpr (IsSame<T, float>::value) {
        //     AscendC::MicroAPI::DataCopyUnAlignPre(u0, bf16Addr + (regLoop - 1) * dataLenSingleLoop);
        //     AscendC::MicroAPI::DataCopyUnAlign(xBF16, u0, bf16Addr + (regLoop - 1) * dataLenSingleLoop);
        //     AscendC::MicroAPI::And(
        //         expU16, (AscendC::MicroAPI::RegTensor<uint16_t>&)xBF16, tmpU16, tailPnumMask);
        // } else {
            this->template LoadData<RoundMode::UNKNOWN, roundMode>(
                xAddr, (regLoop - 1) * dataLenSingleLoop, x, tailPnumMask);
            AscendC::MicroAPI::And(
                expU16, (AscendC::MicroAPI::RegTensor<uint16_t>&)x, tmpU16, tailPnumMask);
        // }
        AscendC::MicroAPI::Max(expU16, expMaxU16, expU16, tailPnumMask);
        AscendC::MicroAPI::Copy<uint16_t, AscendC::MicroAPI::MaskMergeMode::MERGING>(
            expMaxU16, expU16, tailPnumMask);

        // 二分法求rowsSingleLoop行中的最大行
        AscendC::MicroAPI::DataCopy(maxExpAddr, expMaxU16, pnumMask);
        AscendC::MicroAPI::LocalMemBar<AscendC::MicroAPI::MemType::VEC_STORE, AscendC::MicroAPI::MemType::VEC_LOAD>();
        uint32_t maskNum = dataLenSingleLoop - expOffset;
        AscendC::MicroAPI::MaskReg mask = AscendC::MicroAPI::UpdateMask<uint16_t>(maskNum);
        AscendC::MicroAPI::DataCopyUnAlignPre(u0, maxExpAddr + expOffset);
        AscendC::MicroAPI::DataCopyUnAlign(expU16, u0, maxExpAddr + expOffset);
        AscendC::MicroAPI::Max(expU16, expMaxU16, expU16, mask);
        AscendC::MicroAPI::Copy<uint16_t, AscendC::MicroAPI::MaskMergeMode::MERGING>(
            expMaxU16, expU16, mask);
        for (uint16_t i = 0; i < loopSize; i++) {
            AscendC::MicroAPI::DataCopy(maxExpAddr, expMaxU16, pnumMask);
            AscendC::MicroAPI::LocalMemBar<
                AscendC::MicroAPI::MemType::VEC_STORE, AscendC::MicroAPI::MemType::VEC_LOAD>();
            expOffset /= DIGIT_TWO;
            maskNum = expOffset;
            mask = AscendC::MicroAPI::UpdateMask<uint16_t>(maskNum);
            AscendC::MicroAPI::DataCopyUnAlignPre(u0, maxExpAddr + expOffset);
            AscendC::MicroAPI::DataCopyUnAlign(expU16, u0, maxExpAddr + expOffset);
            AscendC::MicroAPI::Max(expMaxU16, expMaxU16, expU16, mask);
        }
        maskNum = static_cast<uint32_t>(dataLen);
        mask = AscendC::MicroAPI::CreateMask<uint32_t>();
        maskNum = static_cast<uint32_t>(dataLen);
        // 求scale
        AscendC::MicroAPI::Interleave(expMaxU16, tmpU16, expMaxU16, tmpU16);
        AscendC::MicroAPI::Cast<float, T, castTraitZero>(
            (AscendC::MicroAPI::RegTensor<float>&)maxFP32, (AscendC::MicroAPI::RegTensor<T>&)expMaxU16,
            mask);

        AscendC::MicroAPI::Compare<uint32_t, CMPMODE::LT>(infMask, maxFP32, absMaskFP32, mask);
        AscendC::MicroAPI::Compare<uint32_t, CMPMODE::NE>(zeroMask, maxFP32, zeroFP32, mask);

        AscendC::MicroAPI::Mul(
            (AscendC::MicroAPI::RegTensor<float>&)maxFP32,
            (AscendC::MicroAPI::RegTensor<float>&)maxFP32,
            (AscendC::MicroAPI::RegTensor<float>&)invMaxFP32, mask);
        AscendC::MicroAPI::Duplicate(invMaxFP32, FP8_DEFAULT_MAX_EXP);
        // 右移获取指数位
        AscendC::MicroAPI::ShiftRights(expFP32, maxFP32, FP32_SHR_NUM, mask);
        // And获取尾数位
        AscendC::MicroAPI::And(manFP32, maxFP32, manFP32, mask);

        AscendC::MicroAPI::CompareScalar<uint32_t, CMPMODE::GT>(p0, expFP32, FP32_NUMBER_ZERO, mask);
        AscendC::MicroAPI::CompareScalar<uint32_t, CMPMODE::LT>(p0, expFP32, FP32_NUMBER_254, p0);
        AscendC::MicroAPI::CompareScalar<uint32_t, CMPMODE::GT>(p0, manFP32, FP32_NUMBER_ZERO, p0);

        AscendC::MicroAPI::CompareScalar<uint32_t, CMPMODE::EQ>(p1, expFP32, FP32_NUMBER_ZERO, mask);
        AscendC::MicroAPI::CompareScalar<uint32_t, CMPMODE::GT>(p1, manFP32, FP32_NUMBER_HALF, p1);

        AscendC::MicroAPI::MaskOr(p0, p0, p1, mask);
        AscendC::MicroAPI::Adds(extractExpFP32, expFP32, 1, mask);
        // 根据情况选择指数位是否加一
        AscendC::MicroAPI::Select<uint32_t>(extractExpFP32, extractExpFP32, expFP32, p0);

        AscendC::MicroAPI::Select<uint32_t>(extractExpFP32, extractExpFP32, invMaxFP32, infMask);
        AscendC::MicroAPI::Select<uint32_t>(extractExpFP32, extractExpFP32, zeroFP32, zeroMask);
        AscendC::MicroAPI::Pack(tmpU16, extractExpFP32);
        AscendC::MicroAPI::Pack(outZero, tmpU16);
        // 搬出mxScale
        AscendC::MicroAPI::DataCopyUnAlign(mxScaleAddr, outZero, u1, dataLen);
        AscendC::MicroAPI::DataCopyUnAlignPost(mxScaleAddr, u1, 0);

        // 求1/scale
        AscendC::MicroAPI::ShiftLefts(extractExpFP32, extractExpFP32, FP32_SHR_NUM, mask);
        AscendC::MicroAPI::Sub(extractExpFP32, scaleBias, extractExpFP32, mask);
        AscendC::MicroAPI::Select<uint32_t>(extractExpFP32, extractExpFP32, nanU32, infMask);
        AscendC::MicroAPI::Select<uint32_t>(extractExpFP32, extractExpFP32, zeroFP32, zeroMask);

        AscendC::MicroAPI::Cast<bfloat16_t, float, castTraitFp32ToBf16>(
            (AscendC::MicroAPI::RegTensor<bfloat16_t>&)reversedShareExpBF16,
            (AscendC::MicroAPI::RegTensor<float>&)extractExpFP32, mask);
        AscendC::MicroAPI::DeInterleave(
            reversedShareExpBF16, tmpU16, reversedShareExpBF16, tmpU16);
        auto scaleAddr = maxExpAddr;
        for (uint16_t i = 0; i < rowsSingleLoop; i++) {
            AscendC::MicroAPI::DataCopyUnAlign(scaleAddr, reversedShareExpBF16, u1, dataLen);
            AscendC::MicroAPI::DataCopyUnAlignPost(scaleAddr, u1, 0);
        }
        AscendC::MicroAPI::LocalMemBar<AscendC::MicroAPI::MemType::VEC_STORE, AscendC::MicroAPI::MemType::VEC_LOAD>();
        AscendC::MicroAPI::DataCopy(reversedShareExpBF16, maxExpAddr);
        mask = AscendC::MicroAPI::CreateMask<uint16_t, AscendC::MicroAPI::MaskPattern::ALL>();
        if constexpr (IsSame<T, half>::value) {
            AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitZero>(
                reversedShareExp0FP32, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)reversedShareExpBF16,
                pnumMask);
            AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitOne>(
                reversedShareExp1FP32, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)reversedShareExpBF16,
                pnumMask);
        }
        // 求data value
        for (uint16_t i = 0; i <= static_cast<uint16_t>(regLoop - 1); i++) {
            this->template LoadData<RoundMode::UNKNOWN, roundMode, true>(
                xAddr, i * dataLenSingleLoop, x, pnumMask);
            if constexpr (IsSame<T, half>::value) {
                AscendC::MicroAPI::Cast<float, T, castTraitZero>(yZero, x, pnumMask);
                AscendC::MicroAPI::Cast<float, T, castTraitOne>(yOne, x, pnumMask);
                AscendC::MicroAPI::Mul(yZero, yZero, reversedShareExp0FP32, mask);
                AscendC::MicroAPI::Mul(yOne, yOne, reversedShareExp1FP32, mask);
            } else {
                AscendC::MicroAPI::Mul(
                    xBF16, x, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)reversedShareExpBF16,
                    pnumMask);
                AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitZero>(yZero, xBF16, mask);
                AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitOne>(yOne, xBF16, mask);
            }
            AscendC::MicroAPI::Cast<U, float, castTrait32to8>(yZeroFP8, yZero, mask);
            AscendC::MicroAPI::Cast<U, float, castTrait32to8>(yOneFP8, yOne, mask);
            // 寄存器复用
            AscendC::MicroAPI::Pack(tmpU16, (AscendC::MicroAPI::RegTensor<uint32_t>&)yZeroFP8);
            AscendC::MicroAPI::Pack(expU16, (AscendC::MicroAPI::RegTensor<uint32_t>&)yOneFP8);
            AscendC::MicroAPI::Interleave(tmpU16, expU16, tmpU16, expU16);
            AscendC::MicroAPI::Pack(outZero, tmpU16);
            auto addr0 = yAddr + i * dataLenSingleLoop;
            AscendC::MicroAPI::DataCopyUnAlign(addr0, outZero, u1, dataLenSingleLoop);
            AscendC::MicroAPI::DataCopyUnAlignPost(addr0, u1, 0);
        }
    }
}


template <typename T, typename U, const bool isTail>
template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
__aicore__ inline void DynamicMxQuantNotTailAxisOptimizeFP8<T, U, isTail>::ComputeOCPBf16(
    int64_t dataLen, int64_t blockCount, __ubuf__ bfloat16_t* xAddr, __ubuf__ uint8_t* mxScaleAddr, __ubuf__ uint8_t* yAddr)
{
    constexpr uint32_t vfLen = Ops::Base::GetVRegSize() / sizeof(bfloat16_t);     // 寄存器单次处理能处理的长度
    constexpr uint32_t vfNum = Ops::Base::GetVRegSize() / sizeof(float); // cast到FP32后单个寄存器中的元素个数
    uint16_t rowsSingleLoop =
        static_cast<uint16_t>(min(blockCount, static_cast<int64_t>(vfLen) / dataLen)); // 单次处理能处理的行数
    uint16_t dataLenSingleLoop = rowsSingleLoop * static_cast<uint16_t>(dataLen);      // 单次处理长度
    uint16_t regLoop = Ceil(static_cast<uint16_t>(blockCount), rowsSingleLoop);        // 循环数
    uint16_t rowsTailLoop = static_cast<uint16_t>(blockCount) % rowsSingleLoop;        // 尾循环处理的行数
    uint32_t loopNum0 = dataLenSingleLoop <= vfNum ? dataLenSingleLoop : vfNum;
    uint32_t loopNum1 = dataLenSingleLoop <= vfNum ? 0 : (dataLenSingleLoop - vfNum);
    if (rowsTailLoop == 0) {
        rowsTailLoop = rowsSingleLoop;
    }
    uint16_t dataLenTailLoop = rowsTailLoop * static_cast<uint16_t>(dataLen); // 尾循环处理的长度
    uint32_t tailLoopNum0 = dataLenTailLoop <= vfNum ? dataLenTailLoop : vfNum;
    uint32_t tailLoopNum1 = dataLenTailLoop <= vfNum ? 0 : (dataLenTailLoop - vfNum);
    uint16_t loopSize =
        static_cast<uint16_t>(DIGIT_SIXTY_THREE - AscendC::ScalarCountLeadingZero(static_cast<uint64_t>(rowsSingleLoop))); // 求最大指数行的二分次数
    uint16_t rows = 1 << loopSize; // 最接近rowsSingleLoop的2次方数
    uint16_t expOffset = rows * static_cast<uint16_t>(dataLen);
    uint16_t fp8Bf16MaxExp = 0;
    if constexpr (IsSame<U, fp8_e4m3fn_t>::value) {
        fp8Bf16MaxExp = FP8_E4M3_MAX_EXP;
    } else if constexpr (IsSame<U, fp8_e5m2_t>::value) {
        fp8Bf16MaxExp = FP8_E5M2_MAX_EXP;
    }

    LocalTensor<uint16_t> maxExpTensor = maxExpBuf_.Get<uint16_t>();
    auto maxExpAddr = (__ubuf__ uint16_t*)maxExpTensor.GetPhyAddr();
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<bfloat16_t> x;
        AscendC::MicroAPI::RegTensor<bfloat16_t> xBF16;
        AscendC::MicroAPI::RegTensor<uint16_t> expU16;
        AscendC::MicroAPI::RegTensor<uint16_t> expMaxU16;
        AscendC::MicroAPI::RegTensor<uint16_t> maxEleU16;
        AscendC::MicroAPI::RegTensor<uint16_t> fp8NanU16;
        AscendC::MicroAPI::RegTensor<uint16_t> fp8MaxExpU16;
        AscendC::MicroAPI::RegTensor<uint16_t> shareExpU16;
        AscendC::MicroAPI::RegTensor<uint16_t> mxScaleBF16;
        AscendC::MicroAPI::RegTensor<uint8_t> mxScale;
        AscendC::MicroAPI::RegTensor<uint16_t> specialExpU16;
        AscendC::MicroAPI::RegTensor<uint16_t> reversedShareExpBF16;
        AscendC::MicroAPI::RegTensor<float> reversedShareExp0FP32;
        AscendC::MicroAPI::RegTensor<float> reversedShareExp1FP32;
        AscendC::MicroAPI::RegTensor<uint16_t> biasU16;
        AscendC::MicroAPI::RegTensor<uint16_t> zeroU16;
        AscendC::MicroAPI::RegTensor<uint16_t> nanU16;
        AscendC::MicroAPI::RegTensor<uint8_t> outZero;
        AscendC::MicroAPI::RegTensor<uint8_t> outOne;
        AscendC::MicroAPI::RegTensor<uint16_t> yZeroU16;
        AscendC::MicroAPI::RegTensor<uint16_t> yOneU16;
        AscendC::MicroAPI::RegTensor<float> yZero;
        AscendC::MicroAPI::RegTensor<float> yOne;
        AscendC::MicroAPI::RegTensor<U> yZeroFP8;
        AscendC::MicroAPI::RegTensor<U> yOneFP8;
        AscendC::MicroAPI::RegTensor<bfloat16_t> valueBF16;
        AscendC::MicroAPI::RegTensor<uint16_t> invalidMaskFp16;
        AscendC::MicroAPI::RegTensor<uint16_t> xSelectU16;
        AscendC::MicroAPI::UnalignReg u0;
        AscendC::MicroAPI::UnalignReg u1;
        AscendC::MicroAPI::MaskReg zeroMask;
        AscendC::MicroAPI::MaskReg infMask;
        AscendC::MicroAPI::MaskReg invalidDataMask;
        AscendC::MicroAPI::MaskReg specialDataMask;
        AscendC::MicroAPI::MaskReg maskAll = AscendC::MicroAPI::CreateMask<uint16_t, AscendC::MicroAPI::MaskPattern::ALL>();
        static constexpr AscendC::MicroAPI::CastTrait castTraitZero = {
            AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
        static constexpr AscendC::MicroAPI::CastTrait castTraitOne = {
            AscendC::MicroAPI::RegLayout::ONE, AscendC::MicroAPI::SatMode::UNKNOWN,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
        static constexpr AscendC::MicroAPI::CastTrait castTrait32to8 = {
            AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::SAT,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
        static constexpr AscendC::MicroAPI::CastTrait castTraitHalf2Bf16 = {
            IsSame<bfloat16_t, half>::value ? AscendC::MicroAPI::RegLayout::UNKNOWN : AscendC::MicroAPI::RegLayout::ZERO,
            IsSame<bfloat16_t, half>::value ? AscendC::MicroAPI::SatMode::UNKNOWN : AscendC::MicroAPI::SatMode::NO_SAT,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_TRUNC}; 
        AscendC::MicroAPI::Duplicate(fp8MaxExpU16, fp8Bf16MaxExp);
        AscendC::MicroAPI::Duplicate(maxEleU16, BF16_MAX_EXP);
        AscendC::MicroAPI::Duplicate(nanU16, BF16_NAN_CUSTOM);
        AscendC::MicroAPI::Duplicate(fp8NanU16, FP8_DEFAULT_MAX_EXP);
        AscendC::MicroAPI::Duplicate(biasU16, BF16_EXP_BIAS);
        AscendC::MicroAPI::Duplicate(zeroU16, 0);
        AscendC::MicroAPI::Duplicate(specialExpU16, BF16_SPECIAL_EXP_THRESHOLD);
        AscendC::MicroAPI::Duplicate(invalidMaskFp16, FP16_INVALID);

        uint32_t pnum = dataLenSingleLoop;
        uint32_t tailPnum = dataLenTailLoop;
        AscendC::MicroAPI::MaskReg pnumMask = AscendC::MicroAPI::UpdateMask<uint16_t>(pnum);
        AscendC::MicroAPI::MaskReg tailPnumMask = AscendC::MicroAPI::UpdateMask<uint16_t>(tailPnum);
        AscendC::MicroAPI::Duplicate(expMaxU16, 0);
        for (uint16_t i = 0; i < static_cast<uint16_t>(regLoop - 1); i++) {
            this->template LoadDataBf16<RoundMode::CAST_TRUNC, roundMode>(xAddr, i * dataLenSingleLoop, x,
                pnumMask);
            if constexpr (IsSame<bfloat16_t, half>::value) {
                AscendC::MicroAPI::And(
                    xSelectU16, (AscendC::MicroAPI::RegTensor<uint16_t>&)x, invalidMaskFp16, pnumMask);
                AscendC::MicroAPI::Compare<uint16_t, CMPMODE::NE>(
                    invalidDataMask, xSelectU16, invalidMaskFp16, pnumMask);
                AscendC::MicroAPI::Cast<bfloat16_t, bfloat16_t, castTraitHalf2Bf16>(xBF16, x, pnumMask);
                AscendC::MicroAPI::And(expU16, (AscendC::MicroAPI::RegTensor<uint16_t>&)xBF16,
                maxEleU16, pnumMask);
                AscendC::MicroAPI::Select<uint16_t>(expU16, expU16, maxEleU16, invalidDataMask);
            // } else if constexpr (IsSame<bfloat16_t, float>::value) {
            //     AscendC::MicroAPI::DataCopyUnAlignPre(u0, bf16Addr + i * dataLenSingleLoop);
            //     AscendC::MicroAPI::DataCopyUnAlign(xBF16, u0, bf16Addr + i * dataLenSingleLoop);
            //     AscendC::MicroAPI::And(expU16, (AscendC::MicroAPI::RegTensor<uint16_t>&)xBF16,
            //     maxEleU16, pnumMask);
            } else {
                AscendC::MicroAPI::And(expU16, (AscendC::MicroAPI::RegTensor<uint16_t>&)x,
                maxEleU16, pnumMask);
            }
            AscendC::MicroAPI::Max(expMaxU16, expMaxU16, expU16, pnumMask);
        }
        this->template LoadDataBf16<RoundMode::CAST_TRUNC, roundMode>(xAddr, (regLoop - 1) * dataLenSingleLoop, x,
            tailPnumMask);
        if constexpr (IsSame<bfloat16_t, half>::value) {
            AscendC::MicroAPI::And(
                    xSelectU16, (AscendC::MicroAPI::RegTensor<uint16_t>&)x, invalidMaskFp16, tailPnumMask);
            AscendC::MicroAPI::Compare<uint16_t, CMPMODE::NE>(
                    invalidDataMask, xSelectU16, invalidMaskFp16, tailPnumMask);
            AscendC::MicroAPI::Cast<bfloat16_t, bfloat16_t, castTraitHalf2Bf16>(xBF16, x, tailPnumMask);
            AscendC::MicroAPI::And(expU16, (AscendC::MicroAPI::RegTensor<uint16_t>&)xBF16,
            maxEleU16, tailPnumMask);
            AscendC::MicroAPI::Select<uint16_t>(expU16, expU16, maxEleU16, invalidDataMask);
        // } else if constexpr (IsSame<bfloat16_t, float>::value) {
        //     AscendC::MicroAPI::DataCopyUnAlignPre(u0, bf16Addr + (regLoop - 1) * dataLenSingleLoop);
        //     AscendC::MicroAPI::DataCopyUnAlign(xBF16, u0, bf16Addr + (regLoop - 1) * dataLenSingleLoop);
        //     AscendC::MicroAPI::And(expU16, (AscendC::MicroAPI::RegTensor<uint16_t>&)xBF16,
        //     maxEleU16, tailPnumMask);
        } else {
            AscendC::MicroAPI::And(expU16, (AscendC::MicroAPI::RegTensor<uint16_t>&)x,
            maxEleU16, tailPnumMask);
        }
        AscendC::MicroAPI::Max(expU16, expMaxU16, expU16, tailPnumMask);
        AscendC::MicroAPI::Copy<uint16_t, AscendC::MicroAPI::MaskMergeMode::MERGING>(expMaxU16, expU16,
            tailPnumMask);
        // 二分法求rowsSingleLoop行中的最大行
        AscendC::MicroAPI::DataCopy(maxExpAddr, expMaxU16, pnumMask);
        AscendC::MicroAPI::LocalMemBar<AscendC::MicroAPI::MemType::VEC_STORE, AscendC::MicroAPI::MemType::VEC_LOAD>();
        uint32_t maskNum = dataLenSingleLoop - expOffset;
        AscendC::MicroAPI::MaskReg mask = AscendC::MicroAPI::UpdateMask<uint16_t>(maskNum);
        AscendC::MicroAPI::DataCopyUnAlignPre(u0, maxExpAddr);
        AscendC::MicroAPI::DataCopyUnAlign(expMaxU16, u0, maxExpAddr);
        AscendC::MicroAPI::DataCopyUnAlignPre(u0, maxExpAddr + expOffset);
        AscendC::MicroAPI::DataCopyUnAlign(expU16, u0, maxExpAddr + expOffset);
        AscendC::MicroAPI::Max(expU16, expMaxU16, expU16, mask);
        AscendC::MicroAPI::Copy<uint16_t, AscendC::MicroAPI::MaskMergeMode::MERGING>(expMaxU16, expU16,
            mask);
        for (uint16_t i = 0; i < loopSize; i++) {
            AscendC::MicroAPI::DataCopy(maxExpAddr, expMaxU16, pnumMask);
            AscendC::MicroAPI::LocalMemBar<AscendC::MicroAPI::MemType::VEC_STORE, AscendC::MicroAPI::MemType::VEC_LOAD>();
            expOffset /= DIGIT_TWO;
            maskNum = expOffset;
            mask = AscendC::MicroAPI::UpdateMask<uint16_t>(maskNum);
            AscendC::MicroAPI::DataCopyUnAlignPre(u0, maxExpAddr);
            AscendC::MicroAPI::DataCopyUnAlign(expMaxU16, u0, maxExpAddr);
            AscendC::MicroAPI::DataCopyUnAlignPre(u0, maxExpAddr + expOffset);
            AscendC::MicroAPI::DataCopyUnAlign(expU16, u0, maxExpAddr + expOffset);
            AscendC::MicroAPI::Max(expMaxU16, expMaxU16, expU16, mask);
        }
        maskNum = static_cast<uint32_t>(dataLen);
        mask = AscendC::MicroAPI::UpdateMask<uint16_t>(maskNum);
        AscendC::MicroAPI::Compare<uint16_t, CMPMODE::NE>(infMask, expMaxU16, maxEleU16, mask);
        AscendC::MicroAPI::Compare<uint16_t, CMPMODE::LT>(invalidDataMask, expMaxU16, fp8MaxExpU16,
            mask);
        AscendC::MicroAPI::Select<uint16_t>(expMaxU16, fp8MaxExpU16, expMaxU16, invalidDataMask);
        AscendC::MicroAPI::Sub(expMaxU16, expMaxU16, fp8MaxExpU16, mask);
        AscendC::MicroAPI::ShiftRights(mxScaleBF16, expMaxU16, BF16_SHR_NUM, mask);
        AscendC::MicroAPI::Select<uint16_t>(mxScaleBF16, mxScaleBF16, fp8NanU16, infMask);
        AscendC::MicroAPI::Pack(mxScale, mxScaleBF16);
        AscendC::MicroAPI::DataCopyUnAlign(mxScaleAddr, mxScale, u1, dataLen);
        AscendC::MicroAPI::DataCopyUnAlignPost(mxScaleAddr, u1, 0);

        // 求1/scale
        AscendC::MicroAPI::Compare<uint16_t, CMPMODE::NE>(zeroMask, expMaxU16, zeroU16, mask);
        AscendC::MicroAPI::Compare<uint16_t, CMPMODE::EQ>(specialDataMask, expMaxU16, biasU16, mask);
        AscendC::MicroAPI::Sub(reversedShareExpBF16, biasU16, expMaxU16, mask);
        AscendC::MicroAPI::Select<uint16_t>(reversedShareExpBF16, reversedShareExpBF16, nanU16,
            infMask);
        AscendC::MicroAPI::Select<uint16_t>(reversedShareExpBF16, reversedShareExpBF16, zeroU16,
            zeroMask);
        AscendC::MicroAPI::Select<uint16_t>(reversedShareExpBF16, specialExpU16, reversedShareExpBF16,
            specialDataMask);

        auto scaleAddr = maxExpAddr;
        for (uint16_t i = 0; i < rowsSingleLoop; i++) {
            AscendC::MicroAPI::DataCopyUnAlign(scaleAddr, reversedShareExpBF16, u1, dataLen);
            AscendC::MicroAPI::DataCopyUnAlignPost(scaleAddr, u1, 0);
        }
        AscendC::MicroAPI::LocalMemBar<AscendC::MicroAPI::MemType::VEC_STORE, AscendC::MicroAPI::MemType::VEC_LOAD>();
        AscendC::MicroAPI::DataCopy(reversedShareExpBF16, maxExpAddr);
        // 求data value
        for (uint16_t i = 0; i < static_cast<uint16_t>(regLoop - 1); i++) {
            this->template LoadDataBf16<toBf16RoundMode, roundMode, true>(xAddr, i * dataLenSingleLoop, x,
                pnumMask);
            if constexpr (IsSame<bfloat16_t, half>::value) {
                AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitZero>(yZero, x, pnumMask);
                AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitOne>(yOne, x, pnumMask);
                AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitZero>(reversedShareExp0FP32, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)reversedShareExpBF16, pnumMask);
                AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitOne>(reversedShareExp1FP32, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)reversedShareExpBF16, pnumMask);
                AscendC::MicroAPI::Mul(yZero, yZero, reversedShareExp0FP32, maskAll);
                AscendC::MicroAPI::Mul(yOne, yOne, reversedShareExp1FP32, maskAll);
            } else {
                AscendC::MicroAPI::Mul(valueBF16, x,
                    (AscendC::MicroAPI::RegTensor<bfloat16_t>&)reversedShareExpBF16, pnumMask);
                AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitZero>(yZero, valueBF16, maskAll);
                AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitOne>(yOne, valueBF16, maskAll);
            }
            AscendC::MicroAPI::Interleave(yZero, yOne, yZero, yOne);
            AscendC::MicroAPI::Cast<U, float, castTrait32to8>(yZeroFP8, yZero, maskAll);
            AscendC::MicroAPI::Cast<U, float, castTrait32to8>(yOneFP8, yOne, maskAll);
            AscendC::MicroAPI::Pack(yZeroU16, (AscendC::MicroAPI::RegTensor<uint32_t>&)yZeroFP8);
            AscendC::MicroAPI::Pack(outZero, yZeroU16);
            AscendC::MicroAPI::Pack(yOneU16, (AscendC::MicroAPI::RegTensor<uint32_t>&)yOneFP8);
            AscendC::MicroAPI::Pack(outOne, yOneU16);
            auto addr0 = yAddr + i * dataLenSingleLoop;
            AscendC::MicroAPI::DataCopyUnAlign(addr0, outZero, u1, loopNum0);
            AscendC::MicroAPI::DataCopyUnAlignPost(addr0, u1, 0);
            auto addr1 = yAddr + i * dataLenSingleLoop + loopNum0;
            AscendC::MicroAPI::DataCopyUnAlign(addr1, outOne, u1, loopNum1);
            AscendC::MicroAPI::DataCopyUnAlignPost(addr1, u1, 0);
        }
        this->template LoadDataBf16<toBf16RoundMode, roundMode, true>(xAddr, (regLoop - 1) * dataLenSingleLoop, x,
            tailPnumMask);
        if constexpr (IsSame<bfloat16_t, half>::value) {
            AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitZero>(yZero, x, tailPnumMask);
            AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitOne>(yOne, x, tailPnumMask);
            AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitZero>(reversedShareExp0FP32, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)reversedShareExpBF16, tailPnumMask);
            AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitOne>(reversedShareExp1FP32, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)reversedShareExpBF16, tailPnumMask);
            AscendC::MicroAPI::Mul(yZero, yZero, reversedShareExp0FP32, maskAll);
            AscendC::MicroAPI::Mul(yOne, yOne, reversedShareExp1FP32, maskAll);
        } else {
            AscendC::MicroAPI::Mul(valueBF16, x,
                (AscendC::MicroAPI::RegTensor<bfloat16_t>&)reversedShareExpBF16, tailPnumMask);
            AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitZero>(yZero, valueBF16, maskAll);
            AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitOne>(yOne, valueBF16, maskAll);
        }
        AscendC::MicroAPI::Interleave(yZero, yOne, yZero, yOne);
        AscendC::MicroAPI::Cast<U, float, castTrait32to8>(yZeroFP8, yZero, maskAll);
        AscendC::MicroAPI::Cast<U, float, castTrait32to8>(yOneFP8, yOne, maskAll);
        AscendC::MicroAPI::Pack(yZeroU16, (AscendC::MicroAPI::RegTensor<uint32_t>&)yZeroFP8);
        AscendC::MicroAPI::Pack(outZero, yZeroU16);
        AscendC::MicroAPI::Pack(yOneU16, (AscendC::MicroAPI::RegTensor<uint32_t>&)yOneFP8);
        AscendC::MicroAPI::Pack(outOne, yOneU16);
        auto addr0 = yAddr + (regLoop - 1) * dataLenSingleLoop;
        AscendC::MicroAPI::DataCopyUnAlign(addr0, outZero, u1, tailLoopNum0);
        AscendC::MicroAPI::DataCopyUnAlignPost(addr0, u1, 0);
        auto addr1 = yAddr + (regLoop - 1) * dataLenSingleLoop + tailLoopNum0;
        AscendC::MicroAPI::DataCopyUnAlign(addr1, outOne, u1, tailLoopNum1);
        AscendC::MicroAPI::DataCopyUnAlignPost(addr1, u1, 0);
    }
}

template <typename T, typename U, const bool isTail>
template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
__aicore__ inline void DynamicMxQuantNotTailAxisOptimizeFP8<T, U, isTail>::ComputeCuBLASBf16(
    int64_t dataLen, int64_t blockCount, __ubuf__ bfloat16_t* xAddr, __ubuf__ uint8_t* mxScaleAddr, __ubuf__ uint8_t* yAddr)
{
    constexpr uint32_t vfLen = Ops::Base::GetVRegSize() / sizeof(bfloat16_t); // 寄存器单次处理能处理的长度
    uint16_t rowsSingleLoop =
        static_cast<uint16_t>(min(blockCount, static_cast<int64_t>(vfLen) / dataLen)); // 单次处理能处理的行数
    uint16_t dataLenSingleLoop = rowsSingleLoop * static_cast<uint16_t>(dataLen);      // 单次处理长度
    uint16_t regLoop = Ceil(static_cast<uint16_t>(blockCount), rowsSingleLoop);        // 循环数
    uint16_t rowsTailLoop = static_cast<uint16_t>(blockCount) % rowsSingleLoop;        // 尾循环处理的行数
    if (rowsTailLoop == 0) {
        rowsTailLoop = rowsSingleLoop;
    }
    uint16_t dataLenTailLoop = rowsTailLoop * static_cast<uint16_t>(dataLen); // 尾循环处理的长度
    uint16_t loopSize =
        static_cast<uint16_t>(DIGIT_SIXTY_THREE - AscendC::ScalarCountLeadingZero(static_cast<uint64_t>(rowsSingleLoop))); // 求最大指数行的二分次数
    uint16_t rows = 1 << loopSize; // 最接近rowsSingleLoop的2次方数
    uint16_t expOffset = rows * static_cast<uint16_t>(dataLen);
    uint32_t invDtypeMax = 0;
    if constexpr (IsSame<U, fp8_e4m3fn_t>::value) {
        invDtypeMax = 0x3b124925;
    } else if constexpr (IsSame<U, fp8_e5m2_t>::value) {
        invDtypeMax = 0x37924925;
    }

    LocalTensor<uint16_t> maxExpTensor = maxExpBuf_.Get<uint16_t>();
    auto maxExpAddr = (__ubuf__ uint16_t*)maxExpTensor.GetPhyAddr();
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<bfloat16_t> x;
        AscendC::MicroAPI::RegTensor<bfloat16_t> xBF16;

        AscendC::MicroAPI::RegTensor<uint32_t> absMaskFP32;
        AscendC::MicroAPI::RegTensor<uint32_t> maxFP32;
        AscendC::MicroAPI::RegTensor<uint32_t> invMaxFP32;
        AscendC::MicroAPI::RegTensor<uint32_t> zeroFP32;
        // 指数位
        AscendC::MicroAPI::RegTensor<uint32_t> expFP32;
        // 尾数位
        AscendC::MicroAPI::RegTensor<uint32_t> manFP32;
        AscendC::MicroAPI::RegTensor<uint32_t> scaleBias;
        AscendC::MicroAPI::RegTensor<uint32_t> extractExpFP32;
        AscendC::MicroAPI::RegTensor<uint16_t> tmpU16;
        AscendC::MicroAPI::MaskReg p0;
        AscendC::MicroAPI::MaskReg p1;
        AscendC::MicroAPI::MaskReg zeroMask;
        AscendC::MicroAPI::MaskReg infMask;

        AscendC::MicroAPI::RegTensor<uint16_t> expU16;
        AscendC::MicroAPI::RegTensor<uint16_t> expMaxU16;
        AscendC::MicroAPI::RegTensor<uint16_t> reversedShareExpBF16;
        AscendC::MicroAPI::RegTensor<float> reversedShareExp0FP32;
        AscendC::MicroAPI::RegTensor<float> reversedShareExp1FP32;
        AscendC::MicroAPI::RegTensor<uint32_t> nanU32;
        AscendC::MicroAPI::RegTensor<uint8_t> outZero;
        AscendC::MicroAPI::RegTensor<float> yZero;
        AscendC::MicroAPI::RegTensor<float> yOne;
        AscendC::MicroAPI::RegTensor<U> yZeroFP8;
        AscendC::MicroAPI::RegTensor<U> yOneFP8;
        AscendC::MicroAPI::UnalignReg u0;
        AscendC::MicroAPI::UnalignReg u1;

        static constexpr AscendC::MicroAPI::CastTrait castTraitZero = {
            AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
        static constexpr AscendC::MicroAPI::CastTrait castTraitOne = {
            AscendC::MicroAPI::RegLayout::ONE, AscendC::MicroAPI::SatMode::UNKNOWN,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
        static constexpr AscendC::MicroAPI::CastTrait castTrait32to8 = {
            AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::SAT,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
        static constexpr AscendC::MicroAPI::CastTrait castTraitHalf2Bf16 = {
            IsSame<bfloat16_t, half>::value ? AscendC::MicroAPI::RegLayout::UNKNOWN : AscendC::MicroAPI::RegLayout::ZERO,
            IsSame<bfloat16_t, half>::value ? AscendC::MicroAPI::SatMode::UNKNOWN : AscendC::MicroAPI::SatMode::NO_SAT,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_TRUNC};
        static constexpr AscendC::MicroAPI::CastTrait castTraitFp32ToBf16 = {
            AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::NO_SAT,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, toBf16RoundMode};
        AscendC::MicroAPI::Duplicate(nanU32, FP32_NAN_CUSTOM);
        AscendC::MicroAPI::Duplicate(tmpU16, BF16_MAX);
        AscendC::MicroAPI::Duplicate(absMaskFP32, FP32_MAX_EXP);
        AscendC::MicroAPI::Duplicate(invMaxFP32, invDtypeMax);
        AscendC::MicroAPI::Duplicate(zeroFP32, 0);
        AscendC::MicroAPI::Duplicate(manFP32, FP32_MAN_MASK);
        AscendC::MicroAPI::Duplicate(scaleBias, FP32_EXP_BIAS);

        uint32_t pnum = dataLenSingleLoop;
        uint32_t tailPnum = dataLenTailLoop;
        AscendC::MicroAPI::MaskReg pnumMask = AscendC::MicroAPI::UpdateMask<uint16_t>(pnum);
        AscendC::MicroAPI::MaskReg tailPnumMask = AscendC::MicroAPI::UpdateMask<uint16_t>(tailPnum);
        AscendC::MicroAPI::Duplicate(expMaxU16, 0);
        for (uint16_t i = 0; i < static_cast<uint16_t>(regLoop - 1); i++) {
            // if constexpr (IsSame<bfloat16_t, float>::value) {
            //     AscendC::MicroAPI::DataCopyUnAlignPre(u0, bf16Addr + i * dataLenSingleLoop);
            //     AscendC::MicroAPI::DataCopyUnAlign(xBF16, u0, bf16Addr + i * dataLenSingleLoop);
            //     AscendC::MicroAPI::And(
            //         expU16, (AscendC::MicroAPI::RegTensor<uint16_t>&)xBF16, tmpU16, pnumMask);
            // } else {
                this->template LoadDataBf16<RoundMode::UNKNOWN, roundMode>(xAddr, i * dataLenSingleLoop, x, pnumMask);
                AscendC::MicroAPI::And(
                    expU16, (AscendC::MicroAPI::RegTensor<uint16_t>&)x, tmpU16, pnumMask);
            // }
            AscendC::MicroAPI::Max(expMaxU16, expMaxU16, expU16, pnumMask);
        }
        // if constexpr (IsSame<bfloat16_t, float>::value) {
        //     AscendC::MicroAPI::DataCopyUnAlignPre(u0, bf16Addr + (regLoop - 1) * dataLenSingleLoop);
        //     AscendC::MicroAPI::DataCopyUnAlign(xBF16, u0, bf16Addr + (regLoop - 1) * dataLenSingleLoop);
        //     AscendC::MicroAPI::And(
        //         expU16, (AscendC::MicroAPI::RegTensor<uint16_t>&)xBF16, tmpU16, tailPnumMask);
        // } else {
            this->template LoadDataBf16<RoundMode::UNKNOWN, roundMode>(
                xAddr, (regLoop - 1) * dataLenSingleLoop, x, tailPnumMask);
            AscendC::MicroAPI::And(
                expU16, (AscendC::MicroAPI::RegTensor<uint16_t>&)x, tmpU16, tailPnumMask);
        // }
        AscendC::MicroAPI::Max(expU16, expMaxU16, expU16, tailPnumMask);
        AscendC::MicroAPI::Copy<uint16_t, AscendC::MicroAPI::MaskMergeMode::MERGING>(
            expMaxU16, expU16, tailPnumMask);

        // 二分法求rowsSingleLoop行中的最大行
        AscendC::MicroAPI::DataCopy(maxExpAddr, expMaxU16, pnumMask);
        AscendC::MicroAPI::LocalMemBar<AscendC::MicroAPI::MemType::VEC_STORE, AscendC::MicroAPI::MemType::VEC_LOAD>();
        uint32_t maskNum = dataLenSingleLoop - expOffset;
        AscendC::MicroAPI::MaskReg mask = AscendC::MicroAPI::UpdateMask<uint16_t>(maskNum);
        AscendC::MicroAPI::DataCopyUnAlignPre(u0, maxExpAddr + expOffset);
        AscendC::MicroAPI::DataCopyUnAlign(expU16, u0, maxExpAddr + expOffset);
        AscendC::MicroAPI::Max(expU16, expMaxU16, expU16, mask);
        AscendC::MicroAPI::Copy<uint16_t, AscendC::MicroAPI::MaskMergeMode::MERGING>(
            expMaxU16, expU16, mask);
        for (uint16_t i = 0; i < loopSize; i++) {
            AscendC::MicroAPI::DataCopy(maxExpAddr, expMaxU16, pnumMask);
            AscendC::MicroAPI::LocalMemBar<
                AscendC::MicroAPI::MemType::VEC_STORE, AscendC::MicroAPI::MemType::VEC_LOAD>();
            expOffset /= DIGIT_TWO;
            maskNum = expOffset;
            mask = AscendC::MicroAPI::UpdateMask<uint16_t>(maskNum);
            AscendC::MicroAPI::DataCopyUnAlignPre(u0, maxExpAddr + expOffset);
            AscendC::MicroAPI::DataCopyUnAlign(expU16, u0, maxExpAddr + expOffset);
            AscendC::MicroAPI::Max(expMaxU16, expMaxU16, expU16, mask);
        }
        maskNum = static_cast<uint32_t>(dataLen);
        mask = AscendC::MicroAPI::CreateMask<uint32_t>();
        maskNum = static_cast<uint32_t>(dataLen);
        // 求scale
        AscendC::MicroAPI::Interleave(expMaxU16, tmpU16, expMaxU16, tmpU16);
        AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitZero>(
            (AscendC::MicroAPI::RegTensor<float>&)maxFP32, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)expMaxU16,
            mask);

        AscendC::MicroAPI::Compare<uint32_t, CMPMODE::LT>(infMask, maxFP32, absMaskFP32, mask);
        AscendC::MicroAPI::Compare<uint32_t, CMPMODE::NE>(zeroMask, maxFP32, zeroFP32, mask);

        AscendC::MicroAPI::Mul(
            (AscendC::MicroAPI::RegTensor<float>&)maxFP32,
            (AscendC::MicroAPI::RegTensor<float>&)maxFP32,
            (AscendC::MicroAPI::RegTensor<float>&)invMaxFP32, mask);
        AscendC::MicroAPI::Duplicate(invMaxFP32, FP8_DEFAULT_MAX_EXP);
        // 右移获取指数位
        AscendC::MicroAPI::ShiftRights(expFP32, maxFP32, FP32_SHR_NUM, mask);
        // And获取尾数位
        AscendC::MicroAPI::And(manFP32, maxFP32, manFP32, mask);

        AscendC::MicroAPI::CompareScalar<uint32_t, CMPMODE::GT>(p0, expFP32, FP32_NUMBER_ZERO, mask);
        AscendC::MicroAPI::CompareScalar<uint32_t, CMPMODE::LT>(p0, expFP32, FP32_NUMBER_254, p0);
        AscendC::MicroAPI::CompareScalar<uint32_t, CMPMODE::GT>(p0, manFP32, FP32_NUMBER_ZERO, p0);

        AscendC::MicroAPI::CompareScalar<uint32_t, CMPMODE::EQ>(p1, expFP32, FP32_NUMBER_ZERO, mask);
        AscendC::MicroAPI::CompareScalar<uint32_t, CMPMODE::GT>(p1, manFP32, FP32_NUMBER_HALF, p1);

        AscendC::MicroAPI::MaskOr(p0, p0, p1, mask);
        AscendC::MicroAPI::Adds(extractExpFP32, expFP32, 1, mask);
        // 根据情况选择指数位是否加一
        AscendC::MicroAPI::Select<uint32_t>(extractExpFP32, extractExpFP32, expFP32, p0);

        AscendC::MicroAPI::Select<uint32_t>(extractExpFP32, extractExpFP32, invMaxFP32, infMask);
        AscendC::MicroAPI::Select<uint32_t>(extractExpFP32, extractExpFP32, zeroFP32, zeroMask);
        AscendC::MicroAPI::Pack(tmpU16, extractExpFP32);
        AscendC::MicroAPI::Pack(outZero, tmpU16);
        // 搬出mxScale
        AscendC::MicroAPI::DataCopyUnAlign(mxScaleAddr, outZero, u1, dataLen);
        AscendC::MicroAPI::DataCopyUnAlignPost(mxScaleAddr, u1, 0);

        // 求1/scale
        AscendC::MicroAPI::ShiftLefts(extractExpFP32, extractExpFP32, FP32_SHR_NUM, mask);
        AscendC::MicroAPI::Sub(extractExpFP32, scaleBias, extractExpFP32, mask);
        AscendC::MicroAPI::Select<uint32_t>(extractExpFP32, extractExpFP32, nanU32, infMask);
        AscendC::MicroAPI::Select<uint32_t>(extractExpFP32, extractExpFP32, zeroFP32, zeroMask);

        AscendC::MicroAPI::Cast<bfloat16_t, float, castTraitFp32ToBf16>(
            (AscendC::MicroAPI::RegTensor<bfloat16_t>&)reversedShareExpBF16,
            (AscendC::MicroAPI::RegTensor<float>&)extractExpFP32, mask);
        AscendC::MicroAPI::DeInterleave(
            reversedShareExpBF16, tmpU16, reversedShareExpBF16, tmpU16);
        auto scaleAddr = maxExpAddr;
        for (uint16_t i = 0; i < rowsSingleLoop; i++) {
            AscendC::MicroAPI::DataCopyUnAlign(scaleAddr, reversedShareExpBF16, u1, dataLen);
            AscendC::MicroAPI::DataCopyUnAlignPost(scaleAddr, u1, 0);
        }
        AscendC::MicroAPI::LocalMemBar<AscendC::MicroAPI::MemType::VEC_STORE, AscendC::MicroAPI::MemType::VEC_LOAD>();
        AscendC::MicroAPI::DataCopy(reversedShareExpBF16, maxExpAddr);
        mask = AscendC::MicroAPI::CreateMask<uint16_t, AscendC::MicroAPI::MaskPattern::ALL>();
        if constexpr (IsSame<bfloat16_t, half>::value) {
            AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitZero>(
                reversedShareExp0FP32, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)reversedShareExpBF16,
                pnumMask);
            AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitOne>(
                reversedShareExp1FP32, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)reversedShareExpBF16,
                pnumMask);
        }
        // 求data value
        for (uint16_t i = 0; i <= static_cast<uint16_t>(regLoop - 1); i++) {
            this->template LoadDataBf16<RoundMode::UNKNOWN, roundMode, true>(
                xAddr, i * dataLenSingleLoop, x, pnumMask);
            if constexpr (IsSame<bfloat16_t, half>::value) {
                AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitZero>(yZero, x, pnumMask);
                AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitOne>(yOne, x, pnumMask);
                AscendC::MicroAPI::Mul(yZero, yZero, reversedShareExp0FP32, mask);
                AscendC::MicroAPI::Mul(yOne, yOne, reversedShareExp1FP32, mask);
            } else {
                AscendC::MicroAPI::Mul(
                    xBF16, x, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)reversedShareExpBF16,
                    pnumMask);
                AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitZero>(yZero, xBF16, mask);
                AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitOne>(yOne, xBF16, mask);
            }
            AscendC::MicroAPI::Cast<U, float, castTrait32to8>(yZeroFP8, yZero, mask);
            AscendC::MicroAPI::Cast<U, float, castTrait32to8>(yOneFP8, yOne, mask);
            // 寄存器复用
            AscendC::MicroAPI::Pack(tmpU16, (AscendC::MicroAPI::RegTensor<uint32_t>&)yZeroFP8);
            AscendC::MicroAPI::Pack(expU16, (AscendC::MicroAPI::RegTensor<uint32_t>&)yOneFP8);
            AscendC::MicroAPI::Interleave(tmpU16, expU16, tmpU16, expU16);
            AscendC::MicroAPI::Pack(outZero, tmpU16);
            auto addr0 = yAddr + i * dataLenSingleLoop;
            AscendC::MicroAPI::DataCopyUnAlign(addr0, outZero, u1, dataLenSingleLoop);
            AscendC::MicroAPI::DataCopyUnAlignPost(addr0, u1, 0);
        }
    }
}

} // namespace DynamicMxQuant
#endif // DYNAMIC_MX_QUANT_NOT_TAIL_AXIS_OPTIMIZE_FP8_H
