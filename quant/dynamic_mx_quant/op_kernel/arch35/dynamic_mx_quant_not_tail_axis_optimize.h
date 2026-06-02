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
 * \file dynamic_mx_quant_not_tail_axis_optimize.h
 * \brief
 */

#ifndef DYNAMIC_MX_QUANT_NOT_TAIL_AXIS_OPTIMIZE_H
#define DYNAMIC_MX_QUANT_NOT_TAIL_AXIS_OPTIMIZE_H

#include "dynamic_mx_quant_not_tail_axis_base.h"
#include "op_kernel/math_util.h"

namespace DynamicMxQuant {
using namespace AscendC;

struct LoopParams {
    uint16_t rowsSingleLoop;
    uint16_t dataLenSingleLoop;
    uint16_t regLoop;
    uint16_t rowsTailLoop;
    uint16_t dataLenTailLoop;
    uint16_t loopSize;
    uint16_t rows;
    uint16_t expOffset;
};

template <typename T, typename U, const bool ISTAIL>
class DynamicMxQuantNotTailAxisOptimize : public DynamicMxQuantBase<T, U, ISTAIL> {
public:
    __aicore__ inline DynamicMxQuantNotTailAxisOptimize(){};
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR y, GM_ADDR mxScale, GM_ADDR workspace, const DynamicMxQuantTilingData* tilingData);
    __aicore__ inline void Process();

private:
    using calcType = typename std::conditional<
        IsSame<T, half>::value || IsSame<T, float>::value, float, T>::type;
    using calcTypeInt = typename std::conditional<
        IsSame<T, half>::value || IsSame<T, float>::value, uint32_t, uint16_t>::type;

    __aicore__ inline void SplitPreAxisCompute(int64_t ubFactor, int64_t blockSizeIdx);
    template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode, const int64_t calcMode>
    __aicore__ inline void ComputeOcp(
        int64_t dataLen, int64_t blockCount, __ubuf__ T* xAddr, __ubuf__ uint8_t* mxScaleAddr, __ubuf__ uint8_t* yAddr);
    template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
    __aicore__ inline void ComputeCuBLAS(
        int64_t dataLen, int64_t blockCount, __ubuf__ T* xAddr, __ubuf__ uint8_t* mxScaleAddr, __ubuf__ uint8_t* yAddr);

    // Helper functions for eliminating duplicate code
    __aicore__ inline void FindMaxAcrossRows(
        __ubuf__ T* xAddr, Reg::RegTensor<calcType>& xReg,
        Reg::RegTensor<calcTypeInt>& resultReg,
        Reg::RegTensor<calcTypeInt>& srcReg,
        Reg::RegTensor<calcTypeInt>& maskConstReg,
        Reg::MaskReg& pnumMask, Reg::MaskReg& tailPnumMask,
        const LoopParams& params);
    __aicore__ inline void BinarySearchReduce(
        __ubuf__ calcTypeInt* maxExpAddr,
        Reg::RegTensor<calcTypeInt>& resultReg,
        Reg::RegTensor<calcTypeInt>& tempReg,
        Reg::MaskReg& pnumMask, Reg::UnalignReg& u0,
        uint16_t loopSize, uint16_t expOffset, uint32_t dataLenSingleLoop);
    __aicore__ inline void StoreAndReloadScale(
        __ubuf__ calcTypeInt* maxExpAddr,
        Reg::RegTensor<calcTypeInt>& scaleReprocal,
        Reg::UnalignReg& u1,
        uint16_t rowsSingleLoop, uint32_t dataLen);
    template <AscendC::RoundMode roundMode>
    __aicore__ inline void OutputDataLoop(
        __ubuf__ T* xAddr, __ubuf__ uint8_t* yAddr,
        Reg::RegTensor<calcType>& xReg,
        Reg::RegTensor<calcTypeInt>& scaleReprocal,
        Reg::RegTensor<calcTypeInt>& maxEleReg,
        Reg::RegTensor<uint8_t>& out,
        Reg::UnalignReg& u1,
        const LoopParams& params,
        Reg::MaskReg& pnumMask, Reg::MaskReg& tailPnumMask);

private:
    TBuf<QuePosition::VECCALC> maxExpBuf_;
    int64_t blockLoopOffset_ = 0;
    int64_t blockOffset_ = 0;
    int64_t scaleBlockOffset_ = 0;
    int64_t bufferSize_ = 0;
    int64_t calcMode_ = 0;
    uint32_t subNumForFP32Scale_ = 0;
    uint16_t subNumForBF16Scale_ = 0;
};

// ==================== Helper implementations ====================


template <typename T, typename U, const bool ISTAIL>
__aicore__ inline void DynamicMxQuantNotTailAxisOptimize<T, U, ISTAIL>::FindMaxAcrossRows(
    __ubuf__ T* xAddr,
    Reg::RegTensor<calcType>& xReg,
    Reg::RegTensor<calcTypeInt>& resultReg,
    Reg::RegTensor<calcTypeInt>& srcReg,
    Reg::RegTensor<calcTypeInt>& maskConstReg,
    Reg::MaskReg& pnumMask,
    Reg::MaskReg& tailPnumMask,
    const LoopParams& params)
{
    Reg::Duplicate(resultReg, 0);
    for (uint16_t i = 0; i < static_cast<uint16_t>(params.regLoop - 1); i++) {
        this->template LoadData<calcType>(xAddr, i * params.dataLenSingleLoop, xReg, pnumMask);
        Reg::And(srcReg, (Reg::RegTensor<calcTypeInt>&)xReg, maskConstReg, pnumMask);
        Reg::Max(resultReg, resultReg, srcReg, pnumMask);
    }
    this->template LoadData<calcType>(xAddr, (params.regLoop - 1) * params.dataLenSingleLoop, xReg, tailPnumMask);
    Reg::And(srcReg, (Reg::RegTensor<calcTypeInt>&)xReg, maskConstReg, tailPnumMask);
    Reg::Max(srcReg, resultReg, srcReg, tailPnumMask);
    Reg::Copy<calcTypeInt, Reg::MaskMergeMode::MERGING>(resultReg, srcReg, tailPnumMask);
}

template <typename T, typename U, const bool ISTAIL>
__aicore__ inline void DynamicMxQuantNotTailAxisOptimize<T, U, ISTAIL>::BinarySearchReduce(
    __ubuf__ calcTypeInt* maxExpAddr,
    Reg::RegTensor<calcTypeInt>& resultReg,
    Reg::RegTensor<calcTypeInt>& tempReg,
    Reg::MaskReg& pnumMask,
    Reg::UnalignReg& u0,
    uint16_t loopSize,
    uint16_t expOffset,
    uint32_t dataLenSingleLoop)
{
    Reg::DataCopy(maxExpAddr, resultReg, pnumMask);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    uint32_t maskNum = dataLenSingleLoop - expOffset;
    Reg::MaskReg mask = Reg::UpdateMask<calcTypeInt>(maskNum);
    Reg::DataCopyUnAlignPre(u0, maxExpAddr);
    Reg::DataCopyUnAlign(resultReg, u0, maxExpAddr);
    Reg::DataCopyUnAlignPre(u0, maxExpAddr + expOffset);
    Reg::DataCopyUnAlign(tempReg, u0, maxExpAddr + expOffset);
    Reg::Max(tempReg, resultReg, tempReg, mask);
    Reg::Copy<calcTypeInt, Reg::MaskMergeMode::MERGING>(resultReg, tempReg, mask);
    for (uint16_t i = 0; i < loopSize; i++) {
        Reg::DataCopy(maxExpAddr, resultReg, pnumMask);
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        expOffset /= DIGIT_TWO;
        maskNum = expOffset;
        mask = Reg::UpdateMask<calcTypeInt>(maskNum);
        Reg::DataCopyUnAlignPre(u0, maxExpAddr);
        Reg::DataCopyUnAlign(resultReg, u0, maxExpAddr);
        Reg::DataCopyUnAlignPre(u0, maxExpAddr + expOffset);
        Reg::DataCopyUnAlign(tempReg, u0, maxExpAddr + expOffset);
        Reg::Max(resultReg, resultReg, tempReg, mask);
    }
}

template <typename T, typename U, const bool ISTAIL>
__aicore__ inline void DynamicMxQuantNotTailAxisOptimize<T, U, ISTAIL>::StoreAndReloadScale(
    __ubuf__ calcTypeInt* maxExpAddr,
    Reg::RegTensor<calcTypeInt>& scaleReprocal,
    Reg::UnalignReg& u1,
    uint16_t rowsSingleLoop,
    uint32_t dataLen)
{
    auto scaleAddr = maxExpAddr;
    for (uint16_t i = 0; i < rowsSingleLoop; i++) {
        Reg::DataCopyUnAlign(scaleAddr, scaleReprocal, u1, dataLen);
        Reg::DataCopyUnAlignPost(scaleAddr, u1, 0);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    Reg::DataCopy(scaleReprocal, maxExpAddr);
}

template <typename T, typename U, const bool ISTAIL>
template <AscendC::RoundMode roundMode>
__aicore__ inline void DynamicMxQuantNotTailAxisOptimize<T, U, ISTAIL>::OutputDataLoop(
    __ubuf__ T* xAddr,
    __ubuf__ uint8_t* yAddr,
    Reg::RegTensor<calcType>& xReg,
    Reg::RegTensor<calcTypeInt>& scaleReprocal,
    Reg::RegTensor<calcTypeInt>& maxEleReg,
    Reg::RegTensor<uint8_t>& out,
    Reg::UnalignReg& u1,
    const LoopParams& params,
    Reg::MaskReg& pnumMask,
    Reg::MaskReg& tailPnumMask)
{
    for (uint16_t i = 0; i < static_cast<uint16_t>(params.regLoop - 1); i++) {
        this->template LoadData<calcType>(xAddr, i * params.dataLenSingleLoop, xReg, pnumMask);
        CalcElement<roundMode, U, calcType, calcTypeInt>(xReg, scaleReprocal, maxEleReg, out, pnumMask);
        auto addr = yAddr + (i * params.dataLenSingleLoop) / DIGIT_TWO;
        Reg::DataCopyUnAlign(addr, out, u1, params.dataLenSingleLoop / DIGIT_TWO);
        Reg::DataCopyUnAlignPost(addr, u1, 0);
    }
    this->template LoadData<calcType>(xAddr, (params.regLoop - 1) * params.dataLenSingleLoop, xReg, tailPnumMask);
    CalcElement<roundMode, U, calcType, calcTypeInt>(xReg, scaleReprocal, maxEleReg, out, tailPnumMask);
    auto addr = yAddr + ((params.regLoop - 1) * params.dataLenSingleLoop) / DIGIT_TWO;
    Reg::DataCopyUnAlign(addr, out, u1, params.dataLenTailLoop / DIGIT_TWO);
    Reg::DataCopyUnAlignPost(addr, u1, 0);
}

// ==================== Init ====================

template <typename T, typename U, const bool ISTAIL>
__aicore__ inline void DynamicMxQuantNotTailAxisOptimize<T, U, ISTAIL>::Init(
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

    calcMode_ = tilingData->calcMode;
    subNumForBF16Scale_ = static_cast<uint16_t>(tilingData->subNumForScale);
    subNumForFP32Scale_ = tilingData->subNumForFP16Scale;

    this->xGm_.SetGlobalBuffer((__gm__ T*)(x) + blockOffset_);
    this->mxScaleGm_.SetGlobalBuffer((__gm__ uint8_t*)(mxScale) + scaleBlockOffset_);
    this->workspaceGm_.SetGlobalBuffer((__gm__ uint8_t*)(workspace) + scaleBlockOffset_);
    this->yGm_.SetGlobalBuffer((__gm__ uint8_t*)(y) + blockOffset_ / DIGIT_TWO);

    bufferSize_ = Ops::Base::CeilAlign(bufferSize_, static_cast<int64_t>(Ops::Base::GetUbBlockSize()));
    this->pipe_.InitBuffer(this->inQueue_, DB_BUFFER, bufferSize_);
    this->pipe_.InitBuffer(this->mxScaleQueue_, DB_BUFFER, bufferSize_);
    this->pipe_.InitBuffer(this->outQueue_, DB_BUFFER, bufferSize_);
    this->pipe_.InitBuffer(maxExpBuf_, Ops::Base::GetVRegSize());
}

// ==================== Process ====================

template <typename T, typename U, const bool ISTAIL>
__aicore__ inline void DynamicMxQuantNotTailAxisOptimize<T, U, ISTAIL>::Process()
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

// ==================== SplitPreAxisCompute ====================

template <typename T, typename U, const bool ISTAIL>
__aicore__ inline void DynamicMxQuantNotTailAxisOptimize<T, U, ISTAIL>::SplitPreAxisCompute(
    int64_t ubFactor, int64_t blockSizeIdx)
{
    LocalTensor<T> x = this->inQueue_.template DeQue<T>();
    LocalTensor<uint8_t> mxScale = this->mxScaleQueue_.template AllocTensor<uint8_t>();
    LocalTensor<uint8_t> y = this->outQueue_.template AllocTensor<uint8_t>();

    int64_t offset = 0;
    for (int64_t i = 0; i < ubFactor; i++) {
        auto xAddr = (__ubuf__ T*)x.GetPhyAddr() + offset;
        auto mxScaleAddr = (__ubuf__ uint8_t*)mxScale.GetPhyAddr() + i * this->postAxisSize_;
        auto yAddr = (__ubuf__ uint8_t*)y.GetPhyAddr() + offset / DIGIT_TWO;
        int64_t blockCount = this->BlockCountInCurCompute(blockSizeIdx + i + 1);
        offset += blockCount * this->postAxisSize_;
        if (calcMode_ == MODE_ZERO) {
            if (this->roundMode_ == MODE_RINT) {
                ComputeOcp<RoundMode::CAST_TRUNC, RoundMode::CAST_RINT, MODE_ZERO>(
                    this->postAxisSize_, blockCount, xAddr, mxScaleAddr, yAddr);
            } else if (this->roundMode_ == MODE_FLOOR) {
                ComputeOcp<RoundMode::CAST_FLOOR, RoundMode::CAST_FLOOR, MODE_ZERO>(
                    this->postAxisSize_, blockCount, xAddr, mxScaleAddr, yAddr);
            } else if (this->roundMode_ == MODE_ROUND) {
                ComputeOcp<RoundMode::CAST_TRUNC, RoundMode::CAST_ROUND, MODE_ZERO>(
                    this->postAxisSize_, blockCount, xAddr, mxScaleAddr, yAddr);
            }
        } else if (calcMode_ == MODE_TWO) {
            if (this->roundMode_ == MODE_RINT) {
                ComputeOcp<RoundMode::CAST_TRUNC, RoundMode::CAST_RINT, MODE_TWO>(
                    this->postAxisSize_, blockCount, xAddr, mxScaleAddr, yAddr);
            } else if (this->roundMode_ == MODE_FLOOR) {
                ComputeOcp<RoundMode::CAST_FLOOR, RoundMode::CAST_FLOOR, MODE_TWO>(
                    this->postAxisSize_, blockCount, xAddr, mxScaleAddr, yAddr);
            } else if (this->roundMode_ == MODE_ROUND) {
                ComputeOcp<RoundMode::CAST_TRUNC, RoundMode::CAST_ROUND, MODE_TWO>(
                    this->postAxisSize_, blockCount, xAddr, mxScaleAddr, yAddr);
            }
        } else {
            if (this->roundMode_ == MODE_RINT) {
                ComputeCuBLAS<RoundMode::CAST_TRUNC, RoundMode::CAST_RINT>(
                    this->postAxisSize_, blockCount, xAddr, mxScaleAddr, yAddr);
            } else if (this->roundMode_ == MODE_FLOOR) {
                ComputeCuBLAS<RoundMode::CAST_FLOOR, RoundMode::CAST_FLOOR>(
                    this->postAxisSize_, blockCount, xAddr, mxScaleAddr, yAddr);
            } else if (this->roundMode_ == MODE_ROUND) {
                ComputeCuBLAS<RoundMode::CAST_TRUNC, RoundMode::CAST_ROUND>(
                    this->postAxisSize_, blockCount, xAddr, mxScaleAddr, yAddr);
            }
        }
    }
    this->inQueue_.template FreeTensor(x);
    this->mxScaleQueue_.template EnQue(mxScale);
    this->outQueue_.template EnQue(y);
}

// ==================== ComputeCuBLAS ====================

template <typename T, typename U, const bool ISTAIL>
template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
__aicore__ inline void DynamicMxQuantNotTailAxisOptimize<T, U, ISTAIL>::ComputeCuBLAS(
    int64_t dataLen, int64_t blockCount, __ubuf__ T* xAddr, __ubuf__ uint8_t* mxScaleAddr, __ubuf__ uint8_t* yAddr)
{
    static constexpr AscendC::MicroAPI::CastTrait castTraitZero = {
        AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
        AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    constexpr uint32_t vfLen = Ops::Base::GetVRegSize() / sizeof(calcType); // 寄存器单次处理能处理的长度
    uint16_t rowsSingleLoop = 0;
    if (blockCount < static_cast<int64_t>(vfLen) / dataLen) {
        rowsSingleLoop = static_cast<uint16_t>(blockCount);
    } else {
        rowsSingleLoop = static_cast<uint16_t>(static_cast<int64_t>(vfLen) / dataLen);
    } // 单次处理能处理的行数 
    uint16_t dataLenSingleLoop = rowsSingleLoop * static_cast<uint16_t>(dataLen);      // 单次处理长度
    uint16_t regLoop = Ceil(static_cast<uint16_t>(blockCount), rowsSingleLoop);        // 循环数
    uint16_t rowsTailLoop = static_cast<uint16_t>(blockCount) % rowsSingleLoop;        // 尾循环处理的行数
    if (rowsTailLoop == 0) {
        rowsTailLoop = rowsSingleLoop;
    }
    uint16_t dataLenTailLoop = rowsTailLoop * static_cast<uint16_t>(dataLen); // 尾循环处理的长度
    uint16_t loopSize = static_cast<uint16_t>(
        DIGIT_SIXTY_THREE -
        AscendC::ScalarCountLeadingZero(static_cast<uint64_t>(rowsSingleLoop))); // 求最大指数行的二分次数
    uint16_t rows = 1 << loopSize;                                               // 最接近rowsSingleLoop的2次方数
    uint16_t expOffset = rows * static_cast<uint16_t>(dataLen);
    LoopParams params = {rowsSingleLoop, dataLenSingleLoop, regLoop, rowsTailLoop, dataLenTailLoop, loopSize, rows, expOffset};

    LocalTensor<calcTypeInt> maxExpTensor = maxExpBuf_.Get<calcTypeInt>();
    auto maxExpAddr = (__ubuf__ calcTypeInt*)maxExpTensor.GetPhyAddr();
    __VEC_SCOPE__
    {
        Reg::RegTensor<calcType> xReg;
        Reg::RegTensor<calcTypeInt> absReg;
        Reg::RegTensor<calcTypeInt> xMaxReg;
        Reg::RegTensor<uint32_t> xFP32MaxReg;
        Reg::RegTensor<uint32_t> expFP32Reg;    // 指数
        Reg::RegTensor<uint32_t> manFP32Reg;    // 尾数
        Reg::RegTensor<uint32_t> extractExpReg; // 指数 + 1
        Reg::RegTensor<uint16_t> expBF16Reg;
        Reg::RegTensor<uint8_t> mxScale;
        Reg::RegTensor<uint8_t> out;
        Reg::RegTensor<calcTypeInt> scaleReprocal; // 1/scale

        Reg::RegTensor<calcTypeInt> absForXReg;
        Reg::RegTensor<calcTypeInt> zeroReg;
        Reg::RegTensor<calcTypeInt> biasReg;
        Reg::RegTensor<calcTypeInt> infForXReg;
        Reg::RegTensor<uint32_t> manForFP32Reg;
        Reg::RegTensor<float> dstTypeMaxReg;
        Reg::RegTensor<calcTypeInt> nan;
        Reg::RegTensor<calcTypeInt> specialExp;

        Reg::UnalignReg u0;
        Reg::UnalignReg u1;
        Reg::MaskReg zeroMask;
        Reg::MaskReg infMask;
        Reg::MaskReg specialDataMask;
        Reg::MaskReg p0;
        Reg::MaskReg mask32;
        Reg::MaskReg mask16 =
            Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();

        Reg::Duplicate(dstTypeMaxReg, this->invDstTypeMax_);
        Reg::Duplicate(biasReg, this->maxBias_);
        Reg::Duplicate(absForXReg, this->absForX_);
        Reg::Duplicate(infForXReg, this->maxExp_);
        Reg::Duplicate(manForFP32Reg, FP32_MAN_MASK);
        Reg::Duplicate(nan, this->nanValue_);
        Reg::Duplicate(specialExp, this->specialExp_);

        uint32_t pnum = params.dataLenSingleLoop;
        uint32_t tailPnum = params.dataLenTailLoop;
        Reg::MaskReg pnumMask = Reg::UpdateMask<calcTypeInt>(pnum);
        Reg::MaskReg tailPnumMask = Reg::UpdateMask<calcTypeInt>(tailPnum);

        FindMaxAcrossRows(xAddr, xReg, xMaxReg, absReg, absForXReg, pnumMask, tailPnumMask, params);
        BinarySearchReduce(maxExpAddr, xMaxReg, absReg, pnumMask, u0, params.loopSize, params.expOffset,
            params.dataLenSingleLoop);

        // 求scale (CuBLAS-specific)
        uint32_t maskNum = static_cast<uint32_t>(dataLen);
        mask32 = Reg::UpdateMask<uint32_t>(maskNum);
        if constexpr (IsSame<T, bfloat16_t>::value) {
            Reg::Interleave(xMaxReg, zeroReg, xMaxReg, zeroReg);
            Reg::Cast<float, T, castTraitZero>(
                (Reg::RegTensor<float>&)xFP32MaxReg, (Reg::RegTensor<T>&)xMaxReg, mask16);
            Reg::Mul(
                (Reg::RegTensor<float>&)xFP32MaxReg, (Reg::RegTensor<float>&)xFP32MaxReg,
                dstTypeMaxReg, mask32);
        } else {
            Reg::Mul(
                (Reg::RegTensor<float>&)xFP32MaxReg, (Reg::RegTensor<float>&)xMaxReg,
                dstTypeMaxReg, mask32);
        }
        // 右移获取指数位
        Reg::ShiftRights(expFP32Reg, xFP32MaxReg, FP32_SHR_NUM, mask32);
        // And获取尾数位
        Reg::And(manFP32Reg, xFP32MaxReg, manForFP32Reg, mask32);
        Reg::CompareScalar<uint32_t, CMPMODE::GT>(p0, expFP32Reg, FP32_NUMBER_ZERO, mask32);
        Reg::CompareScalar<uint32_t, CMPMODE::LT>(p0, expFP32Reg, FP32_NUMBER_254, p0);
        Reg::CompareScalar<uint32_t, CMPMODE::GT>(p0, manFP32Reg, FP32_NUMBER_ZERO, p0);
        Reg::Adds(extractExpReg, expFP32Reg, 1, mask32);
        // 根据情况选择指数位是否加一
        Reg::Select<uint32_t>(expFP32Reg, extractExpReg, expFP32Reg, p0);

        Reg::Pack(expBF16Reg, expFP32Reg);
        Reg::Pack(mxScale, expBF16Reg);
        Reg::DataCopyUnAlign(mxScaleAddr, mxScale, u1, dataLen);
        Reg::DataCopyUnAlignPost(mxScaleAddr, u1, 0);

        Reg::ShiftLefts(expBF16Reg, expBF16Reg, BF16_SHR_NUM, mask16);
        Reg::ShiftLefts(expFP32Reg, expFP32Reg, FP32_SHR_NUM, mask16);

        // 求1/scale (CuBLAS-specific)
        if constexpr (IsSame<T, half>::value || IsSame<T, float>::value) {
            Reg::Compare<calcTypeInt, CMPMODE::NE>(infMask, expFP32Reg, infForXReg, mask32);
            Reg::Compare<calcTypeInt, CMPMODE::EQ>(specialDataMask, expFP32Reg, biasReg, mask32);
            Reg::Sub(scaleReprocal, biasReg, expFP32Reg, mask32);
        } else {
            Reg::Compare<calcTypeInt, CMPMODE::NE>(infMask, expBF16Reg, infForXReg, mask16);
            Reg::Compare<calcTypeInt, CMPMODE::EQ>(specialDataMask, expBF16Reg, biasReg, mask16);
            Reg::Sub(scaleReprocal, biasReg, expBF16Reg, mask16);
        }
        Reg::Select<calcTypeInt>(scaleReprocal, scaleReprocal, nan, infMask);
        Reg::Select<calcTypeInt>(scaleReprocal, specialExp, scaleReprocal, specialDataMask);

        StoreAndReloadScale(maxExpAddr, scaleReprocal, u1, params.rowsSingleLoop, dataLen);
        OutputDataLoop<roundMode>(xAddr, yAddr, xReg, scaleReprocal, infForXReg, out, u1, params, pnumMask,
            tailPnumMask);
    }
}

// ==================== ComputeOcp ====================

template <typename T, typename U, const bool ISTAIL>
template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode, const int64_t calcMode>
__aicore__ inline void DynamicMxQuantNotTailAxisOptimize<T, U, ISTAIL>::ComputeOcp(
    int64_t dataLen, int64_t blockCount, __ubuf__ T* xAddr, __ubuf__ uint8_t* mxScaleAddr, __ubuf__ uint8_t* yAddr)
{
    constexpr uint32_t vfLen = Ops::Base::GetVRegSize() / sizeof(calcType); // 寄存器单次处理能处理的长度
    uint16_t rowsSingleLoop = 0;
    if (blockCount < static_cast<int64_t>(vfLen) / dataLen) {
        rowsSingleLoop = static_cast<uint16_t>(blockCount);
    } else {
        rowsSingleLoop = static_cast<uint16_t>(static_cast<int64_t>(vfLen) / dataLen);
    } // 单次处理能处理的行数
    uint16_t dataLenSingleLoop = rowsSingleLoop * static_cast<uint16_t>(dataLen);      // 单次处理长度
    uint16_t regLoop = Ceil(static_cast<uint16_t>(blockCount), rowsSingleLoop);        // 循环数
    uint16_t rowsTailLoop = static_cast<uint16_t>(blockCount) % rowsSingleLoop;        // 尾循环处理的行数
    if (rowsTailLoop == 0) {
        rowsTailLoop = rowsSingleLoop;
    }
    uint16_t dataLenTailLoop = rowsTailLoop * static_cast<uint16_t>(dataLen); // 尾循环处理的长度
    uint16_t loopSize = static_cast<uint16_t>(
        DIGIT_SIXTY_THREE -
        AscendC::ScalarCountLeadingZero(static_cast<uint64_t>(rowsSingleLoop))); // 求最大指数行的二分次数
    uint16_t rows = 1 << loopSize;                                               // 最接近rowsSingleLoop的2次方数
    uint16_t expOffset = rows * static_cast<uint16_t>(dataLen);
    LoopParams params = {rowsSingleLoop, dataLenSingleLoop, regLoop, rowsTailLoop, dataLenTailLoop, loopSize, rows, expOffset};

    LocalTensor<calcTypeInt> maxExpTensor = maxExpBuf_.Get<calcTypeInt>();
    auto maxExpAddr = (__ubuf__ calcTypeInt*)maxExpTensor.GetPhyAddr();
    __VEC_SCOPE__
    {
        Reg::RegTensor<calcType> xReg;
        Reg::RegTensor<calcTypeInt> absReg;
        Reg::RegTensor<calcTypeInt> xMaxReg;
        Reg::RegTensor<calcTypeInt> expMaxReg;
        Reg::RegTensor<calcTypeInt> expReg;
        Reg::RegTensor<calcTypeInt> mxScaleReg;
        Reg::RegTensor<calcTypeInt> fp8Nan;
        Reg::RegTensor<uint16_t> fp16MxScale;
        Reg::RegTensor<uint8_t> mxScale;
        Reg::RegTensor<calcTypeInt> specialExp;
        Reg::RegTensor<calcTypeInt> scaleReprocal;
        Reg::RegTensor<calcTypeInt> bias;
        Reg::RegTensor<calcTypeInt> nan;
        Reg::RegTensor<calcTypeInt> subNumForScale;
        Reg::RegTensor<uint8_t> out;

        Reg::RegTensor<calcTypeInt> absForXReg;
        Reg::RegTensor<calcTypeInt> infForXReg;
        Reg::RegTensor<calcTypeInt> fp4MaxExpReg;
        Reg::RegTensor<calcTypeInt> zeroReg;

        Reg::UnalignReg u0;
        Reg::UnalignReg u1;
        Reg::MaskReg zeroMask;
        Reg::MaskReg infMask;
        Reg::MaskReg invalidDataMask;
        Reg::MaskReg specialDataMask;

        Reg::Duplicate(infForXReg, this->maxExp_);
        Reg::Duplicate(zeroReg, 0);
        Reg::Duplicate(fp8Nan, this->f8Emax_);
        Reg::Duplicate(fp4MaxExpReg, this->f4Emax_);
        Reg::Duplicate(nan, this->nanValue_);
        Reg::Duplicate(bias, this->maxBias_);
        Reg::Duplicate(specialExp, this->specialExp_);

        uint32_t pnum = params.dataLenSingleLoop;
        uint32_t tailPnum = params.dataLenTailLoop;
        Reg::MaskReg pnumMask = Reg::UpdateMask<calcTypeInt>(pnum);
        Reg::MaskReg tailPnumMask = Reg::UpdateMask<calcTypeInt>(tailPnum);

        uint32_t maskNum = static_cast<uint32_t>(dataLen);
        Reg::MaskReg mask = Reg::UpdateMask<calcTypeInt>(maskNum);

        if constexpr (calcMode == MODE_TWO) {
            Reg::Duplicate(absForXReg, this->absForX_);
            if constexpr (IsSame<T, half>::value || IsSame<T, float>::value) {
                Reg::Duplicate(subNumForScale, subNumForFP32Scale_);
            } else {
                Reg::Duplicate(subNumForScale, subNumForBF16Scale_);
            }

            FindMaxAcrossRows(xAddr, xReg, xMaxReg, absReg, absForXReg, pnumMask, tailPnumMask, params);
            BinarySearchReduce(maxExpAddr, xMaxReg, absReg, pnumMask, u0, params.loopSize, params.expOffset,
                params.dataLenSingleLoop);

            // Extract exponent from abs-max (MODE_TWO-specific)
            Reg::And(expMaxReg, xMaxReg, infForXReg, mask);
            Reg::Compare<calcTypeInt, CMPMODE::NE>(infMask, expMaxReg, infForXReg, mask);
            if constexpr (IsSame<U, fp4x2_e2m1_t>::value) {
                Reg::Compare<calcTypeInt, CMPMODE::LT>(invalidDataMask, expMaxReg, fp4MaxExpReg, mask);
                Reg::Sub(expMaxReg, xMaxReg, subNumForScale, mask);
                Reg::Select<calcTypeInt>(expMaxReg, zeroReg, expMaxReg, invalidDataMask);
                Reg::And(expMaxReg, expMaxReg, infForXReg, mask);
            }
        } else {
            FindMaxAcrossRows(xAddr, xReg, expMaxReg, expReg, infForXReg, pnumMask, tailPnumMask, params);
            BinarySearchReduce(maxExpAddr, expMaxReg, expReg, pnumMask, u0, params.loopSize, params.expOffset,
                params.dataLenSingleLoop);

            // Extract exponent (MODE_ZERO-specific)
            Reg::Compare<calcTypeInt, CMPMODE::NE>(infMask, expMaxReg, infForXReg, mask);
            if constexpr (IsSame<U, fp4x2_e2m1_t>::value) {
                Reg::Compare<calcTypeInt, CMPMODE::LT>(invalidDataMask, expMaxReg, fp4MaxExpReg, mask);
                Reg::Select<calcTypeInt>(expMaxReg, fp4MaxExpReg, expMaxReg, invalidDataMask);
                Reg::Sub(expMaxReg, expMaxReg, fp4MaxExpReg, mask);
            }
        }

        // Common: Compute mxScale from expMaxReg
        Reg::ShiftRights(mxScaleReg, expMaxReg, this->shrNum_, mask);
        Reg::Select<calcTypeInt>(mxScaleReg, mxScaleReg, fp8Nan, infMask);
        Reg::Select<calcTypeInt>(mxScaleReg, mxScaleReg, zeroReg, zeroMask);
        if constexpr (IsSame<T, half>::value || IsSame<T, float>::value) {
            Reg::Pack(fp16MxScale, mxScaleReg);
            Reg::Pack(mxScale, fp16MxScale);
        } else {
            Reg::Pack(mxScale, mxScaleReg);
        }
        Reg::DataCopyUnAlign(mxScaleAddr, mxScale, u1, dataLen);
        Reg::DataCopyUnAlignPost(mxScaleAddr, u1, 0);

        // Common: Compute 1/scale
        Reg::Compare<calcTypeInt, CMPMODE::NE>(zeroMask, expMaxReg, zeroReg, mask);
        Reg::Compare<calcTypeInt, CMPMODE::EQ>(specialDataMask, expMaxReg, bias, mask);
        Reg::Sub(scaleReprocal, bias, expMaxReg, mask);
        Reg::Select<calcTypeInt>(scaleReprocal, scaleReprocal, nan, infMask);
        Reg::Select<calcTypeInt>(scaleReprocal, scaleReprocal, zeroReg, zeroMask);
        Reg::Select<calcTypeInt>(scaleReprocal, specialExp, scaleReprocal, specialDataMask);

        StoreAndReloadScale(maxExpAddr, scaleReprocal, u1, params.rowsSingleLoop, dataLen);
        OutputDataLoop<roundMode>(xAddr, yAddr, xReg, scaleReprocal, infForXReg, out, u1, params, pnumMask,
            tailPnumMask);
    }
}

} // namespace DynamicMxQuant
#endif // DYNAMIC_MX_QUANT_NOT_TAIL_AXIS_OPTIMIZE_H