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
 * \file dynamic_mx_quant_with_dual_axis_optimize.h
 * \brief
 */

#ifndef DYNAMIC_DUAL_LEVEL_MX_QUANT_OPTIMIZE_H
#define DYNAMIC_DUAL_LEVEL_MX_QUANT_OPTIMIZE_H

#define FLOAT_OVERFLOW_MODE_CTRL 60

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "dynamic_dual_level_mx_quant_struct.h"
#include "dynamic_dual_level_mx_quant_tilingdata.h"
#include "dynamic_dual_level_mx_quant_common.h"

namespace DynamicDualLevelMxQuant {
using namespace AscendC;

template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale, int64_t dstType, uint64_t scaleAlg>
class DynamicDualLevelMxQuantOptimize {
public:
    __aicore__ inline DynamicDualLevelMxQuantOptimize(
        const DynamicDualLevelMxQuantOptimizeTilingData* tilingData, TPipe* pipe)
        : tilingData_(tilingData), pipe_(pipe){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR smooth_scale, GM_ADDR y, GM_ADDR level0_scale, GM_ADDR level1_scale);
    __aicore__ inline void Process();

private:
    __aicore__ inline void InitParams();
    __aicore__ inline void ProcessOneLoop(
        int64_t xGmAddr, int64_t smoothScaleGmAddr, int64_t level0ScaleGmAddr, int64_t level1ScaleGmAddr,
        int64_t blockSize_, int64_t blockNum);
    __aicore__ inline void CopyOut(
        int64_t yGmAddr, int64_t level0ScaleGmAddr, int64_t level1ScaleGmAddr, int64_t outBlockLen, int64_t outBurst);
    __aicore__ inline void CopyIn(int64_t xGmAddr, int64_t inBlockLen, int64_t inBurst);
    __aicore__ inline void CopySmoothScale(int64_t smoothScaleGmOffset, int64_t dataLen);
    __aicore__ inline void ComputeAll(int64_t dataLen, int64_t inBurst);
    __simd_vf__ inline void ComputesmoothX(
        int64_t loopNum1, int64_t loopNum2, __ubuf__ xDtype* xUbAddr, __ubuf__ xDtype* smoothScaleUbAddr);
    __simd_vf__ inline void ComputeMxTmpMax(
        int64_t loopNum, __ubuf__ xDtype* xUbAddr, __ubuf__ xDtype* tmpMaxUbAddr, __ubuf__ xDtype* smoothScaleUbAddr);
    __simd_vf__ inline void ComputeTmpBlockScale(
        int64_t loopNum, __ubuf__ float* level0ScaleReciprocalUbAddr, __ubuf__ xDtype* tmpMaxUbAddr,
        __ubuf__ float* level0ScaleUbAddr, __ubuf__ xDtype* tmpLevel0MaxUbAddr);
    __simd_vf__ inline void ComputeMxScale(
        int64_t loopNum, __ubuf__ float* level0ScaleReciprocalUbAddr, __ubuf__ xDtype* tmpMaxUbAddr,
        __ubuf__ uint8_t* level1ScaleUbAddr, __ubuf__ float* level1ScaleReciprocalUbAddr);
    __simd_vf__ inline void ComputeMxScaleDynamicDtypeRange(
        int64_t loopNum, __ubuf__ float* level0ScaleReciprocalUbAddr, __ubuf__ xDtype* tmpMaxUbAddr,
        __ubuf__ uint8_t* level1ScaleUbAddr, __ubuf__ float* level1ScaleReciprocalUbAddr);
    __simd_vf__ inline void ComputeMxScalecuBLAS(
        int64_t loopNum, __ubuf__ float* level0ScaleReciprocalUbAddr, __ubuf__ xDtype* tmpMaxUbAddr,
        __ubuf__ uint8_t* level1ScaleUbAddr, __ubuf__ float* level1ScaleReciprocalUbAddr);
    __simd_vf__ inline void ComputeY(
        int64_t loopNum, __ubuf__ xDtype* xUbAddr, __ubuf__ uint8_t* yAddr, __ubuf__ float* level1ScaleReciprocalUbAddr,
        __ubuf__ xDtype* smoothScaleUbAddr);
    __simd_callee__ inline void ComputeFP4FromHalf(MicroAPI::RegTensor<float>& Reg);

protected:
    static constexpr MicroAPI::CastTrait castTraitXdtypetoFp32Zero = {
        MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN, MicroAPI::MaskMergeMode::ZEROING,
        AscendC::RoundMode::UNKNOWN};
    static constexpr MicroAPI::CastTrait castTraitXdtypetoFp32One = {
        MicroAPI::RegLayout::ONE, MicroAPI::SatMode::UNKNOWN, MicroAPI::MaskMergeMode::ZEROING,
        AscendC::RoundMode::UNKNOWN};
    static constexpr MicroAPI::CastTrait castTraitHalf2BF16 = {
        MicroAPI::RegLayout::UNKNOWN, MicroAPI::SatMode::UNKNOWN, MicroAPI::MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_TRUNC};
    static constexpr MicroAPI::CastTrait castTraitBF16toFp4Zero = {
        MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT, MicroAPI::MaskMergeMode::ZEROING, roundMode};
    static constexpr MicroAPI::CastTrait castTraitBF16toFp4Two = {
        MicroAPI::RegLayout::TWO, MicroAPI::SatMode::SAT, MicroAPI::MaskMergeMode::ZEROING, roundMode};
    static constexpr MicroAPI::CastTrait castTraitZeroFp32toBF16 = {
        MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT, MicroAPI::MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT};
    static constexpr MicroAPI::CastTrait castTraitOneFp32toBF16 = {
        MicroAPI::RegLayout::ONE, MicroAPI::SatMode::NO_SAT, MicroAPI::MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT};
    static constexpr MicroAPI::CastTrait castTraitCublsHalf2Bf16 = {
        MicroAPI::RegLayout::UNKNOWN, MicroAPI::SatMode::UNKNOWN, MicroAPI::MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT};

private:
    // tiling data
    const DynamicDualLevelMxQuantOptimizeTilingData* tilingData_;

    // pipe & queue & buf
    TPipe* pipe_;
    TQue<QuePosition::VECIN, DB_BUFFER> inQueue;
    TQue<QuePosition::VECIN, DB_BUFFER> smoothScaleQueue;
    TQue<QuePosition::VECOUT, DB_BUFFER> outQueue;
    TQue<QuePosition::VECOUT, DB_BUFFER> outScaleQueue;
    TBuf<TPosition::VECCALC> tmpMaxBuf;
    TBuf<TPosition::VECCALC> tmpLevel0MaxBuf;
    TBuf<TPosition::VECCALC> tmpScaleBuf;
    TBuf<TPosition::VECCALC> level1ScaleReciprocalBuf;

    // gm
    GlobalTensor<xDtype> xGm_;
    GlobalTensor<xDtype> smoothScaleGm_;
    GlobalTensor<uint8_t> yGm_;
    GlobalTensor<float> level0ScaleGm_;
    GlobalTensor<uint8_t> level1ScaleGm_;

    int64_t blockIdx_ = 0;
    int64_t ubFactor_ = 0;
    int64_t level0BlockSize_ = 0;
    int64_t level1BlockSize_ = 0;
    int64_t blockSize_ = 0;
    int64_t rowSize_ = 0;
    int64_t colSize_ = 0;
    int32_t colSizeHalf_ = 0;
    int64_t normalTileBlockNum_ = 0;
    int64_t tailTileBlockNum_ = 0;
    int64_t normalTileLoopNum_ = 0;
    int64_t tailTileLoopNum_ = 0;
    int64_t normalCoreNum_ = 0;
    int64_t tailCoreTailBlockSize_ = 0;
    int64_t curTileBlockNum_ = 0;
    int64_t curTileLoopNum_ = 0;
    int64_t totalTaskNum_ = 0;
    int64_t usedCoreNum_ = 0;
    int64_t normalTileSize_ = 0;
    int64_t tailTileSize_ = 0;

    int64_t xBufferSize_ = 0;
    int64_t smoothScaleBufferSize_ = 0;
    int64_t yBufferSize_ = 0;
    int64_t level0ScaleBufferSize_ = 0;
    int64_t level1ScaleBufferSize_ = 0;
    int64_t tmpMaxBufferSize_ = 0;
    int64_t tmpLevel0MaxBufferSize_ = 0;
    int64_t tmpScaleBufferSize_ = 0;
    int64_t level1ScaleReciprocalBufferSize_ = 0;

    float invDstTypeMax_ = 0.0f;
    float dstTypeMax_ = 0.0f;
    uint16_t subValueBit_ = 0;

    static constexpr int64_t vlForHalfNumber_ = platform::GetVRegSize() / sizeof(uint16_t);
    static constexpr int64_t vlForFloatNumber_ = platform::GetVRegSize() / sizeof(uint32_t);
    static constexpr int64_t UBBlockSize_ = platform::GetUbBlockSize();
};

template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale, int64_t dstType, uint64_t scaleAlg>
__aicore__ inline void DynamicDualLevelMxQuantOptimize<xDtype, roundMode, needSmoothScale, dstType, scaleAlg>::Init(
    GM_ADDR x, GM_ADDR smooth_scale, GM_ADDR y, GM_ADDR level0Scale, GM_ADDR level1Scale)
{
#if (__NPU_ARCH__ == 3510)
    AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
#endif
    // init block params
    InitParams();

    xGm_.SetGlobalBuffer((__gm__ xDtype*)(x));
    smoothScaleGm_.SetGlobalBuffer((__gm__ xDtype*)(smooth_scale));
    yGm_.SetGlobalBuffer((__gm__ uint8_t*)(y));
    level0ScaleGm_.SetGlobalBuffer((__gm__ float*)(level0Scale));
    level1ScaleGm_.SetGlobalBuffer((__gm__ uint8_t*)(level1Scale));

    xBufferSize_ = ubFactor_ * level0BlockSize_ * DIGIT_64 * sizeof(xDtype);
    smoothScaleBufferSize_ = ubFactor_ * DIGIT_40 * level0BlockSize_ * sizeof(xDtype);
    // y 为fp4_e2m1, 两个元素看成一个uint8搬出
    yBufferSize_ = ubFactor_ * level0BlockSize_ * DIGIT_64 / DIGIT_TWO;

    level0ScaleBufferSize_ = ubFactor_ * DIGIT_64 * sizeof(uint32_t);
    level1ScaleBufferSize_ = ubFactor_ * DIGIT_64 * level0BlockSize_ / level1BlockSize_;

    tmpMaxBufferSize_ = ubFactor_ * DIGIT_64 * level0BlockSize_ / level1BlockSize_ * sizeof(xDtype);
    tmpLevel0MaxBufferSize_ = ubFactor_ * DIGIT_64 * sizeof(xDtype);
    tmpScaleBufferSize_ = ubFactor_ * DIGIT_64 * level0BlockSize_ / level1BlockSize_ * sizeof(uint32_t);
    level1ScaleReciprocalBufferSize_ = ubFactor_ * DIGIT_64 * level0BlockSize_ / level1BlockSize_ * sizeof(uint32_t);

    pipe_->InitBuffer(inQueue, DB_BUFFER, xBufferSize_);
    if constexpr (needSmoothScale) {
        pipe_->InitBuffer(smoothScaleQueue, DB_BUFFER, smoothScaleBufferSize_);
    }
    pipe_->InitBuffer(outQueue, DB_BUFFER, yBufferSize_);
    pipe_->InitBuffer(outScaleQueue, DB_BUFFER, level0ScaleBufferSize_ + level1ScaleBufferSize_);
    pipe_->InitBuffer(tmpMaxBuf, tmpMaxBufferSize_);
    pipe_->InitBuffer(tmpLevel0MaxBuf, tmpLevel0MaxBufferSize_);
    pipe_->InitBuffer(tmpScaleBuf, tmpScaleBufferSize_);
    pipe_->InitBuffer(level1ScaleReciprocalBuf, level1ScaleReciprocalBufferSize_);
}

template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale, int64_t dstType, uint64_t scaleAlg>
__aicore__ inline void
DynamicDualLevelMxQuantOptimize<xDtype, roundMode, needSmoothScale, dstType, scaleAlg>::InitParams()
{
    blockIdx_ = GetBlockIdx();
    usedCoreNum_ = tilingData_->usedCoreNum;
    // ub 计算长度
    ubFactor_ = tilingData_->ubFactor;
    // 量化基本块大小 1*512
    level0BlockSize_ = tilingData_->level0BlockSize;
    level1BlockSize_ = tilingData_->level1BlockSize;
    blockSize_ = tilingData_->blockSize;
    // 行、列方向大小
    rowSize_ = tilingData_->rowSize;
    colSize_ = tilingData_->colSize;
    colSizeHalf_ = static_cast<int32_t>(colSize_ / 2);
    // 核内切分的基本块数
    normalTileBlockNum_ = tilingData_->normalTileBlockNum;
    tailTileBlockNum_ = tilingData_->tailTileBlockNum;
    // 核内ub循环次数
    normalTileLoopNum_ = tilingData_->normalTileLoopNum;
    tailTileLoopNum_ = tilingData_->tailTileLoopNum;
    normalCoreNum_ = tilingData_->normalCoreNum;
    tailCoreTailBlockSize_ = tilingData_->tailCoreTailBlockSize;
    totalTaskNum_ = tilingData_->totalTaskNum;
    normalTileSize_ = tilingData_->normalTileSize;
    tailTileSize_ = tilingData_->tailTileSize;

    if (blockIdx_ >= normalCoreNum_) {
        curTileBlockNum_ = tailTileBlockNum_;
        curTileLoopNum_ = tailTileLoopNum_;

    } else {
        curTileBlockNum_ = normalTileBlockNum_;
        curTileLoopNum_ = normalTileLoopNum_;
    }

    invDstTypeMax_ = tilingData_->invDstTypeMax;
    dstTypeMax_ = tilingData_->dstTypeMax;

    if (dstTypeMax_ == FLOAT_SIX) {
        subValueBit_ = ONE_BIT_FOR_E2M1_MANTISSA;
    } else if (dstTypeMax_ == FLOAT_SEVEN) {
        subValueBit_ = TWO_BIT_FOR_E2M1_MANTISSA;
    } else if (dstTypeMax_ == FLOAT_ONE_POINT_EIGHT_SEVEN_FIVE) {
        subValueBit_ = BIT_FOR_E1M2_MANTISSA;
    }
}

template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale, int64_t dstType, uint64_t scaleAlg>
__aicore__ inline void DynamicDualLevelMxQuantOptimize<xDtype, roundMode, needSmoothScale, dstType, scaleAlg>::Process()
{
    if (blockIdx_ >= tilingData_->usedCoreNum) {
        return;
    }

    // 每个ub处理多少个512，只有尾核尾块需要特殊处理
    int64_t blockNum = DIGIT_64;
    int64_t xGmOffset = 0;
    int64_t level0ScaleGmOffset = 0;
    int64_t level1ScaleGmOffset = 0;
    int64_t smoothScaleGmOffset = 0;

    for (int64_t i = blockIdx_; i < totalTaskNum_; i += usedCoreNum_) {
        xGmOffset = i * DIGIT_64 * blockSize_;
        level0ScaleGmOffset = i * DIGIT_64;
        level1ScaleGmOffset = i * DIGIT_64 * blockSize_ / level1BlockSize_;
        smoothScaleGmOffset = xGmOffset % colSize_;
        if (i == totalTaskNum_ - 1) {
            blockNum = tailCoreTailBlockSize_ == 0 ? DIGIT_64 : tailCoreTailBlockSize_ / blockSize_;
        }
        ProcessOneLoop(xGmOffset, smoothScaleGmOffset, level0ScaleGmOffset, level1ScaleGmOffset, blockSize_, blockNum);
    }
}

template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale, int64_t dstType, uint64_t scaleAlg>
__aicore__ inline void
DynamicDualLevelMxQuantOptimize<xDtype, roundMode, needSmoothScale, dstType, scaleAlg>::ProcessOneLoop(
    int64_t xGmAddr, int64_t smoothScaleGmAddr, int64_t level0ScaleGmAddr, int64_t level1ScaleGmAddr, int64_t blockSize,
    int64_t blockNum)
{
    CopyIn(xGmAddr, blockSize, blockNum);
    if constexpr (needSmoothScale) {
        CopySmoothScale(smoothScaleGmAddr, colSize_);
    }
    ComputeAll(blockSize, blockNum);
    CopyOut(xGmAddr, level0ScaleGmAddr, level1ScaleGmAddr, blockSize, blockNum);
}

template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale, int64_t dstType, uint64_t scaleAlg>
__aicore__ inline void DynamicDualLevelMxQuantOptimize<xDtype, roundMode, needSmoothScale, dstType, scaleAlg>::CopyIn(
    int64_t xGmAddr, int64_t dataLen, int64_t inBurst)
{
    DataCopyExtParams copyInParams = {
        static_cast<uint16_t>(inBurst), static_cast<uint32_t>(dataLen * sizeof(xDtype)), static_cast<uint32_t>(0),
        static_cast<uint32_t>(0), static_cast<uint32_t>(0)};
    DataCopyPadExtParams<xDtype> padParams{false, 0, static_cast<uint8_t>(0), 0};

    LocalTensor<xDtype> xLocal = inQueue.AllocTensor<xDtype>();
    if (inBurst != DIGIT_64) {
        Duplicate<xDtype>(xLocal, static_cast<xDtype>(0), level0BlockSize_ * DIGIT_64);
        event_t eventIDVToMTE2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
        SetFlag<HardEvent::V_MTE2>(eventIDVToMTE2);
        WaitFlag<HardEvent::V_MTE2>(eventIDVToMTE2);
    }
    DataCopyPad(xLocal, xGm_[xGmAddr], copyInParams, padParams);
    inQueue.EnQue(xLocal);
}

template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale, int64_t dstType, uint64_t scaleAlg>
__aicore__ inline void
DynamicDualLevelMxQuantOptimize<xDtype, roundMode, needSmoothScale, dstType, scaleAlg>::CopySmoothScale(
    int64_t smoothScaleGmOffset, int64_t dataLen)
{
    // smoothscale 计算的时候，偏移不是从0开始，需要从中间开始，搬后前两部分
    DataCopyExtParams copyInParams1 = {
        static_cast<uint16_t>(1), static_cast<uint32_t>((dataLen - smoothScaleGmOffset) * sizeof(xDtype)),
        static_cast<uint32_t>(0), static_cast<uint32_t>(0), static_cast<uint32_t>(0)};
    DataCopyExtParams copyInParams2 = {
        static_cast<uint16_t>(1), static_cast<uint32_t>(smoothScaleGmOffset * sizeof(xDtype)), static_cast<uint32_t>(0),
        static_cast<uint32_t>(0), static_cast<uint32_t>(0)};
    DataCopyPadExtParams<xDtype> padParams{false, 0, static_cast<uint8_t>(0), 0};

    LocalTensor<xDtype> smoothScaleLocal = smoothScaleQueue.AllocTensor<xDtype>();
    DataCopyPad(smoothScaleLocal, smoothScaleGm_[smoothScaleGmOffset], copyInParams1, padParams);
    DataCopyPad(smoothScaleLocal[dataLen - smoothScaleGmOffset], smoothScaleGm_[0], copyInParams2, padParams);

    smoothScaleQueue.EnQue(smoothScaleLocal);
}

template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale, int64_t dstType, uint64_t scaleAlg>
__aicore__ inline void
DynamicDualLevelMxQuantOptimize<xDtype, roundMode, needSmoothScale, dstType, scaleAlg>::ComputeAll(
    int64_t dataLen, int64_t inBurst)
{
    LocalTensor<xDtype> x = inQueue.DeQue<xDtype>();
    LocalTensor<xDtype> smoothScale;
    if constexpr (needSmoothScale) {
        smoothScale = smoothScaleQueue.DeQue<xDtype>();
    }
    LocalTensor<uint8_t> outScale = outScaleQueue.AllocTensor<uint8_t>();
    LocalTensor<float> level0Scale = outScale.ReinterpretCast<float>();
    LocalTensor<uint8_t> level1Scale = outScale[level0ScaleBufferSize_];
    LocalTensor<uint8_t> y = outQueue.AllocTensor<uint8_t>();
    LocalTensor<xDtype> tmpMax = tmpMaxBuf.Get<xDtype>();
    LocalTensor<xDtype> tmpLevel0Max = tmpLevel0MaxBuf.Get<xDtype>();
    LocalTensor<float> tmpScale = tmpScaleBuf.Get<float>();
    LocalTensor<float> level1ScaleReciprocal = level1ScaleReciprocalBuf.Get<float>();

    auto xUbAddr = (__ubuf__ xDtype*)x.GetPhyAddr();
    auto yUbAddr = (__ubuf__ uint8_t*)y.GetPhyAddr();
    auto level0ScaleUbAddr = (__ubuf__ float*)level0Scale.GetPhyAddr();
    auto level1ScaleUbAddr = (__ubuf__ uint8_t*)level1Scale.GetPhyAddr();
    auto tmpMaxUbAddr = (__ubuf__ xDtype*)tmpMax.GetPhyAddr();
    auto tmpLevel0MaxUbAddr = (__ubuf__ xDtype*)tmpLevel0Max.GetPhyAddr();
    auto level0ScaleReciprocalUbAddr = (__ubuf__ float*)tmpScale.GetPhyAddr();
    auto level1ScaleReciprocalUbAddr = (__ubuf__ float*)level1ScaleReciprocal.GetPhyAddr();
    __ubuf__ xDtype* smoothScaleUbAddr{};
    if constexpr (needSmoothScale) {
        smoothScaleUbAddr = (__ubuf__ xDtype*)smoothScale.GetPhyAddr();
    }
    if constexpr (needSmoothScale) {
        int32_t loopnum1 = 64 * 512 / colSize_;
        int32_t normLoopNum = colSize_ / 512;
        int32_t tailLoopNum = (64 * 512 % colSize_) / 512;
        ComputesmoothX(loopnum1, normLoopNum, xUbAddr, smoothScaleUbAddr);
        if (tailLoopNum != 0) {
            ComputesmoothX(1, tailLoopNum, xUbAddr + loopnum1 * normLoopNum * 512, smoothScaleUbAddr);
        }
    }

    ComputeMxTmpMax(inBurst, xUbAddr, tmpMaxUbAddr, smoothScaleUbAddr);

    ComputeTmpBlockScale(inBurst, level0ScaleReciprocalUbAddr, tmpMaxUbAddr, level0ScaleUbAddr, tmpLevel0MaxUbAddr);

    if constexpr (scaleAlg == TPL_SCALE_ALG_0) {
        ComputeMxScale(
            inBurst, level0ScaleReciprocalUbAddr, tmpMaxUbAddr, level1ScaleUbAddr, level1ScaleReciprocalUbAddr);
    } else if constexpr (scaleAlg == TPL_SCALE_ALG_2) {
        if (dstTypeMax_ == FLOAT_SIX || dstTypeMax_ == FLOAT_SEVEN || dstTypeMax_ == FLOAT_ONE_POINT_EIGHT_SEVEN_FIVE) {
            ComputeMxScaleDynamicDtypeRange(
                inBurst, level0ScaleReciprocalUbAddr, tmpMaxUbAddr, level1ScaleUbAddr, level1ScaleReciprocalUbAddr);
        } else {
            ComputeMxScalecuBLAS(
                inBurst, level0ScaleReciprocalUbAddr, tmpMaxUbAddr, level1ScaleUbAddr, level1ScaleReciprocalUbAddr);
        }
    }

    ComputeY(inBurst, xUbAddr, yUbAddr, level1ScaleReciprocalUbAddr, smoothScaleUbAddr);
    outScaleQueue.EnQue(outScale);
    outQueue.EnQue(y);
    inQueue.FreeTensor(x);
    if constexpr (needSmoothScale) {
        smoothScaleQueue.FreeTensor(smoothScale);
    }
}

template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale, int64_t dstType, uint64_t scaleAlg>
__simd_vf__ inline void
DynamicDualLevelMxQuantOptimize<xDtype, roundMode, needSmoothScale, dstType, scaleAlg>::ComputesmoothX(
    int64_t loopNum1, int64_t loopNum2, __ubuf__ xDtype* xUbAddr, __ubuf__ xDtype* smoothScaleUbAddr)
{
    MicroAPI::RegTensor<xDtype> x1, x2, x3, x4;
    MicroAPI::RegTensor<xDtype> smoothScale1, smoothScale2, smoothScale3, smoothScale4;
    MicroAPI::MaskReg maskAll16 = MicroAPI::CreateMask<uint16_t, MicroAPI::MaskPattern::ALL>();

    for (uint16_t i = 0; i < static_cast<uint16_t>(loopNum1); i++) {
        for (uint16_t j = 0; j < static_cast<uint16_t>(loopNum2); j++) {
            MicroAPI::DataCopy<xDtype, MicroAPI::LoadDist::DIST_DINTLV_B16>(
                x1, x2, xUbAddr + (i * 2 * loopNum2 + j * 2) * DIGIT_256);
            MicroAPI::DataCopy<xDtype, MicroAPI::LoadDist::DIST_DINTLV_B16>(
                x3, x4, xUbAddr + (i * 2 * loopNum2 + j * 2 + 1) * DIGIT_256);

            MicroAPI::DataCopy<xDtype, MicroAPI::LoadDist::DIST_DINTLV_B16>(
                smoothScale1, smoothScale2, smoothScaleUbAddr + ((j * 2) * DIGIT_256));
            MicroAPI::DataCopy<xDtype, MicroAPI::LoadDist::DIST_DINTLV_B16>(
                smoothScale3, smoothScale4, smoothScaleUbAddr + ((j * 2 + 1) * DIGIT_256));
            MicroAPI::Mul(x1, x1, smoothScale1, maskAll16);
            MicroAPI::Mul(x2, x2, smoothScale2, maskAll16);
            MicroAPI::Mul(x3, x3, smoothScale3, maskAll16);
            MicroAPI::Mul(x4, x4, smoothScale4, maskAll16);

            MicroAPI::DataCopy<xDtype, MicroAPI::StoreDist::DIST_INTLV_B16>(
                xUbAddr + (i * 2 * loopNum2 + j * 2) * DIGIT_256, x1, x2, maskAll16);
            MicroAPI::DataCopy<xDtype, MicroAPI::StoreDist::DIST_INTLV_B16>(
                xUbAddr + (i * 2 * loopNum2 + j * 2 + 1) * DIGIT_256, x3, x4, maskAll16);
        }
    }
}

template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale, int64_t dstType, uint64_t scaleAlg>
__simd_vf__ inline void
DynamicDualLevelMxQuantOptimize<xDtype, roundMode, needSmoothScale, dstType, scaleAlg>::ComputeMxTmpMax(
    int64_t loopNum, __ubuf__ xDtype* xUbAddr, __ubuf__ xDtype* tmpMaxUbAddr, __ubuf__ xDtype* smoothScaleUbAddr)
{
    __ubuf__ xDtype* tmpMaxAddr = tmpMaxUbAddr;
    MicroAPI::RegTensor<uint16_t> vregZero;
    MicroAPI::RegTensor<uint16_t> absForX;
    MicroAPI::RegTensor<xDtype> x1, x2, x3, x4;
    MicroAPI::RegTensor<xDtype> smoothScale1, smoothScale2, smoothScale3, smoothScale4;
    AscendC::MicroAPI::UnalignReg u1;

    MicroAPI::MaskReg maskAll8 = MicroAPI::CreateMask<uint8_t, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg maskAll16 = MicroAPI::CreateMask<uint16_t, MicroAPI::MaskPattern::ALL>();

    MicroAPI::Duplicate(vregZero, 0);
    MicroAPI::Duplicate(absForX, ABS_FOR_UINT16);

    for (uint16_t i = 0; i < 64; i++) {
        MicroAPI::DataCopy<xDtype, MicroAPI::LoadDist::DIST_DINTLV_B16>(x1, x2, xUbAddr + (i * 2) * DIGIT_256);
        MicroAPI::DataCopy<xDtype, MicroAPI::LoadDist::DIST_DINTLV_B16>(x3, x4, xUbAddr + (i * 2 + 1) * DIGIT_256);

        MicroAPI::And(
            (MicroAPI::RegTensor<uint16_t>&)x1, (AscendC::MicroAPI::RegTensor<uint16_t>&)x1, absForX, maskAll16);
        MicroAPI::And(
            (MicroAPI::RegTensor<uint16_t>&)x2, (AscendC::MicroAPI::RegTensor<uint16_t>&)x2, absForX, maskAll16);
        MicroAPI::And(
            (MicroAPI::RegTensor<uint16_t>&)x3, (AscendC::MicroAPI::RegTensor<uint16_t>&)x3, absForX, maskAll16);
        MicroAPI::And(
            (MicroAPI::RegTensor<uint16_t>&)x4, (AscendC::MicroAPI::RegTensor<uint16_t>&)x4, absForX, maskAll16);

        MicroAPI::Max(
            (MicroAPI::RegTensor<uint16_t>&)x1, (MicroAPI::RegTensor<uint16_t>&)x1, (MicroAPI::RegTensor<uint16_t>&)x2,
            maskAll16);
        MicroAPI::Max(
            (MicroAPI::RegTensor<uint16_t>&)x3, (MicroAPI::RegTensor<uint16_t>&)x3, (MicroAPI::RegTensor<uint16_t>&)x4,
            maskAll16);

        AscendC::MicroAPI::ReduceMaxWithDataBlock(
            (MicroAPI::RegTensor<uint16_t>&)x1, (MicroAPI::RegTensor<uint16_t>&)x1, maskAll8);
        AscendC::MicroAPI::ReduceMaxWithDataBlock(
            (MicroAPI::RegTensor<uint16_t>&)x3, (MicroAPI::RegTensor<uint16_t>&)x3, maskAll8);

        AscendC::MicroAPI::DataCopyUnAlign<xDtype, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            tmpMaxAddr, x1, u1, 8);
        AscendC::MicroAPI::DataCopyUnAlign<xDtype, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            tmpMaxAddr, x3, u1, 8);
    }
    AscendC::MicroAPI::DataCopyUnAlignPost(tmpMaxAddr, u1, 0);
}

template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale, int64_t dstType, uint64_t scaleAlg>
__simd_vf__ inline void
DynamicDualLevelMxQuantOptimize<xDtype, roundMode, needSmoothScale, dstType, scaleAlg>::ComputeTmpBlockScale(
    int64_t loopNum, __ubuf__ float* level0ScaleReciprocalUbAddr, __ubuf__ xDtype* tmpMaxUbAddr,
    __ubuf__ float* level0ScaleUbAddr, __ubuf__ xDtype* tmpLevel0MaxUbAddr)
{
    __ubuf__ xDtype* tmpLevel0ScaleMaxAddr = tmpLevel0MaxUbAddr;
    MicroAPI::RegTensor<xDtype> scaleMax1, scaleMax2;
    MicroAPI::RegTensor<float> level0Scale, vregOne, vregTmp;
    MicroAPI::RegTensor<uint16_t> vregZero;
    MicroAPI::RegTensor<float> yMaxExp;
    MicroAPI::RegTensor<uint32_t> invalidData;
    AscendC::MicroAPI::UnalignReg u1;

    MicroAPI::Duplicate(vregZero, 0);
    MicroAPI::Duplicate(vregOne, (float)1.0);
    if constexpr (dstType == TPL_DST_TYPE_FP4E2M1) {
        MicroAPI::Duplicate(yMaxExp, FP4_E2M1_MAX);
    } else {
        MicroAPI::Duplicate(yMaxExp, FP4_E1M2_MAX);
    }
    MicroAPI::Duplicate(invalidData, INVALID_FOR_FP32);

    MicroAPI::MaskReg maskAll8 = MicroAPI::CreateMask<uint8_t, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg maskAll16 = MicroAPI::CreateMask<uint16_t, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg infMask, invalidDataMask;

    for (uint16_t i = 0; i < 4; i++) {
        MicroAPI::DataCopy(scaleMax1, tmpMaxUbAddr + (i * 2) * DIGIT_128);
        MicroAPI::DataCopy(scaleMax2, tmpMaxUbAddr + (i * 2 + 1) * DIGIT_128);

        AscendC::MicroAPI::ReduceMaxWithDataBlock(
            (MicroAPI::RegTensor<uint16_t>&)scaleMax1, (MicroAPI::RegTensor<uint16_t>&)scaleMax1, maskAll8);
        AscendC::MicroAPI::ReduceMaxWithDataBlock(
            (MicroAPI::RegTensor<uint16_t>&)scaleMax2, (MicroAPI::RegTensor<uint16_t>&)scaleMax2, maskAll8);

        AscendC::MicroAPI::DataCopyUnAlign<xDtype, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            tmpLevel0ScaleMaxAddr, scaleMax1, u1, 8);
        AscendC::MicroAPI::DataCopyUnAlign<xDtype, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            tmpLevel0ScaleMaxAddr, scaleMax2, u1, 8);
    }
    AscendC::MicroAPI::DataCopyUnAlignPost(tmpLevel0ScaleMaxAddr, u1, 0);

    AscendC::MicroAPI::LocalMemBar<AscendC::MicroAPI::MemType::VEC_STORE, AscendC::MicroAPI::MemType::VEC_LOAD>();

    MicroAPI::DataCopy((MicroAPI::RegTensor<xDtype>&)level0Scale, tmpLevel0MaxUbAddr);
    MicroAPI::Interleave(
        (MicroAPI::RegTensor<uint16_t>&)level0Scale, (MicroAPI::RegTensor<uint16_t>&)vregTmp,
        (MicroAPI::RegTensor<uint16_t>&)vregZero, (MicroAPI::RegTensor<uint16_t>&)level0Scale);

    if constexpr (IsSameType<xDtype, half>::value) {
        MicroAPI::Cast<float, xDtype, castTraitXdtypetoFp32One>(
            level0Scale, (AscendC::MicroAPI::RegTensor<xDtype>&)level0Scale, maskAll16);
    }

    MicroAPI::Mul(level0Scale, level0Scale, (AscendC::MicroAPI::RegTensor<float>&)yMaxExp, maskAll8);

    // 当level0_scale是subnormal和0时，直接赋0
    MicroAPI::Compare<uint32_t, CMPMODE::GE>(
        invalidDataMask, (AscendC::MicroAPI::RegTensor<uint32_t>&)level0Scale, invalidData, maskAll8);
    MicroAPI::Select<float>(
        level0Scale, level0Scale, (AscendC::MicroAPI::RegTensor<float>&)(vregZero), invalidDataMask);

    // 搬出level0scale
    MicroAPI::DataCopy(level0ScaleUbAddr, level0Scale, maskAll8);
    // 1/scale0
    MicroAPI::Div(level0Scale, vregOne, level0Scale, invalidDataMask);

    MicroAPI::DataCopy(level0ScaleReciprocalUbAddr, level0Scale, maskAll8);
}

template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale, int64_t dstType, uint64_t scaleAlg>
__simd_vf__ inline void
DynamicDualLevelMxQuantOptimize<xDtype, roundMode, needSmoothScale, dstType, scaleAlg>::ComputeMxScale(
    int64_t loopNum, __ubuf__ float* level0ScaleReciprocalUbAddr, __ubuf__ xDtype* tmpMaxUbAddr,
    __ubuf__ uint8_t* level1ScaleUbAddr, __ubuf__ float* level1ScaleReciprocalUbAddr)
{
    MicroAPI::RegTensor<float> mxMax1, mxMax2, mxMax3, mxMax4, level0ReciprocalScale1, level0ReciprocalScale2,
        level0ReciprocalScale3, level0ReciprocalScale4;
    MicroAPI::RegTensor<xDtype> mxTmp1, mxTmp2;
    MicroAPI::RegTensor<uint16_t> vregZero;
    MicroAPI::RegTensor<float> vregOne;
    MicroAPI::RegTensor<uint16_t> vregInf;
    MicroAPI::RegTensor<uint8_t> yMaxExp;
    MicroAPI::RegTensor<uint8_t> vreg254;
    MicroAPI::RegTensor<uint8_t> vreg255;

    AscendC::MicroAPI::UnalignReg u1;

    MicroAPI::Duplicate(vregZero, 0);
    MicroAPI::Duplicate(vregOne, (float)1.0);
    if constexpr (dstType == TPL_DST_TYPE_FP4E2M1) {
        MicroAPI::Duplicate(yMaxExp, FP4_E2M1_MAX_EXP);
    } else {
        MicroAPI::Duplicate(yMaxExp, FP4_E1M2_MAX_EXP);
    }
    MicroAPI::Duplicate(vregInf, NAN_FOR_FP16);
    MicroAPI::Duplicate(vreg254, (uint8_t)254);
    MicroAPI::Duplicate(vreg255, (uint8_t)0xff);

    MicroAPI::MaskReg maskAll8 = MicroAPI::CreateMask<uint8_t, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg maskAll16 = MicroAPI::CreateMask<uint16_t, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg subnormMask, invalidDataMask, infMask;

    for (uint16_t i = 0; i < 4; i++) {
        MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_E2B_B32>(
            level0ReciprocalScale1, level0ScaleReciprocalUbAddr + i * 16 + 0);
        MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_E2B_B32>(
            level0ReciprocalScale3, level0ScaleReciprocalUbAddr + i * 16 + 8);

        // 一个512算出一个level0,16个mxMax,E2B_B32只能将一个level0扩展成8个,所以需要自身Interleave扩展成16
        MicroAPI::Interleave(
            level0ReciprocalScale1, level0ReciprocalScale2, level0ReciprocalScale1, level0ReciprocalScale1);
        MicroAPI::Interleave(
            level0ReciprocalScale3, level0ReciprocalScale4, level0ReciprocalScale3, level0ReciprocalScale3);

        // 搬入mxMax
        MicroAPI::DataCopy(mxTmp1, tmpMaxUbAddr + (i * 2) * DIGIT_128);
        MicroAPI::DataCopy(mxTmp2, tmpMaxUbAddr + (i * 2 + 1) * DIGIT_128);

        MicroAPI::Interleave(
            (AscendC::MicroAPI::RegTensor<uint16_t>&)mxMax1, (AscendC::MicroAPI::RegTensor<uint16_t>&)mxMax2, vregZero,
            (AscendC::MicroAPI::RegTensor<uint16_t>&)mxTmp1);
        MicroAPI::Interleave(
            (AscendC::MicroAPI::RegTensor<uint16_t>&)mxMax3, (AscendC::MicroAPI::RegTensor<uint16_t>&)mxMax4, vregZero,
            (AscendC::MicroAPI::RegTensor<uint16_t>&)mxTmp2);

        // todo可以改合并
        if constexpr (IsSameType<xDtype, half>::value) {
            MicroAPI::Cast<float, xDtype, castTraitXdtypetoFp32One>(
                mxMax1, (AscendC::MicroAPI::RegTensor<xDtype>&)mxMax1, maskAll16);
            MicroAPI::Cast<float, xDtype, castTraitXdtypetoFp32One>(
                mxMax2, (AscendC::MicroAPI::RegTensor<xDtype>&)mxMax2, maskAll16);
            MicroAPI::Cast<float, xDtype, castTraitXdtypetoFp32One>(
                mxMax3, (AscendC::MicroAPI::RegTensor<xDtype>&)mxMax3, maskAll16);
            MicroAPI::Cast<float, xDtype, castTraitXdtypetoFp32One>(
                mxMax4, (AscendC::MicroAPI::RegTensor<xDtype>&)mxMax4, maskAll16);
        }

        MicroAPI::Mul(mxMax1, mxMax1, level0ReciprocalScale1, maskAll8);
        MicroAPI::Mul(mxMax2, mxMax2, level0ReciprocalScale2, maskAll8);
        MicroAPI::Mul(mxMax3, mxMax3, level0ReciprocalScale3, maskAll8);
        MicroAPI::Mul(mxMax4, mxMax4, level0ReciprocalScale4, maskAll8);

        MicroAPI::ShiftRights(
            (AscendC::MicroAPI::RegTensor<uint32_t>&)mxMax1, (AscendC::MicroAPI::RegTensor<uint32_t>&)mxMax1,
            SHR_NUM_FOR_FP32, maskAll16);
        MicroAPI::ShiftRights(
            (AscendC::MicroAPI::RegTensor<uint32_t>&)mxMax2, (AscendC::MicroAPI::RegTensor<uint32_t>&)mxMax2,
            SHR_NUM_FOR_FP32, maskAll16);
        MicroAPI::ShiftRights(
            (AscendC::MicroAPI::RegTensor<uint32_t>&)mxMax3, (AscendC::MicroAPI::RegTensor<uint32_t>&)mxMax3,
            SHR_NUM_FOR_FP32, maskAll16);
        MicroAPI::ShiftRights(
            (AscendC::MicroAPI::RegTensor<uint32_t>&)mxMax4, (AscendC::MicroAPI::RegTensor<uint32_t>&)mxMax4,
            SHR_NUM_FOR_FP32, maskAll16);

        AscendC::MicroAPI::DeInterleave(
            (MicroAPI::RegTensor<uint16_t>&)mxTmp1, (MicroAPI::RegTensor<uint16_t>&)mxMax1,
            (MicroAPI::RegTensor<uint16_t>&)mxMax1, (MicroAPI::RegTensor<uint16_t>&)mxMax2);
        AscendC::MicroAPI::DeInterleave(
            (MicroAPI::RegTensor<uint16_t>&)mxTmp2, (MicroAPI::RegTensor<uint16_t>&)mxMax3,
            (MicroAPI::RegTensor<uint16_t>&)mxMax3, (MicroAPI::RegTensor<uint16_t>&)mxMax4);
        AscendC::MicroAPI::DeInterleave(
            (MicroAPI::RegTensor<uint8_t>&)mxTmp1, (MicroAPI::RegTensor<uint8_t>&)mxMax1,
            (MicroAPI::RegTensor<uint8_t>&)mxTmp1, (MicroAPI::RegTensor<uint8_t>&)mxTmp2);

        MicroAPI::Compare<uint8_t, CMPMODE::LT>(subnormMask, (MicroAPI::RegTensor<uint8_t>&)mxTmp1, yMaxExp, maskAll8);
        MicroAPI::Compare<uint8_t, CMPMODE::EQ>(infMask, (MicroAPI::RegTensor<uint8_t>&)mxTmp1, vreg255, maskAll8);

        MicroAPI::Sub((MicroAPI::RegTensor<uint8_t>&)mxTmp2, (MicroAPI::RegTensor<uint8_t>&)mxTmp1, yMaxExp, maskAll8);

        MicroAPI::Select<uint8_t>(
            (MicroAPI::RegTensor<uint8_t>&)mxTmp1, (MicroAPI::RegTensor<uint8_t>&)vregZero,
            (MicroAPI::RegTensor<uint8_t>&)mxTmp2, subnormMask);
        MicroAPI::Select<uint8_t>(
            (MicroAPI::RegTensor<uint8_t>&)mxTmp1, (MicroAPI::RegTensor<uint8_t>&)vregInf,
            (MicroAPI::RegTensor<uint8_t>&)mxTmp1, infMask);

        MicroAPI::DataCopy(level1ScaleUbAddr + 256 * i, (MicroAPI::RegTensor<uint8_t>&)mxTmp1, maskAll8);

        MicroAPI::Sub((MicroAPI::RegTensor<uint8_t>&)mxTmp2, vreg254, (MicroAPI::RegTensor<uint8_t>&)mxTmp2, maskAll8);

        MicroAPI::Interleave(
            (MicroAPI::RegTensor<uint8_t>&)mxTmp2, (MicroAPI::RegTensor<uint8_t>&)mxTmp1,
            (MicroAPI::RegTensor<uint8_t>&)mxTmp2, (MicroAPI::RegTensor<uint8_t>&)vregZero);

        MicroAPI::Interleave(
            (AscendC::MicroAPI::RegTensor<uint16_t>&)mxMax1, (AscendC::MicroAPI::RegTensor<uint16_t>&)mxMax2,
            (AscendC::MicroAPI::RegTensor<uint16_t>&)mxTmp2, (AscendC::MicroAPI::RegTensor<uint16_t>&)vregZero);

        MicroAPI::Interleave(
            (AscendC::MicroAPI::RegTensor<uint16_t>&)mxMax3, (AscendC::MicroAPI::RegTensor<uint16_t>&)mxMax4,
            (AscendC::MicroAPI::RegTensor<uint16_t>&)mxTmp1, (AscendC::MicroAPI::RegTensor<uint16_t>&)vregZero);

        MicroAPI::ShiftLefts(
            (AscendC::MicroAPI::RegTensor<uint32_t>&)mxMax1, (AscendC::MicroAPI::RegTensor<uint32_t>&)mxMax1,
            SHR_NUM_FOR_FP32, maskAll8);
        MicroAPI::ShiftLefts(
            (AscendC::MicroAPI::RegTensor<uint32_t>&)mxMax2, (AscendC::MicroAPI::RegTensor<uint32_t>&)mxMax2,
            SHR_NUM_FOR_FP32, maskAll8);
        MicroAPI::ShiftLefts(
            (AscendC::MicroAPI::RegTensor<uint32_t>&)mxMax3, (AscendC::MicroAPI::RegTensor<uint32_t>&)mxMax3,
            SHR_NUM_FOR_FP32, maskAll8);
        MicroAPI::ShiftLefts(
            (AscendC::MicroAPI::RegTensor<uint32_t>&)mxMax4, (AscendC::MicroAPI::RegTensor<uint32_t>&)mxMax4,
            SHR_NUM_FOR_FP32, maskAll8);

        MicroAPI::Mul(mxMax1, mxMax1, level0ReciprocalScale1, maskAll8);
        MicroAPI::Mul(mxMax2, mxMax2, level0ReciprocalScale2, maskAll8);
        MicroAPI::Mul(mxMax3, mxMax3, level0ReciprocalScale3, maskAll8);
        MicroAPI::Mul(mxMax4, mxMax4, level0ReciprocalScale4, maskAll8);

        MicroAPI::DataCopy(level1ScaleReciprocalUbAddr + 64 * (i * 4 + 0), mxMax1, maskAll8);
        MicroAPI::DataCopy(level1ScaleReciprocalUbAddr + 64 * (i * 4 + 1), mxMax2, maskAll8);
        MicroAPI::DataCopy(level1ScaleReciprocalUbAddr + 64 * (i * 4 + 2), mxMax3, maskAll8);
        MicroAPI::DataCopy(level1ScaleReciprocalUbAddr + 64 * (i * 4 + 3), mxMax4, maskAll8);
    }
}

template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale, int64_t dstType, uint64_t scaleAlg>
__simd_vf__ inline void
DynamicDualLevelMxQuantOptimize<xDtype, roundMode, needSmoothScale, dstType, scaleAlg>::ComputeMxScaleDynamicDtypeRange(
    int64_t loopNum, __ubuf__ float* level0ScaleReciprocalUbAddr, __ubuf__ xDtype* tmpMaxUbAddr,
    __ubuf__ uint8_t* level1ScaleUbAddr, __ubuf__ float* level1ScaleReciprocalUbAddr)
{
    MicroAPI::RegTensor<float> mxMax1, mxMax2, mxMax3, mxMax4, level0ReciprocalScale1, level0ReciprocalScale2,
        level0ReciprocalScale3, level0ReciprocalScale4;
    MicroAPI::RegTensor<xDtype> mxTmp1, mxTmp2;
    MicroAPI::RegTensor<uint16_t> mxMaxBf16_1, mxMaxBf16_2, mxMaxBf16_3, mxMaxBf16_4;
    MicroAPI::RegTensor<uint16_t> mxMaxAbs1, mxMaxAbs2;
    MicroAPI::RegTensor<uint16_t> mxMaxExpAdd1, mxMaxExpAdd2;
    MicroAPI::RegTensor<uint16_t> mxMaxExpOnly1, mxMaxExpOnly2;
    MicroAPI::RegTensor<uint16_t> sharedExp1, sharedExp2;
    MicroAPI::RegTensor<uint16_t> mxScaleB16_1, mxScaleB16_2;
    MicroAPI::RegTensor<uint8_t> mxScaleB8_1, mxScaleB8_2;
    MicroAPI::RegTensor<uint16_t> reversedShareExp1, reversedShareExp2;
    MicroAPI::RegTensor<uint16_t> vregZero;
    MicroAPI::RegTensor<uint16_t> absMask16Bit;
    MicroAPI::RegTensor<uint16_t> subValue;
    MicroAPI::RegTensor<uint16_t> yMaxExp;
    MicroAPI::RegTensor<uint16_t> nanE8M0;
    MicroAPI::RegTensor<uint16_t> biasE8M0;
    MicroAPI::RegTensor<uint16_t> nanBF16;
    MicroAPI::RegTensor<uint16_t> specialExp;
    MicroAPI::RegTensor<uint16_t> expMaskBF16;
    MicroAPI::RegTensor<uint8_t> vreg254;

    MicroAPI::Duplicate(vregZero, 0);
    MicroAPI::Duplicate(absMask16Bit, ABS_MASK_FOR_16BIT);
    MicroAPI::Duplicate(subValue, subValueBit_);
    MicroAPI::Duplicate(vreg254, (uint8_t)254);
    if constexpr (dstType == TPL_DST_TYPE_FP4E2M1) {
        MicroAPI::Duplicate(yMaxExp, FP4_E2M1_BF16_MAX_EXP);
    } else {
        MicroAPI::Duplicate(yMaxExp, FP4_E1M2_MAX_EXP);
    }
    MicroAPI::Duplicate(nanE8M0, NAN_FOR_FP8_E8M0);
    MicroAPI::Duplicate(biasE8M0, BF16_EXP_BIAS);
    MicroAPI::Duplicate(nanBF16, NAN_CUSTOMIZATION);
    MicroAPI::Duplicate(specialExp, SPECIAL_EXP_THRESHOLD);
    MicroAPI::Duplicate(expMaskBF16, INF_FOR_BF16);

    MicroAPI::MaskReg maskAll8 = MicroAPI::CreateMask<uint8_t, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg maskAll16 = MicroAPI::CreateMask<uint16_t, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg subnormMask1, subnormMask2, infMask1, infMask2, zeroMask1, zeroMask2, specialDataMask1,
        specialDataMask2;

    for (uint16_t i = 0; i < 4; i++) {
        MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_E2B_B32>(
            level0ReciprocalScale1, level0ScaleReciprocalUbAddr + i * 16 + 0);
        MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_E2B_B32>(
            level0ReciprocalScale3, level0ScaleReciprocalUbAddr + i * 16 + 8);

        MicroAPI::Interleave(
            level0ReciprocalScale1, level0ReciprocalScale2, level0ReciprocalScale1, level0ReciprocalScale1);
        MicroAPI::Interleave(
            level0ReciprocalScale3, level0ReciprocalScale4, level0ReciprocalScale3, level0ReciprocalScale3);

        MicroAPI::DataCopy(mxTmp1, tmpMaxUbAddr + (i * 2) * DIGIT_128);
        MicroAPI::DataCopy(mxTmp2, tmpMaxUbAddr + (i * 2 + 1) * DIGIT_128);

        MicroAPI::Interleave(
            (AscendC::MicroAPI::RegTensor<uint16_t>&)mxMax1, (AscendC::MicroAPI::RegTensor<uint16_t>&)mxMax2, vregZero,
            (AscendC::MicroAPI::RegTensor<uint16_t>&)mxTmp1);
        MicroAPI::Interleave(
            (AscendC::MicroAPI::RegTensor<uint16_t>&)mxMax3, (AscendC::MicroAPI::RegTensor<uint16_t>&)mxMax4, vregZero,
            (AscendC::MicroAPI::RegTensor<uint16_t>&)mxTmp2);

        if constexpr (IsSameType<xDtype, half>::value) {
            MicroAPI::Cast<float, xDtype, castTraitXdtypetoFp32One>(
                mxMax1, (AscendC::MicroAPI::RegTensor<xDtype>&)mxMax1, maskAll16);
            MicroAPI::Cast<float, xDtype, castTraitXdtypetoFp32One>(
                mxMax2, (AscendC::MicroAPI::RegTensor<xDtype>&)mxMax2, maskAll16);
            MicroAPI::Cast<float, xDtype, castTraitXdtypetoFp32One>(
                mxMax3, (AscendC::MicroAPI::RegTensor<xDtype>&)mxMax3, maskAll16);
            MicroAPI::Cast<float, xDtype, castTraitXdtypetoFp32One>(
                mxMax4, (AscendC::MicroAPI::RegTensor<xDtype>&)mxMax4, maskAll16);
        }

        MicroAPI::Mul(mxMax1, mxMax1, level0ReciprocalScale1, maskAll8);
        MicroAPI::Mul(mxMax2, mxMax2, level0ReciprocalScale2, maskAll8);
        MicroAPI::Mul(mxMax3, mxMax3, level0ReciprocalScale3, maskAll8);
        MicroAPI::Mul(mxMax4, mxMax4, level0ReciprocalScale4, maskAll8);

        MicroAPI::ShiftRights(
            (AscendC::MicroAPI::RegTensor<uint32_t>&)mxMax1, (AscendC::MicroAPI::RegTensor<uint32_t>&)mxMax1,
            SHR_NUM_16, maskAll16);
        MicroAPI::ShiftRights(
            (AscendC::MicroAPI::RegTensor<uint32_t>&)mxMax2, (AscendC::MicroAPI::RegTensor<uint32_t>&)mxMax2,
            SHR_NUM_16, maskAll16);
        MicroAPI::ShiftRights(
            (AscendC::MicroAPI::RegTensor<uint32_t>&)mxMax3, (AscendC::MicroAPI::RegTensor<uint32_t>&)mxMax3,
            SHR_NUM_16, maskAll16);
        MicroAPI::ShiftRights(
            (AscendC::MicroAPI::RegTensor<uint32_t>&)mxMax4, (AscendC::MicroAPI::RegTensor<uint32_t>&)mxMax4,
            SHR_NUM_16, maskAll16);

        AscendC::MicroAPI::DeInterleave(
            (MicroAPI::RegTensor<uint16_t>&)mxTmp1, (MicroAPI::RegTensor<uint16_t>&)mxMax1,
            (MicroAPI::RegTensor<uint16_t>&)mxMax1, (MicroAPI::RegTensor<uint16_t>&)mxMax2);
        AscendC::MicroAPI::DeInterleave(
            (MicroAPI::RegTensor<uint16_t>&)mxTmp2, (MicroAPI::RegTensor<uint16_t>&)mxMax3,
            (MicroAPI::RegTensor<uint16_t>&)mxMax3, (MicroAPI::RegTensor<uint16_t>&)mxMax4);

        // 提指数位
        MicroAPI::And(
            (MicroAPI::RegTensor<uint16_t>&)mxMax1, (MicroAPI::RegTensor<uint16_t>&)mxTmp1, expMaskBF16, maskAll16);
        MicroAPI::And(
            (MicroAPI::RegTensor<uint16_t>&)mxMax2, (MicroAPI::RegTensor<uint16_t>&)mxTmp2, expMaskBF16, maskAll16);

        MicroAPI::Compare<uint16_t, CMPMODE::LT>(
            subnormMask1, (MicroAPI::RegTensor<uint16_t>&)mxTmp1, yMaxExp, maskAll16);
        MicroAPI::Compare<uint16_t, CMPMODE::EQ>(
            infMask1, (MicroAPI::RegTensor<uint16_t>&)mxTmp1, expMaskBF16, maskAll16);

        // 指数位减去expMax，按照BF16的格式处理，例：E2M1的expMax为2，即需要减去0 000000010 0000000
        MicroAPI::Sub(
            (MicroAPI::RegTensor<uint16_t>&)mxTmp1, (MicroAPI::RegTensor<uint16_t>&)mxTmp1, yMaxExp, maskAll16);
        // 右移7位，BF16的指数位移到了末8位
        MicroAPI::ShiftRights(
            (MicroAPI::RegTensor<uint16_t>&)mxTmp1, (MicroAPI::RegTensor<uint16_t>&)mxTmp1, SHR_NUM_FOR_BF16,
            maskAll16);
        MicroAPI::Select<uint16_t>(
            (MicroAPI::RegTensor<uint16_t>&)mxTmp1, nanE8M0, (MicroAPI::RegTensor<uint16_t>&)mxTmp1, infMask1);
        MicroAPI::Select<uint16_t>(
            (MicroAPI::RegTensor<uint16_t>&)mxTmp1, vregZero, (MicroAPI::RegTensor<uint16_t>&)mxTmp1, subnormMask1);

        MicroAPI::Compare<uint16_t, CMPMODE::LT>(
            subnormMask2, (MicroAPI::RegTensor<uint16_t>&)mxTmp2, yMaxExp, maskAll16);
        MicroAPI::Compare<uint16_t, CMPMODE::EQ>(
            infMask2, (MicroAPI::RegTensor<uint16_t>&)mxTmp2, expMaskBF16, maskAll16);

        // 指数位减去expMax，按照BF16的格式处理，例：E2M1的expMax为2，即需要减去0 000000010 0000000
        MicroAPI::Sub(
            (MicroAPI::RegTensor<uint16_t>&)mxTmp2, (MicroAPI::RegTensor<uint16_t>&)mxTmp2, yMaxExp, maskAll16);
        // 右移7位，BF16的指数位移到了末8位
        MicroAPI::ShiftRights(
            (MicroAPI::RegTensor<uint16_t>&)mxTmp2, (MicroAPI::RegTensor<uint16_t>&)mxTmp2, SHR_NUM_FOR_BF16,
            maskAll16);
        MicroAPI::Select<uint16_t>(
            (MicroAPI::RegTensor<uint16_t>&)mxTmp2, nanE8M0, (MicroAPI::RegTensor<uint16_t>&)mxTmp2, infMask2);
        MicroAPI::Select<uint16_t>(
            (MicroAPI::RegTensor<uint16_t>&)mxTmp2, vregZero, (MicroAPI::RegTensor<uint16_t>&)mxTmp2, subnormMask2);

        AscendC::MicroAPI::DeInterleave(
            (MicroAPI::RegTensor<uint8_t>&)mxTmp1, (MicroAPI::RegTensor<uint8_t>&)mxMax1,
            (MicroAPI::RegTensor<uint8_t>&)mxTmp1, (MicroAPI::RegTensor<uint8_t>&)mxTmp2);

        MicroAPI::DataCopy(level1ScaleUbAddr + 256 * i, (MicroAPI::RegTensor<uint8_t>&)mxTmp1, maskAll8);

        MicroAPI::Sub((MicroAPI::RegTensor<uint8_t>&)mxTmp1, vreg254, (MicroAPI::RegTensor<uint8_t>&)mxTmp1, maskAll8);

        MicroAPI::Interleave(
            (MicroAPI::RegTensor<uint8_t>&)mxTmp2, (MicroAPI::RegTensor<uint8_t>&)mxTmp1,
            (MicroAPI::RegTensor<uint8_t>&)mxTmp1, (MicroAPI::RegTensor<uint8_t>&)vregZero);

        MicroAPI::Interleave(
            (AscendC::MicroAPI::RegTensor<uint16_t>&)mxMax1, (AscendC::MicroAPI::RegTensor<uint16_t>&)mxMax2,
            (AscendC::MicroAPI::RegTensor<uint16_t>&)mxTmp2, (AscendC::MicroAPI::RegTensor<uint16_t>&)vregZero);

        MicroAPI::Interleave(
            (AscendC::MicroAPI::RegTensor<uint16_t>&)mxMax3, (AscendC::MicroAPI::RegTensor<uint16_t>&)mxMax4,
            (AscendC::MicroAPI::RegTensor<uint16_t>&)mxTmp1, (AscendC::MicroAPI::RegTensor<uint16_t>&)vregZero);

        MicroAPI::ShiftLefts(
            (AscendC::MicroAPI::RegTensor<uint32_t>&)mxMax1, (AscendC::MicroAPI::RegTensor<uint32_t>&)mxMax1,
            SHR_NUM_FOR_FP32, maskAll8);
        MicroAPI::ShiftLefts(
            (AscendC::MicroAPI::RegTensor<uint32_t>&)mxMax2, (AscendC::MicroAPI::RegTensor<uint32_t>&)mxMax2,
            SHR_NUM_FOR_FP32, maskAll8);
        MicroAPI::ShiftLefts(
            (AscendC::MicroAPI::RegTensor<uint32_t>&)mxMax3, (AscendC::MicroAPI::RegTensor<uint32_t>&)mxMax3,
            SHR_NUM_FOR_FP32, maskAll8);
        MicroAPI::ShiftLefts(
            (AscendC::MicroAPI::RegTensor<uint32_t>&)mxMax4, (AscendC::MicroAPI::RegTensor<uint32_t>&)mxMax4,
            SHR_NUM_FOR_FP32, maskAll8);

        MicroAPI::Mul(mxMax1, mxMax1, level0ReciprocalScale1, maskAll8);
        MicroAPI::Mul(mxMax2, mxMax2, level0ReciprocalScale2, maskAll8);
        MicroAPI::Mul(mxMax3, mxMax3, level0ReciprocalScale3, maskAll8);
        MicroAPI::Mul(mxMax4, mxMax4, level0ReciprocalScale4, maskAll8);

        MicroAPI::DataCopy(level1ScaleReciprocalUbAddr + 64 * (i * 4 + 0), mxMax1, maskAll8);
        MicroAPI::DataCopy(level1ScaleReciprocalUbAddr + 64 * (i * 4 + 1), mxMax2, maskAll8);
        MicroAPI::DataCopy(level1ScaleReciprocalUbAddr + 64 * (i * 4 + 2), mxMax3, maskAll8);
        MicroAPI::DataCopy(level1ScaleReciprocalUbAddr + 64 * (i * 4 + 3), mxMax4, maskAll8);
    }
}

template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale, int64_t dstType, uint64_t scaleAlg>
__simd_vf__ inline void
DynamicDualLevelMxQuantOptimize<xDtype, roundMode, needSmoothScale, dstType, scaleAlg>::ComputeMxScalecuBLAS(
    int64_t loopNum, __ubuf__ float* level0ScaleReciprocalUbAddr, __ubuf__ xDtype* tmpMaxUbAddr,
    __ubuf__ uint8_t* level1ScaleUbAddr, __ubuf__ float* level1ScaleReciprocalUbAddr)
{
    MicroAPI::RegTensor<float> mxMax1, mxMax2, mxMax3, mxMax4, level0ReciprocalScale1, level0ReciprocalScale2,
        level0ReciprocalScale3, level0ReciprocalScale4;
    MicroAPI::RegTensor<xDtype> mxTmp1, mxTmp2;
    MicroAPI::RegTensor<uint16_t> mxMaxAbs1, mxMaxAbs2;
    MicroAPI::RegTensor<uint32_t> expFP32_1, expFP32_2, expFP32_3, expFP32_4, expFP32AddOne_1, expFP32AddOne_2;
    MicroAPI::RegTensor<uint32_t> manFP32_1, manFP32_2, manFP32_3, manFP32_4;
    MicroAPI::RegTensor<uint16_t> mxScale16_1, mxScale16_2, mxScale16_3, mxScale16_4;
    MicroAPI::RegTensor<uint8_t> mxScaleB8_1, mxScaleB8_2;
    MicroAPI::RegTensor<uint16_t> reversedShareExp1, reversedShareExp2;
    MicroAPI::RegTensor<uint16_t> vregZero;
    MicroAPI::RegTensor<uint16_t> absMask16Bit;
    MicroAPI::RegTensor<uint32_t> manMaskFP32;
    MicroAPI::RegTensor<uint16_t> maxEleRegTensor;
    MicroAPI::RegTensor<uint16_t> biasRegTensor;
    MicroAPI::RegTensor<uint16_t> nanRegTensor;
    MicroAPI::RegTensor<uint16_t> specialExpRegTensor;
    MicroAPI::RegTensor<float> invDstTypeMaxReg;
    MicroAPI::RegTensor<uint8_t> vreg254;

    MicroAPI::Duplicate(vreg254, (uint8_t)254);
    MicroAPI::Duplicate(vregZero, 0);
    MicroAPI::Duplicate(absMask16Bit, ABS_MASK_FOR_16BIT);
    MicroAPI::Duplicate(manMaskFP32, MAN_MASK_FP32);
    MicroAPI::Duplicate(maxEleRegTensor, MAX_EXP_FOR_BF16);
    MicroAPI::Duplicate(biasRegTensor, BF16_EXP_BIAS);
    MicroAPI::Duplicate(nanRegTensor, NAN_CUSTOMIZATION);
    MicroAPI::Duplicate(specialExpRegTensor, SPECIAL_EXP_THRESHOLD);
    MicroAPI::Duplicate(invDstTypeMaxReg, invDstTypeMax_);

    MicroAPI::MaskReg maskAll8 = MicroAPI::CreateMask<uint8_t, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg maskAll16 = MicroAPI::CreateMask<uint16_t, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg maskAll32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg infMask1, infMask2, zeroMask1, zeroMask2, specialDataMask1, specialDataMask2;
    MicroAPI::MaskReg p1, p2, p3, p4;

    for (uint16_t i = 0; i < 4; i++) {
        MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_E2B_B32>(
            level0ReciprocalScale1, level0ScaleReciprocalUbAddr + i * 16 + 0);
        MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_E2B_B32>(
            level0ReciprocalScale3, level0ScaleReciprocalUbAddr + i * 16 + 8);

        MicroAPI::Interleave(
            level0ReciprocalScale1, level0ReciprocalScale2, level0ReciprocalScale1, level0ReciprocalScale1);
        MicroAPI::Interleave(
            level0ReciprocalScale3, level0ReciprocalScale4, level0ReciprocalScale3, level0ReciprocalScale3);

        MicroAPI::DataCopy(mxTmp1, tmpMaxUbAddr + (i * 2) * DIGIT_128);
        MicroAPI::DataCopy(mxTmp2, tmpMaxUbAddr + (i * 2 + 1) * DIGIT_128);

        MicroAPI::Interleave(
            (AscendC::MicroAPI::RegTensor<uint16_t>&)mxMax1, (AscendC::MicroAPI::RegTensor<uint16_t>&)mxMax2, vregZero,
            (AscendC::MicroAPI::RegTensor<uint16_t>&)mxTmp1);
        MicroAPI::Interleave(
            (AscendC::MicroAPI::RegTensor<uint16_t>&)mxMax3, (AscendC::MicroAPI::RegTensor<uint16_t>&)mxMax4, vregZero,
            (AscendC::MicroAPI::RegTensor<uint16_t>&)mxTmp2);

        // todo可以改合并
        if constexpr (IsSameType<xDtype, half>::value) {
            MicroAPI::Cast<float, xDtype, castTraitXdtypetoFp32One>(
                mxMax1, (AscendC::MicroAPI::RegTensor<xDtype>&)mxMax1, maskAll16);
            MicroAPI::Cast<float, xDtype, castTraitXdtypetoFp32One>(
                mxMax2, (AscendC::MicroAPI::RegTensor<xDtype>&)mxMax2, maskAll16);
            MicroAPI::Cast<float, xDtype, castTraitXdtypetoFp32One>(
                mxMax3, (AscendC::MicroAPI::RegTensor<xDtype>&)mxMax3, maskAll16);
            MicroAPI::Cast<float, xDtype, castTraitXdtypetoFp32One>(
                mxMax4, (AscendC::MicroAPI::RegTensor<xDtype>&)mxMax4, maskAll16);
        }

        // 得到实际的量化后的max
        MicroAPI::Mul(mxMax1, mxMax1, level0ReciprocalScale1, maskAll8);
        MicroAPI::Mul(mxMax2, mxMax2, level0ReciprocalScale2, maskAll8);
        MicroAPI::Mul(mxMax3, mxMax3, level0ReciprocalScale3, maskAll8);
        MicroAPI::Mul(mxMax4, mxMax4, level0ReciprocalScale4, maskAll8);

        MicroAPI::Mul(mxMax1, mxMax1, invDstTypeMaxReg, maskAll8);
        MicroAPI::Mul(mxMax2, mxMax2, invDstTypeMaxReg, maskAll8);
        MicroAPI::Mul(mxMax3, mxMax3, invDstTypeMaxReg, maskAll8);
        MicroAPI::Mul(mxMax4, mxMax4, invDstTypeMaxReg, maskAll8);

        // 提取指数 E_int
        MicroAPI::ShiftRights(expFP32_1, (MicroAPI::RegTensor<uint32_t>&)mxMax1, SHR_NUM_FOR_FP32, maskAll32);
        MicroAPI::ShiftRights(expFP32_2, (MicroAPI::RegTensor<uint32_t>&)mxMax2, SHR_NUM_FOR_FP32, maskAll32);
        MicroAPI::ShiftRights(expFP32_3, (MicroAPI::RegTensor<uint32_t>&)mxMax3, SHR_NUM_FOR_FP32, maskAll32);
        MicroAPI::ShiftRights(expFP32_4, (MicroAPI::RegTensor<uint32_t>&)mxMax4, SHR_NUM_FOR_FP32, maskAll32);

        // 提取尾数 M_fixp
        MicroAPI::And(manFP32_1, (MicroAPI::RegTensor<uint32_t>&)mxMax1, manMaskFP32, maskAll32);
        MicroAPI::And(manFP32_2, (MicroAPI::RegTensor<uint32_t>&)mxMax2, manMaskFP32, maskAll32);
        MicroAPI::And(manFP32_3, (MicroAPI::RegTensor<uint32_t>&)mxMax3, manMaskFP32, maskAll32);
        MicroAPI::And(manFP32_4, (MicroAPI::RegTensor<uint32_t>&)mxMax4, manMaskFP32, maskAll32);

        // 条件判断：exp > 0 && exp < 254 && man > 0 时 exp + 1
        MicroAPI::CompareScalar<uint32_t, CMPMODE::GT>(p1, expFP32_1, NUMBER_ZERO, maskAll32);
        MicroAPI::CompareScalar<uint32_t, CMPMODE::LT>(p1, expFP32_1, NUMBER_TWO_FIVE_FOUR, p1);
        MicroAPI::CompareScalar<uint32_t, CMPMODE::GT>(p1, manFP32_1, NUMBER_ZERO, p1);
        MicroAPI::Adds((MicroAPI::RegTensor<uint32_t>&)mxMax1, expFP32_1, 1, p1);
        MicroAPI::Select(expFP32_1, (MicroAPI::RegTensor<uint32_t>&)mxMax1, expFP32_1, p1);

        MicroAPI::CompareScalar<uint32_t, CMPMODE::GT>(p2, expFP32_2, NUMBER_ZERO, maskAll32);
        MicroAPI::CompareScalar<uint32_t, CMPMODE::LT>(p2, expFP32_2, NUMBER_TWO_FIVE_FOUR, p2);
        MicroAPI::CompareScalar<uint32_t, CMPMODE::GT>(p2, manFP32_2, NUMBER_ZERO, p2);
        MicroAPI::Adds((MicroAPI::RegTensor<uint32_t>&)mxMax2, expFP32_2, 1, p2);
        MicroAPI::Select(expFP32_2, (MicroAPI::RegTensor<uint32_t>&)mxMax2, expFP32_2, p2);

        MicroAPI::CompareScalar<uint32_t, CMPMODE::GT>(p3, expFP32_3, NUMBER_ZERO, maskAll32);
        MicroAPI::CompareScalar<uint32_t, CMPMODE::LT>(p3, expFP32_3, NUMBER_TWO_FIVE_FOUR, p3);
        MicroAPI::CompareScalar<uint32_t, CMPMODE::GT>(p3, manFP32_3, NUMBER_ZERO, p3);
        MicroAPI::Adds((MicroAPI::RegTensor<uint32_t>&)mxMax3, expFP32_3, 1, p3);
        MicroAPI::Select(expFP32_3, (MicroAPI::RegTensor<uint32_t>&)mxMax3, expFP32_3, p3);

        MicroAPI::CompareScalar<uint32_t, CMPMODE::GT>(p4, expFP32_4, NUMBER_ZERO, maskAll32);
        MicroAPI::CompareScalar<uint32_t, CMPMODE::LT>(p4, expFP32_4, NUMBER_TWO_FIVE_FOUR, p4);
        MicroAPI::CompareScalar<uint32_t, CMPMODE::GT>(p4, manFP32_4, NUMBER_ZERO, p4);
        MicroAPI::Adds((MicroAPI::RegTensor<uint32_t>&)mxMax4, expFP32_4, 1, p4);
        MicroAPI::Select(expFP32_4, (MicroAPI::RegTensor<uint32_t>&)mxMax4, expFP32_4, p4);

        AscendC::MicroAPI::DeInterleave(
            (MicroAPI::RegTensor<uint16_t>&)mxTmp1, (MicroAPI::RegTensor<uint16_t>&)expFP32_1,
            (MicroAPI::RegTensor<uint16_t>&)expFP32_1, (MicroAPI::RegTensor<uint16_t>&)expFP32_2);
        AscendC::MicroAPI::DeInterleave(
            (MicroAPI::RegTensor<uint16_t>&)mxTmp2, (MicroAPI::RegTensor<uint16_t>&)expFP32_3,
            (MicroAPI::RegTensor<uint16_t>&)expFP32_3, (MicroAPI::RegTensor<uint16_t>&)expFP32_4);
        AscendC::MicroAPI::DeInterleave(
            (MicroAPI::RegTensor<uint8_t>&)mxTmp1, (MicroAPI::RegTensor<uint8_t>&)expFP32_1,
            (MicroAPI::RegTensor<uint8_t>&)mxTmp1, (MicroAPI::RegTensor<uint8_t>&)mxTmp2);

        MicroAPI::DataCopy(level1ScaleUbAddr + 256 * i, (MicroAPI::RegTensor<uint8_t>&)mxTmp1, maskAll8);

        MicroAPI::Sub((MicroAPI::RegTensor<uint8_t>&)mxTmp1, vreg254, (MicroAPI::RegTensor<uint8_t>&)mxTmp1, maskAll8);

        MicroAPI::Interleave(
            (MicroAPI::RegTensor<uint8_t>&)mxTmp2, (MicroAPI::RegTensor<uint8_t>&)mxTmp1,
            (MicroAPI::RegTensor<uint8_t>&)mxTmp1, (MicroAPI::RegTensor<uint8_t>&)vregZero);

        MicroAPI::Interleave(
            (AscendC::MicroAPI::RegTensor<uint16_t>&)mxMax1, (AscendC::MicroAPI::RegTensor<uint16_t>&)mxMax2,
            (AscendC::MicroAPI::RegTensor<uint16_t>&)mxTmp2, (AscendC::MicroAPI::RegTensor<uint16_t>&)vregZero);

        MicroAPI::Interleave(
            (AscendC::MicroAPI::RegTensor<uint16_t>&)mxMax3, (AscendC::MicroAPI::RegTensor<uint16_t>&)mxMax4,
            (AscendC::MicroAPI::RegTensor<uint16_t>&)mxTmp1, (AscendC::MicroAPI::RegTensor<uint16_t>&)vregZero);

        MicroAPI::ShiftLefts(
            (AscendC::MicroAPI::RegTensor<uint32_t>&)mxMax1, (AscendC::MicroAPI::RegTensor<uint32_t>&)mxMax1,
            SHR_NUM_FOR_FP32, maskAll8);
        MicroAPI::ShiftLefts(
            (AscendC::MicroAPI::RegTensor<uint32_t>&)mxMax2, (AscendC::MicroAPI::RegTensor<uint32_t>&)mxMax2,
            SHR_NUM_FOR_FP32, maskAll8);
        MicroAPI::ShiftLefts(
            (AscendC::MicroAPI::RegTensor<uint32_t>&)mxMax3, (AscendC::MicroAPI::RegTensor<uint32_t>&)mxMax3,
            SHR_NUM_FOR_FP32, maskAll8);
        MicroAPI::ShiftLefts(
            (AscendC::MicroAPI::RegTensor<uint32_t>&)mxMax4, (AscendC::MicroAPI::RegTensor<uint32_t>&)mxMax4,
            SHR_NUM_FOR_FP32, maskAll8);

        MicroAPI::Mul(mxMax1, mxMax1, level0ReciprocalScale1, maskAll8);
        MicroAPI::Mul(mxMax2, mxMax2, level0ReciprocalScale2, maskAll8);
        MicroAPI::Mul(mxMax3, mxMax3, level0ReciprocalScale3, maskAll8);
        MicroAPI::Mul(mxMax4, mxMax4, level0ReciprocalScale4, maskAll8);

        MicroAPI::DataCopy(level1ScaleReciprocalUbAddr + 64 * (i * 4 + 0), mxMax1, maskAll8);
        MicroAPI::DataCopy(level1ScaleReciprocalUbAddr + 64 * (i * 4 + 1), mxMax2, maskAll8);
        MicroAPI::DataCopy(level1ScaleReciprocalUbAddr + 64 * (i * 4 + 2), mxMax3, maskAll8);
        MicroAPI::DataCopy(level1ScaleReciprocalUbAddr + 64 * (i * 4 + 3), mxMax4, maskAll8);
    }
}

template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale, int64_t dstType, uint64_t scaleAlg>
__simd_vf__ inline void
DynamicDualLevelMxQuantOptimize<xDtype, roundMode, needSmoothScale, dstType, scaleAlg>::ComputeY(
    int64_t loopNum, __ubuf__ xDtype* xUbAddr, __ubuf__ uint8_t* yAddr, __ubuf__ float* level1ScaleReciprocalUbAddr,
    __ubuf__ xDtype* smoothScaleUbAddr)
{
    MicroAPI::RegTensor<xDtype> x1, x2, x3, x4;
    MicroAPI::RegTensor<float> x11, x21, x31, x41, x12, x22, x32, x42;
    MicroAPI::RegTensor<float> mxScaleReciprocal1, mxScaleReciprocal2;
    MicroAPI::RegTensor<xDtype> smoothScale1, smoothScale2, smoothScale3, smoothScale4;
    MicroAPI::MaskReg maskAll8 = MicroAPI::CreateMask<uint8_t, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg maskAll16 = MicroAPI::CreateMask<uint16_t, MicroAPI::MaskPattern::ALL>();

    for (uint16_t i = 0; i < 64; i++) {
        MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_E2B_B32>(
            mxScaleReciprocal1, level1ScaleReciprocalUbAddr + i * 16 + 0);
        MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_E2B_B32>(
            mxScaleReciprocal2, level1ScaleReciprocalUbAddr + i * 16 + 8);

        MicroAPI::DataCopy<uint32_t, MicroAPI::LoadDist::DIST_DINTLV_B32>(
            (MicroAPI::RegTensor<uint32_t>&)x1, (MicroAPI::RegTensor<uint32_t>&)x2,
            (__ubuf__ uint32_t*)xUbAddr + (i * 2) * DIGIT_128);
        MicroAPI::DataCopy<uint32_t, MicroAPI::LoadDist::DIST_DINTLV_B32>(
            (MicroAPI::RegTensor<uint32_t>&)x3, (MicroAPI::RegTensor<uint32_t>&)x4,
            (__ubuf__ uint32_t*)xUbAddr + (i * 2 + 1) * DIGIT_128);

        // if constexpr (needSmoothScale) {
        //     MicroAPI::DataCopy<uint32_t, MicroAPI::LoadDist::DIST_DINTLV_B32>(
        //         (MicroAPI::RegTensor<uint32_t>&)smoothScale1, (MicroAPI::RegTensor<uint32_t>&)smoothScale2,
        //         (__ubuf__ uint32_t*)smoothScaleUbAddr + ((i * 2) * DIGIT_128) % colSizeHalf_);
        //     MicroAPI::DataCopy<uint32_t, MicroAPI::LoadDist::DIST_DINTLV_B32>(
        //         (MicroAPI::RegTensor<uint32_t>&)smoothScale3, (MicroAPI::RegTensor<uint32_t>&)smoothScale4,
        //         (__ubuf__ uint32_t*)smoothScaleUbAddr + ((i * 2 + 1) * DIGIT_128) % colSizeHalf_);

        //     MicroAPI::Mul(x1, x1, smoothScale1, maskAll16);
        //     MicroAPI::Mul(x2, x2, smoothScale2, maskAll16);
        //     MicroAPI::Mul(x3, x3, smoothScale3, maskAll16);
        //     MicroAPI::Mul(x4, x4, smoothScale4, maskAll16);
        // }

        // castTraitXdtypetoFp32Zero

        MicroAPI::Cast<float, xDtype, castTraitXdtypetoFp32Zero>(x11, x1, maskAll16);
        MicroAPI::Cast<float, xDtype, castTraitXdtypetoFp32One>(x12, x1, maskAll16);
        MicroAPI::Cast<float, xDtype, castTraitXdtypetoFp32Zero>(x21, x2, maskAll16);
        MicroAPI::Cast<float, xDtype, castTraitXdtypetoFp32One>(x22, x2, maskAll16);
        MicroAPI::Cast<float, xDtype, castTraitXdtypetoFp32Zero>(x31, x3, maskAll16);
        MicroAPI::Cast<float, xDtype, castTraitXdtypetoFp32One>(x32, x3, maskAll16);
        MicroAPI::Cast<float, xDtype, castTraitXdtypetoFp32Zero>(x41, x4, maskAll16);
        MicroAPI::Cast<float, xDtype, castTraitXdtypetoFp32One>(x42, x4, maskAll16);

        MicroAPI::Mul(x11, x11, mxScaleReciprocal1, maskAll8);
        MicroAPI::Mul(x12, x12, mxScaleReciprocal1, maskAll8);
        MicroAPI::Mul(x21, x21, mxScaleReciprocal1, maskAll8);
        MicroAPI::Mul(x22, x22, mxScaleReciprocal1, maskAll8);
        MicroAPI::Mul(x31, x31, mxScaleReciprocal2, maskAll8);
        MicroAPI::Mul(x32, x32, mxScaleReciprocal2, maskAll8);
        MicroAPI::Mul(x41, x41, mxScaleReciprocal2, maskAll8);
        MicroAPI::Mul(x42, x42, mxScaleReciprocal2, maskAll8);

        MicroAPI::Cast<bfloat16_t, float, castTraitZeroFp32toBF16>(
            (MicroAPI::RegTensor<bfloat16_t>&)x11, x11, maskAll8);
        MicroAPI::Cast<bfloat16_t, float, castTraitOneFp32toBF16>((MicroAPI::RegTensor<bfloat16_t>&)x12, x12, maskAll8);
        MicroAPI::Cast<bfloat16_t, float, castTraitZeroFp32toBF16>(
            (MicroAPI::RegTensor<bfloat16_t>&)x21, x21, maskAll8);
        MicroAPI::Cast<bfloat16_t, float, castTraitOneFp32toBF16>((MicroAPI::RegTensor<bfloat16_t>&)x22, x22, maskAll8);
        MicroAPI::Cast<bfloat16_t, float, castTraitZeroFp32toBF16>(
            (MicroAPI::RegTensor<bfloat16_t>&)x31, x31, maskAll8);
        MicroAPI::Cast<bfloat16_t, float, castTraitOneFp32toBF16>((MicroAPI::RegTensor<bfloat16_t>&)x32, x32, maskAll8);
        MicroAPI::Cast<bfloat16_t, float, castTraitZeroFp32toBF16>(
            (MicroAPI::RegTensor<bfloat16_t>&)x41, x41, maskAll8);
        MicroAPI::Cast<bfloat16_t, float, castTraitOneFp32toBF16>((MicroAPI::RegTensor<bfloat16_t>&)x42, x42, maskAll8);

        MicroAPI::Or(
            (MicroAPI::RegTensor<uint16_t>&)x1, (MicroAPI::RegTensor<uint16_t>&)x11,
            (MicroAPI::RegTensor<uint16_t>&)x12, maskAll8);
        MicroAPI::Or(
            (MicroAPI::RegTensor<uint16_t>&)x2, (MicroAPI::RegTensor<uint16_t>&)x21,
            (MicroAPI::RegTensor<uint16_t>&)x22, maskAll8);
        MicroAPI::Or(
            (MicroAPI::RegTensor<uint16_t>&)x3, (MicroAPI::RegTensor<uint16_t>&)x31,
            (MicroAPI::RegTensor<uint16_t>&)x32, maskAll8);
        MicroAPI::Or(
            (MicroAPI::RegTensor<uint16_t>&)x4, (MicroAPI::RegTensor<uint16_t>&)x41,
            (MicroAPI::RegTensor<uint16_t>&)x42, maskAll8);

        if constexpr (dstType == TPL_DST_TYPE_FP4E2M1) {
            MicroAPI::Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBF16toFp4Zero>(
                (MicroAPI::RegTensor<fp4x2_e2m1_t>&)x1, (MicroAPI::RegTensor<bfloat16_t>&)x1, maskAll8);
            MicroAPI::Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBF16toFp4Two>(
                (MicroAPI::RegTensor<fp4x2_e2m1_t>&)x2, (MicroAPI::RegTensor<bfloat16_t>&)x2, maskAll8);
            MicroAPI::Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBF16toFp4Zero>(
                (MicroAPI::RegTensor<fp4x2_e2m1_t>&)x3, (MicroAPI::RegTensor<bfloat16_t>&)x3, maskAll8);
            MicroAPI::Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBF16toFp4Two>(
                (MicroAPI::RegTensor<fp4x2_e2m1_t>&)x4, (MicroAPI::RegTensor<bfloat16_t>&)x4, maskAll8);
        } else {
            MicroAPI::Cast<fp4x2_e1m2_t, bfloat16_t, castTraitBF16toFp4Zero>(
                (MicroAPI::RegTensor<fp4x2_e1m2_t>&)x1, (MicroAPI::RegTensor<bfloat16_t>&)x1, maskAll8);
            MicroAPI::Cast<fp4x2_e1m2_t, bfloat16_t, castTraitBF16toFp4Two>(
                (MicroAPI::RegTensor<fp4x2_e1m2_t>&)x2, (MicroAPI::RegTensor<bfloat16_t>&)x2, maskAll8);
            MicroAPI::Cast<fp4x2_e1m2_t, bfloat16_t, castTraitBF16toFp4Zero>(
                (MicroAPI::RegTensor<fp4x2_e1m2_t>&)x3, (MicroAPI::RegTensor<bfloat16_t>&)x3, maskAll8);
            MicroAPI::Cast<fp4x2_e1m2_t, bfloat16_t, castTraitBF16toFp4Two>(
                (MicroAPI::RegTensor<fp4x2_e1m2_t>&)x4, (MicroAPI::RegTensor<bfloat16_t>&)x4, maskAll8);
        }

        MicroAPI::Or(
            (MicroAPI::RegTensor<uint16_t>&)x1, (MicroAPI::RegTensor<uint16_t>&)x1, (MicroAPI::RegTensor<uint16_t>&)x2,
            maskAll8);
        MicroAPI::Or(
            (MicroAPI::RegTensor<uint16_t>&)x3, (MicroAPI::RegTensor<uint16_t>&)x3, (MicroAPI::RegTensor<uint16_t>&)x4,
            maskAll8);

        AscendC::MicroAPI::DeInterleave(
            (MicroAPI::RegTensor<uint8_t>&)x1, (MicroAPI::RegTensor<uint8_t>&)x3, (MicroAPI::RegTensor<uint8_t>&)x1,
            (MicroAPI::RegTensor<uint8_t>&)x3);

        MicroAPI::DataCopy(yAddr + i * DIGIT_256, (MicroAPI::RegTensor<uint8_t>&)x1, maskAll8);
    }
}

template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale, int64_t dstType, uint64_t scaleAlg>
__simd_callee__ inline void
DynamicDualLevelMxQuantOptimize<xDtype, roundMode, needSmoothScale, dstType, scaleAlg>::ComputeFP4FromHalf(
    MicroAPI::RegTensor<float>& Reg)
{
    MicroAPI::MaskReg pregAll32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg zeroMask;
    MicroAPI::MaskReg specialMask;
    MicroAPI::MaskReg negInfMask;

    MicroAPI::RegTensor<int32_t> negZero;
    MicroAPI::RegTensor<int32_t> maxExpFP32;
    MicroAPI::RegTensor<int32_t> exp0FP32;
    MicroAPI::RegTensor<int32_t> exp1FP32;

    MicroAPI::Duplicate(negZero, NEG_ZERO);

    MicroAPI::Compare<int32_t, CMPMODE::EQ>(negInfMask, (MicroAPI::RegTensor<int32_t>&)Reg, negZero, pregAll32);

    if constexpr (dstType == TPL_DST_TYPE_FP4E1M2) {
        MicroAPI::Muls(Reg, Reg, FOUR, pregAll32);
        MicroAPI::CompareScalar<float, CMPMODE::LT>(specialMask, Reg, 0, pregAll32);
        MicroAPI::Truncate<float, roundMode>(Reg, Reg, pregAll32);
        MicroAPI::Muls(Reg, Reg, ONE_FOURTH, pregAll32);
    } else {
        // fp4x2_e2m1
        MicroAPI::Duplicate(maxExpFP32, MAX_EXP_FOR_FP32);
        MicroAPI::And(exp0FP32, (MicroAPI::RegTensor<int32_t>&)Reg, maxExpFP32, pregAll32);
        MicroAPI::ShiftRights(exp0FP32, exp0FP32, SHR_NUM_FOR_FP32, pregAll32);
        MicroAPI::Adds(exp0FP32, exp0FP32, FP32_BIAS_NEG, pregAll32);
        MicroAPI::Maxs(exp0FP32, exp0FP32, 0, pregAll32);
        MicroAPI::Adds(exp0FP32, exp0FP32, NEG_ONE, pregAll32);
        MicroAPI::Muls(exp1FP32, exp0FP32, NEG_ONE, pregAll32);
        MicroAPI::Adds(exp1FP32, exp1FP32, FP32_BIAS, pregAll32);
        MicroAPI::ShiftLefts(exp1FP32, exp1FP32, SHR_NUM_FOR_FP32, pregAll32);

        MicroAPI::Mul(Reg, Reg, (MicroAPI::RegTensor<float>&)exp1FP32, pregAll32);
        MicroAPI::Adds(exp0FP32, exp0FP32, FP32_BIAS, pregAll32);
        MicroAPI::ShiftLefts(exp0FP32, exp0FP32, SHR_NUM_FOR_FP32, pregAll32);
        MicroAPI::CompareScalar<float, CMPMODE::LT>(specialMask, Reg, 0, pregAll32);
        MicroAPI::Truncate<float, roundMode>(Reg, Reg, pregAll32);
        MicroAPI::Mul(Reg, Reg, (MicroAPI::RegTensor<float>&)exp0FP32, pregAll32);
    }

    MicroAPI::CompareScalar<float, CMPMODE::EQ>(zeroMask, Reg, 0, pregAll32);
    MicroAPI::MaskAnd(zeroMask, specialMask, zeroMask, pregAll32);
    MicroAPI::MaskOr(zeroMask, negInfMask, zeroMask, pregAll32);
    MicroAPI::Select<int32_t>(
        (MicroAPI::RegTensor<int32_t>&)Reg, negZero, (MicroAPI::RegTensor<int32_t>&)Reg, zeroMask);
}

template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale, int64_t dstType, uint64_t scaleAlg>
__aicore__ inline void DynamicDualLevelMxQuantOptimize<xDtype, roundMode, needSmoothScale, dstType, scaleAlg>::CopyOut(
    int64_t yGmAddr, int64_t level0ScaleGmAddr, int64_t level1ScaleGmAddr, int64_t dataLen, int64_t outBurst)
{
    int64_t totalSize = dataLen * outBurst;

    DataCopyExtParams yCopyOutParams = {
        static_cast<uint16_t>(outBurst), static_cast<uint32_t>(dataLen / 2), static_cast<uint32_t>(0),
        static_cast<uint32_t>(0), static_cast<uint32_t>(0)};

    DataCopyExtParams level0ScaleCopyOutParams = {
        static_cast<uint16_t>(1), static_cast<uint32_t>(outBurst * sizeof(float)), static_cast<uint32_t>(0),
        static_cast<uint32_t>(0), static_cast<uint32_t>(0)};

    DataCopyExtParams level1ScaleCopyOutParams = {
        static_cast<uint16_t>(1), static_cast<uint32_t>(ops::CeilDiv(totalSize, level1BlockSize_)),
        static_cast<uint32_t>(0), static_cast<uint32_t>(0), static_cast<uint32_t>(0)};

    LocalTensor<uint8_t> yLocal = outQueue.DeQue<uint8_t>();
    DataCopyPad(yGm_[yGmAddr / 2], yLocal, yCopyOutParams);
    outQueue.FreeTensor(yLocal);

    LocalTensor<uint8_t> outScaleLocal = outScaleQueue.DeQue<uint8_t>();
    LocalTensor<float> level0ScaleLocal = outScaleLocal.ReinterpretCast<float>();
    DataCopyPad(level0ScaleGm_[level0ScaleGmAddr], level0ScaleLocal, level0ScaleCopyOutParams);

    LocalTensor<uint8_t> level1ScaleLocal = outScaleLocal[level0ScaleBufferSize_];
    DataCopyPad(level1ScaleGm_[level1ScaleGmAddr], level1ScaleLocal, level1ScaleCopyOutParams);
    outScaleQueue.FreeTensor(outScaleLocal);
}

} // namespace DynamicDualLevelMxQuant
#endif // DYNAMIC_DUAL_LEVEL_MX_QUANT_OPTIMIZE_H
