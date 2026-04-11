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

#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "dynamic_dual_level_mx_quant_struct.h"
#include "dynamic_dual_level_mx_quant_common.h"
#include "dynamic_dual_level_mx_quant_tilingdata.h"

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
    __simd_vf__ inline void ComputeMxTmpMax(int64_t loopNum, __ubuf__ xDtype* xUbAddr, __ubuf__ xDtype* tmpMaxUbAddr);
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
        int64_t loopNum, __ubuf__ xDtype* xUbAddr, __ubuf__ uint8_t* yAddr,
        __ubuf__ float* level1ScaleReciprocalUbAddr);

protected:
    static constexpr Reg::CastTrait castTraitXdtypetoFp32Zero = {
        Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait castTraitXdtypetoFp32One = {
        Reg::RegLayout::ONE, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait castTraitBF16toFp4Zero = {
        Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, roundMode};
    static constexpr Reg::CastTrait castTraitBF16toFp4Two = {
        Reg::RegLayout::TWO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, roundMode};
    static constexpr Reg::CastTrait castTraitZeroFp32toBF16 = {
        Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
    static constexpr Reg::CastTrait castTraitOneFp32toBF16 = {
        Reg::RegLayout::ONE, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
    static constexpr Reg::CastTrait castTraitCublsHalf2Bf16 = {
        Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
    static constexpr AscendC::Reg::DivSpecificMode mode = {AscendC::Reg::MaskMergeMode::ZEROING, true};

private:
    // tiling data
    const DynamicDualLevelMxQuantOptimizeTilingData* tilingData_{};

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
    yGm_.SetGlobalBuffer((__gm__ uint8_t*)(y));
    smoothScaleGm_.SetGlobalBuffer((__gm__ xDtype*)(smooth_scale));
    level0ScaleGm_.SetGlobalBuffer((__gm__ float*)(level0Scale));
    level1ScaleGm_.SetGlobalBuffer((__gm__ uint8_t*)(level1Scale));

    xBufferSize_ = ubFactor_ * level0BlockSize_ * DIGIT_64 * sizeof(xDtype);
    // 特殊限制只处理20k的尾轴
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

    dstTypeMax_ = tilingData_->dstTypeMax;
    invDstTypeMax_ = tilingData_->invDstTypeMax;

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

    DataCopyPadExtParams<xDtype> padParams{false, 0, static_cast<uint8_t>(0), 0};

    LocalTensor<xDtype> smoothScaleLocal = smoothScaleQueue.AllocTensor<xDtype>();
    DataCopyPad(smoothScaleLocal, smoothScaleGm_[smoothScaleGmOffset], copyInParams1, padParams);
    if (smoothScaleGmOffset != 0) {
        DataCopyExtParams copyInParams2 = {
            static_cast<uint16_t>(1), static_cast<uint32_t>(smoothScaleGmOffset * sizeof(xDtype)),
            static_cast<uint32_t>(0), static_cast<uint32_t>(0), static_cast<uint32_t>(0)};
        DataCopyPad(smoothScaleLocal[dataLen - smoothScaleGmOffset], smoothScaleGm_[0], copyInParams2, padParams);
    }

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
    LocalTensor<uint8_t> y = outQueue.AllocTensor<uint8_t>();
    LocalTensor<uint8_t> outScale = outScaleQueue.AllocTensor<uint8_t>();
    LocalTensor<float> level0Scale = outScale.ReinterpretCast<float>();
    LocalTensor<uint8_t> level1Scale = outScale[level0ScaleBufferSize_];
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
        // 计算64*512个数，需要smoothscale循环多少次能算完
        int32_t smoothScaleLoopNum = DIGIT_64 * level0BlockSize_ / colSize_;
        // 正常循环多少个512
        int32_t normLoopNum = colSize_ / level0BlockSize_;
        int32_t tailLoopNum = (DIGIT_64 * level0BlockSize_ % colSize_) / level0BlockSize_;
        ComputesmoothX(smoothScaleLoopNum, normLoopNum, xUbAddr, smoothScaleUbAddr);
        if (tailLoopNum != 0) {
            ComputesmoothX(
                1, tailLoopNum, xUbAddr + smoothScaleLoopNum * normLoopNum * level0BlockSize_, smoothScaleUbAddr);
        }
    }
    ComputeMxTmpMax(inBurst, xUbAddr, tmpMaxUbAddr);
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
    ComputeY(inBurst, xUbAddr, yUbAddr, level1ScaleReciprocalUbAddr);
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
    int64_t smoothScaleLoopNum, int64_t singleLoopNum, __ubuf__ xDtype* xUbAddr, __ubuf__ xDtype* smoothScaleUbAddr)
{
    Reg::RegTensor<xDtype> x1, x2, x3, x4;
    Reg::RegTensor<xDtype> smoothScale1, smoothScale2, smoothScale3, smoothScale4;
    Reg::MaskReg maskAll16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();

    for (uint16_t i = 0; i < static_cast<uint16_t>(smoothScaleLoopNum); i++) {
        for (uint16_t j = 0; j < static_cast<uint16_t>(singleLoopNum); j++) {
            Reg::DataCopy<xDtype, Reg::LoadDist::DIST_DINTLV_B16>(
                x1, x2, xUbAddr + (i * 2 * singleLoopNum + j * 2) * DIGIT_256);
            Reg::DataCopy<xDtype, Reg::LoadDist::DIST_DINTLV_B16>(
                x3, x4, xUbAddr + (i * 2 * singleLoopNum + j * 2 + 1) * DIGIT_256);

            Reg::DataCopy<xDtype, Reg::LoadDist::DIST_DINTLV_B16>(
                smoothScale1, smoothScale2, smoothScaleUbAddr + ((j * 2) * DIGIT_256));
            Reg::DataCopy<xDtype, Reg::LoadDist::DIST_DINTLV_B16>(
                smoothScale3, smoothScale4, smoothScaleUbAddr + ((j * 2 + 1) * DIGIT_256));
            Reg::Mul(x1, x1, smoothScale1, maskAll16);
            Reg::Mul(x2, x2, smoothScale2, maskAll16);
            Reg::Mul(x3, x3, smoothScale3, maskAll16);
            Reg::Mul(x4, x4, smoothScale4, maskAll16);

            Reg::DataCopy<xDtype, Reg::StoreDist::DIST_INTLV_B16>(
                xUbAddr + (i * 2 * singleLoopNum + j * 2) * DIGIT_256, x1, x2, maskAll16);
            Reg::DataCopy<xDtype, Reg::StoreDist::DIST_INTLV_B16>(
                xUbAddr + (i * 2 * singleLoopNum + j * 2 + 1) * DIGIT_256, x3, x4, maskAll16);
        }
    }
}

template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale, int64_t dstType, uint64_t scaleAlg>
__simd_vf__ inline void
DynamicDualLevelMxQuantOptimize<xDtype, roundMode, needSmoothScale, dstType, scaleAlg>::ComputeMxTmpMax(
    int64_t loopNum, __ubuf__ xDtype* xUbAddr, __ubuf__ xDtype* tmpMaxUbAddr)
{
    __ubuf__ xDtype* tmpMaxAddr = tmpMaxUbAddr;
    Reg::RegTensor<uint16_t> vregZero;
    Reg::RegTensor<uint16_t> absForX;
    Reg::RegTensor<xDtype> x1, x2, x3, x4;
    Reg::RegTensor<xDtype> smoothScale1, smoothScale2, smoothScale3, smoothScale4;
    AscendC::Reg::UnalignReg u1;

    Reg::MaskReg maskAll8 = Reg::CreateMask<uint8_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg maskAll16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();

    Reg::Duplicate(vregZero, 0);
    Reg::Duplicate(absForX, ABS_FOR_UINT16);

    for (uint16_t i = 0; i < 64; i++) {
        Reg::DataCopy<xDtype, Reg::LoadDist::DIST_DINTLV_B16>(x1, x2, xUbAddr + (i * 2) * DIGIT_256);
        Reg::DataCopy<xDtype, Reg::LoadDist::DIST_DINTLV_B16>(x3, x4, xUbAddr + (i * 2 + 1) * DIGIT_256);

        Reg::And((Reg::RegTensor<uint16_t>&)x1, (AscendC::Reg::RegTensor<uint16_t>&)x1, absForX, maskAll16);
        Reg::And((Reg::RegTensor<uint16_t>&)x2, (AscendC::Reg::RegTensor<uint16_t>&)x2, absForX, maskAll16);
        Reg::And((Reg::RegTensor<uint16_t>&)x3, (AscendC::Reg::RegTensor<uint16_t>&)x3, absForX, maskAll16);
        Reg::And((Reg::RegTensor<uint16_t>&)x4, (AscendC::Reg::RegTensor<uint16_t>&)x4, absForX, maskAll16);

        Reg::Max(
            (Reg::RegTensor<uint16_t>&)x1, (Reg::RegTensor<uint16_t>&)x1, (Reg::RegTensor<uint16_t>&)x2, maskAll16);
        Reg::Max(
            (Reg::RegTensor<uint16_t>&)x3, (Reg::RegTensor<uint16_t>&)x3, (Reg::RegTensor<uint16_t>&)x4, maskAll16);

        AscendC::Reg::ReduceMaxWithDataBlock((Reg::RegTensor<uint16_t>&)x1, (Reg::RegTensor<uint16_t>&)x1, maskAll8);
        AscendC::Reg::ReduceMaxWithDataBlock((Reg::RegTensor<uint16_t>&)x3, (Reg::RegTensor<uint16_t>&)x3, maskAll8);

        AscendC::Reg::DataCopyUnAlign<xDtype, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(tmpMaxAddr, x1, u1, 8);
        AscendC::Reg::DataCopyUnAlign<xDtype, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(tmpMaxAddr, x3, u1, 8);
    }
    AscendC::Reg::DataCopyUnAlignPost(tmpMaxAddr, u1, 0);
}

template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale, int64_t dstType, uint64_t scaleAlg>
__simd_vf__ inline void
DynamicDualLevelMxQuantOptimize<xDtype, roundMode, needSmoothScale, dstType, scaleAlg>::ComputeTmpBlockScale(
    int64_t loopNum, __ubuf__ float* level0ScaleReciprocalUbAddr, __ubuf__ xDtype* tmpMaxUbAddr,
    __ubuf__ float* level0ScaleUbAddr, __ubuf__ xDtype* tmpLevel0MaxUbAddr)
{
    __ubuf__ xDtype* tmpLevel0ScaleMaxAddr = tmpLevel0MaxUbAddr;
    Reg::RegTensor<xDtype> scaleMax1, scaleMax2;
    Reg::RegTensor<float> level0Scale, vregOne, vregTmp;
    Reg::RegTensor<uint16_t> vregZero;
    Reg::RegTensor<float> yMaxExp;
    Reg::RegTensor<uint32_t> invalidData;
    AscendC::Reg::UnalignReg u1;

    Reg::Duplicate(vregZero, 0);
    Reg::Duplicate(vregOne, (float)1.0);
    if constexpr (dstType == TPL_DST_TYPE_FP4E2M1) {
        Reg::Duplicate(yMaxExp, FP4_E2M1_MAX);
    } else {
        Reg::Duplicate(yMaxExp, FP4_E1M2_MAX_OPT);
    }
    Reg::Duplicate(invalidData, INVALID_FOR_FP32);

    Reg::MaskReg maskAll8 = Reg::CreateMask<uint8_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg maskAll16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg infMask, invalidDataMask;

    for (uint16_t i = 0; i < 4; i++) {
        Reg::DataCopy(scaleMax1, tmpMaxUbAddr + (i * 2) * DIGIT_128);
        Reg::DataCopy(scaleMax2, tmpMaxUbAddr + (i * 2 + 1) * DIGIT_128);

        AscendC::Reg::ReduceMaxWithDataBlock(
            (Reg::RegTensor<uint16_t>&)scaleMax1, (Reg::RegTensor<uint16_t>&)scaleMax1, maskAll8);
        AscendC::Reg::ReduceMaxWithDataBlock(
            (Reg::RegTensor<uint16_t>&)scaleMax2, (Reg::RegTensor<uint16_t>&)scaleMax2, maskAll8);

        AscendC::Reg::DataCopyUnAlign<xDtype, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
            tmpLevel0ScaleMaxAddr, scaleMax1, u1, 8);
        AscendC::Reg::DataCopyUnAlign<xDtype, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
            tmpLevel0ScaleMaxAddr, scaleMax2, u1, 8);
    }
    AscendC::Reg::DataCopyUnAlignPost(tmpLevel0ScaleMaxAddr, u1, 0);

    AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();

    Reg::DataCopy((Reg::RegTensor<xDtype>&)level0Scale, tmpLevel0MaxUbAddr);
    Reg::Interleave(
        (Reg::RegTensor<uint16_t>&)level0Scale, (Reg::RegTensor<uint16_t>&)vregTmp, (Reg::RegTensor<uint16_t>&)vregZero,
        (Reg::RegTensor<uint16_t>&)level0Scale);

    if constexpr (IsSameType<xDtype, half>::value) {
        Reg::Cast<float, xDtype, castTraitXdtypetoFp32One>(
            level0Scale, (AscendC::Reg::RegTensor<xDtype>&)level0Scale, maskAll16);
    }

    Reg::Mul(level0Scale, level0Scale, (AscendC::Reg::RegTensor<float>&)yMaxExp, maskAll8);

    // 当level0_scale是subnormal和0时，直接赋0
    Reg::Compare<uint32_t, CMPMODE::GE>(
        invalidDataMask, (AscendC::Reg::RegTensor<uint32_t>&)level0Scale, invalidData, maskAll8);
    Reg::Select<float>(level0Scale, level0Scale, (AscendC::Reg::RegTensor<float>&)(vregZero), invalidDataMask);

    // 搬出level0scale
    Reg::DataCopy(level0ScaleUbAddr, level0Scale, maskAll8);
    // 1/scale0
    Reg::Div<float, &mode>(level0Scale, vregOne, level0Scale, invalidDataMask);

    Reg::DataCopy(level0ScaleReciprocalUbAddr, level0Scale, maskAll8);
}

template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale, int64_t dstType, uint64_t scaleAlg>
__simd_vf__ inline void
DynamicDualLevelMxQuantOptimize<xDtype, roundMode, needSmoothScale, dstType, scaleAlg>::ComputeMxScale(
    int64_t loopNum, __ubuf__ float* level0ScaleReciprocalUbAddr, __ubuf__ xDtype* tmpMaxUbAddr,
    __ubuf__ uint8_t* level1ScaleUbAddr, __ubuf__ float* level1ScaleReciprocalUbAddr)
{
    Reg::RegTensor<float> mxMax1, mxMax2, mxMax3, mxMax4, level0ReciprocalScale1, level0ReciprocalScale2,
        level0ReciprocalScale3, level0ReciprocalScale4;
    Reg::RegTensor<xDtype> mxTmp1, mxTmp2;
    Reg::RegTensor<uint16_t> vregZero;
    Reg::RegTensor<float> vregOne;
    Reg::RegTensor<uint16_t> vregInf;
    Reg::RegTensor<uint8_t> yMaxExp;
    Reg::RegTensor<uint8_t> vreg254;
    Reg::RegTensor<uint8_t> vreg255;

    AscendC::Reg::UnalignReg u1;

    Reg::Duplicate(vregZero, 0);
    Reg::Duplicate(vregOne, (float)1.0);
    if constexpr (dstType == TPL_DST_TYPE_FP4E2M1) {
        Reg::Duplicate(yMaxExp, FP4_E2M1_MAX_EXP);
    } else {
        Reg::Duplicate(yMaxExp, FP4_E1M2_MAX_EXP);
    }
    Reg::Duplicate(vregInf, NAN_FOR_FP16);
    Reg::Duplicate(vreg254, (uint8_t)254);
    Reg::Duplicate(vreg255, (uint8_t)0xff);

    Reg::MaskReg maskAll8 = Reg::CreateMask<uint8_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg maskAll16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg subnormMask, invalidDataMask, infMask;

    for (uint16_t i = 0; i < 4; i++) {
        Reg::DataCopy<float, Reg::LoadDist::DIST_E2B_B32>(
            level0ReciprocalScale1, level0ScaleReciprocalUbAddr + i * 16 + 0);
        Reg::DataCopy<float, Reg::LoadDist::DIST_E2B_B32>(
            level0ReciprocalScale3, level0ScaleReciprocalUbAddr + i * 16 + 8);

        // 一个512算出一个level0,16个mxMax,E2B_B32只能将一个level0扩展成8个,所以需要自身Interleave扩展成16
        Reg::Interleave(level0ReciprocalScale1, level0ReciprocalScale2, level0ReciprocalScale1, level0ReciprocalScale1);
        Reg::Interleave(level0ReciprocalScale3, level0ReciprocalScale4, level0ReciprocalScale3, level0ReciprocalScale3);

        // 搬入mxMax
        Reg::DataCopy(mxTmp1, tmpMaxUbAddr + (i * 2) * DIGIT_128);
        Reg::DataCopy(mxTmp2, tmpMaxUbAddr + (i * 2 + 1) * DIGIT_128);

        Reg::Interleave(
            (AscendC::Reg::RegTensor<uint16_t>&)mxMax1, (AscendC::Reg::RegTensor<uint16_t>&)mxMax2, vregZero,
            (AscendC::Reg::RegTensor<uint16_t>&)mxTmp1);
        Reg::Interleave(
            (AscendC::Reg::RegTensor<uint16_t>&)mxMax3, (AscendC::Reg::RegTensor<uint16_t>&)mxMax4, vregZero,
            (AscendC::Reg::RegTensor<uint16_t>&)mxTmp2);

        // half只用补0不等价，得用cast再转一次
        if constexpr (IsSameType<xDtype, half>::value) {
            Reg::Cast<float, xDtype, castTraitXdtypetoFp32One>(
                mxMax1, (AscendC::Reg::RegTensor<xDtype>&)mxMax1, maskAll16);
            Reg::Cast<float, xDtype, castTraitXdtypetoFp32One>(
                mxMax2, (AscendC::Reg::RegTensor<xDtype>&)mxMax2, maskAll16);
            Reg::Cast<float, xDtype, castTraitXdtypetoFp32One>(
                mxMax3, (AscendC::Reg::RegTensor<xDtype>&)mxMax3, maskAll16);
            Reg::Cast<float, xDtype, castTraitXdtypetoFp32One>(
                mxMax4, (AscendC::Reg::RegTensor<xDtype>&)mxMax4, maskAll16);
        }

        Reg::Mul(mxMax1, mxMax1, level0ReciprocalScale1, maskAll8);
        Reg::Mul(mxMax2, mxMax2, level0ReciprocalScale2, maskAll8);
        Reg::Mul(mxMax3, mxMax3, level0ReciprocalScale3, maskAll8);
        Reg::Mul(mxMax4, mxMax4, level0ReciprocalScale4, maskAll8);

        Reg::ShiftRights(
            (AscendC::Reg::RegTensor<uint32_t>&)mxMax1, (AscendC::Reg::RegTensor<uint32_t>&)mxMax1, SHR_NUM_FOR_FP32,
            maskAll16);
        Reg::ShiftRights(
            (AscendC::Reg::RegTensor<uint32_t>&)mxMax2, (AscendC::Reg::RegTensor<uint32_t>&)mxMax2, SHR_NUM_FOR_FP32,
            maskAll16);
        Reg::ShiftRights(
            (AscendC::Reg::RegTensor<uint32_t>&)mxMax3, (AscendC::Reg::RegTensor<uint32_t>&)mxMax3, SHR_NUM_FOR_FP32,
            maskAll16);
        Reg::ShiftRights(
            (AscendC::Reg::RegTensor<uint32_t>&)mxMax4, (AscendC::Reg::RegTensor<uint32_t>&)mxMax4, SHR_NUM_FOR_FP32,
            maskAll16);

        AscendC::Reg::DeInterleave(
            (Reg::RegTensor<uint16_t>&)mxTmp1, (Reg::RegTensor<uint16_t>&)mxMax1, (Reg::RegTensor<uint16_t>&)mxMax1,
            (Reg::RegTensor<uint16_t>&)mxMax2);
        AscendC::Reg::DeInterleave(
            (Reg::RegTensor<uint16_t>&)mxTmp2, (Reg::RegTensor<uint16_t>&)mxMax3, (Reg::RegTensor<uint16_t>&)mxMax3,
            (Reg::RegTensor<uint16_t>&)mxMax4);
        AscendC::Reg::DeInterleave(
            (Reg::RegTensor<uint8_t>&)mxTmp1, (Reg::RegTensor<uint8_t>&)mxMax1, (Reg::RegTensor<uint8_t>&)mxTmp1,
            (Reg::RegTensor<uint8_t>&)mxTmp2);

        Reg::Compare<uint8_t, CMPMODE::LT>(subnormMask, (Reg::RegTensor<uint8_t>&)mxTmp1, yMaxExp, maskAll8);
        Reg::Compare<uint8_t, CMPMODE::EQ>(infMask, (Reg::RegTensor<uint8_t>&)mxTmp1, vreg255, maskAll8);

        Reg::Sub((Reg::RegTensor<uint8_t>&)mxTmp2, (Reg::RegTensor<uint8_t>&)mxTmp1, yMaxExp, maskAll8);

        Reg::Select<uint8_t>(
            (Reg::RegTensor<uint8_t>&)mxTmp1, (Reg::RegTensor<uint8_t>&)vregZero, (Reg::RegTensor<uint8_t>&)mxTmp2,
            subnormMask);
        Reg::Select<uint8_t>(
            (Reg::RegTensor<uint8_t>&)mxTmp1, (Reg::RegTensor<uint8_t>&)vregInf, (Reg::RegTensor<uint8_t>&)mxTmp1,
            infMask);

        Reg::DataCopy(level1ScaleUbAddr + 256 * i, (Reg::RegTensor<uint8_t>&)mxTmp1, maskAll8);

        Reg::Sub((Reg::RegTensor<uint8_t>&)mxTmp1, vreg254, (Reg::RegTensor<uint8_t>&)mxTmp1, maskAll8);

        Reg::Interleave(
            (Reg::RegTensor<uint8_t>&)mxTmp2, (Reg::RegTensor<uint8_t>&)mxTmp1, (Reg::RegTensor<uint8_t>&)mxTmp1,
            (Reg::RegTensor<uint8_t>&)vregZero);

        Reg::Interleave(
            (AscendC::Reg::RegTensor<uint16_t>&)mxMax1, (AscendC::Reg::RegTensor<uint16_t>&)mxMax2,
            (AscendC::Reg::RegTensor<uint16_t>&)mxTmp2, (AscendC::Reg::RegTensor<uint16_t>&)vregZero);

        Reg::Interleave(
            (AscendC::Reg::RegTensor<uint16_t>&)mxMax3, (AscendC::Reg::RegTensor<uint16_t>&)mxMax4,
            (AscendC::Reg::RegTensor<uint16_t>&)mxTmp1, (AscendC::Reg::RegTensor<uint16_t>&)vregZero);

        Reg::ShiftLefts(
            (AscendC::Reg::RegTensor<uint32_t>&)mxMax1, (AscendC::Reg::RegTensor<uint32_t>&)mxMax1, SHR_NUM_FOR_FP32,
            maskAll8);
        Reg::ShiftLefts(
            (AscendC::Reg::RegTensor<uint32_t>&)mxMax2, (AscendC::Reg::RegTensor<uint32_t>&)mxMax2, SHR_NUM_FOR_FP32,
            maskAll8);
        Reg::ShiftLefts(
            (AscendC::Reg::RegTensor<uint32_t>&)mxMax3, (AscendC::Reg::RegTensor<uint32_t>&)mxMax3, SHR_NUM_FOR_FP32,
            maskAll8);
        Reg::ShiftLefts(
            (AscendC::Reg::RegTensor<uint32_t>&)mxMax4, (AscendC::Reg::RegTensor<uint32_t>&)mxMax4, SHR_NUM_FOR_FP32,
            maskAll8);

        Reg::Mul(mxMax1, mxMax1, level0ReciprocalScale1, maskAll8);
        Reg::Mul(mxMax2, mxMax2, level0ReciprocalScale2, maskAll8);
        Reg::Mul(mxMax3, mxMax3, level0ReciprocalScale3, maskAll8);
        Reg::Mul(mxMax4, mxMax4, level0ReciprocalScale4, maskAll8);

        Reg::DataCopy(level1ScaleReciprocalUbAddr + 64 * (i * 4 + 0), mxMax1, maskAll8);
        Reg::DataCopy(level1ScaleReciprocalUbAddr + 64 * (i * 4 + 1), mxMax2, maskAll8);
        Reg::DataCopy(level1ScaleReciprocalUbAddr + 64 * (i * 4 + 2), mxMax3, maskAll8);
        Reg::DataCopy(level1ScaleReciprocalUbAddr + 64 * (i * 4 + 3), mxMax4, maskAll8);
    }
}

template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale, int64_t dstType, uint64_t scaleAlg>
__simd_vf__ inline void
DynamicDualLevelMxQuantOptimize<xDtype, roundMode, needSmoothScale, dstType, scaleAlg>::ComputeMxScaleDynamicDtypeRange(
    int64_t loopNum, __ubuf__ float* level0ScaleReciprocalUbAddr, __ubuf__ xDtype* tmpMaxUbAddr,
    __ubuf__ uint8_t* level1ScaleUbAddr, __ubuf__ float* level1ScaleReciprocalUbAddr)
{
    Reg::RegTensor<float> ddrMax1, ddrMax2, ddrMax3, ddrMax4, level0ReciprocalScale1, level0ReciprocalScale2,
        level0ReciprocalScale3, level0ReciprocalScale4;
    Reg::RegTensor<xDtype> tmpMax1, tmpMax2;
    Reg::RegTensor<uint16_t> mxMaxBf16_1, mxMaxBf16_2, mxMaxBf16_3, mxMaxBf16_4;
    Reg::RegTensor<uint16_t> mxMaxAbs1, mxMaxAbs2;
    Reg::RegTensor<uint16_t> mxMaxExpAdd1, mxMaxExpAdd2;
    Reg::RegTensor<uint16_t> mxMaxExpOnly1, mxMaxExpOnly2;
    Reg::RegTensor<uint16_t> sharedExp1, sharedExp2;
    Reg::RegTensor<uint16_t> mxScaleB16_1, mxScaleB16_2;
    Reg::RegTensor<uint8_t> mxScaleB8_1, mxScaleB8_2;
    Reg::RegTensor<uint16_t> reversedShareExp1, reversedShareExp2;
    Reg::RegTensor<uint16_t> vregZero;
    Reg::RegTensor<uint16_t> absMask16Bit;
    Reg::RegTensor<uint16_t> subValue;
    Reg::RegTensor<uint16_t> yMaxExp;
    Reg::RegTensor<uint16_t> nanE8M0;
    Reg::RegTensor<uint16_t> biasE8M0;
    Reg::RegTensor<uint16_t> nanBF16;
    Reg::RegTensor<uint16_t> specialExp;
    Reg::RegTensor<uint16_t> expMaskBF16;
    Reg::RegTensor<uint8_t> vreg254;

    Reg::Duplicate(vregZero, 0);
    Reg::Duplicate(absMask16Bit, ABS_MASK_FOR_16BIT);
    Reg::Duplicate(subValue, subValueBit_);
    Reg::Duplicate(vreg254, (uint8_t)254);
    if constexpr (dstType == TPL_DST_TYPE_FP4E2M1) {
        Reg::Duplicate(yMaxExp, FP4_E2M1_BF16_MAX_EXP);
    } else {
        Reg::Duplicate(yMaxExp, FP4_E1M2_MAX_EXP);
    }
    Reg::Duplicate(nanE8M0, NAN_FOR_FP8_E8M0);
    Reg::Duplicate(biasE8M0, BF16_EXP_BIAS);
    Reg::Duplicate(nanBF16, NAN_CUSTOMIZATION);
    Reg::Duplicate(specialExp, SPECIAL_EXP_THRESHOLD);
    Reg::Duplicate(expMaskBF16, INF_FOR_BF16);

    Reg::MaskReg maskAll8 = Reg::CreateMask<uint8_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg maskAll16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg subnormMask1, subnormMask2, infMask1, infMask2, zeroMask1, zeroMask2, specialDataMask1,
        specialDataMask2;

    for (uint16_t i = 0; i < 4; i++) {
        Reg::DataCopy<float, Reg::LoadDist::DIST_E2B_B32>(
            level0ReciprocalScale1, level0ScaleReciprocalUbAddr + i * 16 + 0);
        Reg::DataCopy<float, Reg::LoadDist::DIST_E2B_B32>(
            level0ReciprocalScale3, level0ScaleReciprocalUbAddr + i * 16 + 8);

        Reg::Interleave(level0ReciprocalScale1, level0ReciprocalScale2, level0ReciprocalScale1, level0ReciprocalScale1);
        Reg::Interleave(level0ReciprocalScale3, level0ReciprocalScale4, level0ReciprocalScale3, level0ReciprocalScale3);

        Reg::DataCopy(tmpMax1, tmpMaxUbAddr + (i * 2) * DIGIT_128);
        Reg::DataCopy(tmpMax2, tmpMaxUbAddr + (i * 2 + 1) * DIGIT_128);

        Reg::Interleave(
            (AscendC::Reg::RegTensor<uint16_t>&)ddrMax1, (AscendC::Reg::RegTensor<uint16_t>&)ddrMax2, vregZero,
            (AscendC::Reg::RegTensor<uint16_t>&)tmpMax1);
        Reg::Interleave(
            (AscendC::Reg::RegTensor<uint16_t>&)ddrMax3, (AscendC::Reg::RegTensor<uint16_t>&)ddrMax4, vregZero,
            (AscendC::Reg::RegTensor<uint16_t>&)tmpMax2);

        if constexpr (IsSameType<xDtype, half>::value) {
            Reg::Cast<float, xDtype, castTraitXdtypetoFp32One>(
                ddrMax1, (AscendC::Reg::RegTensor<xDtype>&)ddrMax1, maskAll16);
            Reg::Cast<float, xDtype, castTraitXdtypetoFp32One>(
                ddrMax2, (AscendC::Reg::RegTensor<xDtype>&)ddrMax2, maskAll16);
            Reg::Cast<float, xDtype, castTraitXdtypetoFp32One>(
                ddrMax3, (AscendC::Reg::RegTensor<xDtype>&)ddrMax3, maskAll16);
            Reg::Cast<float, xDtype, castTraitXdtypetoFp32One>(
                ddrMax4, (AscendC::Reg::RegTensor<xDtype>&)ddrMax4, maskAll16);
        }

        Reg::Mul(ddrMax1, ddrMax1, level0ReciprocalScale1, maskAll8);
        Reg::Mul(ddrMax2, ddrMax2, level0ReciprocalScale2, maskAll8);
        Reg::Mul(ddrMax3, ddrMax3, level0ReciprocalScale3, maskAll8);
        Reg::Mul(ddrMax4, ddrMax4, level0ReciprocalScale4, maskAll8);

        Reg::Cast<bfloat16_t, float, castTraitZeroFp32toBF16>(
            (AscendC::Reg::RegTensor<bfloat16_t>&)ddrMax1, ddrMax1, maskAll8);
        Reg::Cast<bfloat16_t, float, castTraitZeroFp32toBF16>(
            (AscendC::Reg::RegTensor<bfloat16_t>&)ddrMax2, ddrMax2, maskAll8);
        Reg::Cast<bfloat16_t, float, castTraitZeroFp32toBF16>(
            (AscendC::Reg::RegTensor<bfloat16_t>&)ddrMax3, ddrMax3, maskAll8);
        Reg::Cast<bfloat16_t, float, castTraitZeroFp32toBF16>(
            (AscendC::Reg::RegTensor<bfloat16_t>&)ddrMax4, ddrMax4, maskAll8);

        AscendC::Reg::DeInterleave(
            (Reg::RegTensor<uint16_t>&)tmpMax1, (Reg::RegTensor<uint16_t>&)ddrMax1, (Reg::RegTensor<uint16_t>&)ddrMax1,
            (Reg::RegTensor<uint16_t>&)ddrMax2);
        AscendC::Reg::DeInterleave(
            (Reg::RegTensor<uint16_t>&)tmpMax2, (Reg::RegTensor<uint16_t>&)ddrMax3, (Reg::RegTensor<uint16_t>&)ddrMax3,
            (Reg::RegTensor<uint16_t>&)ddrMax4);

        // 提指数位
        Reg::And((Reg::RegTensor<uint16_t>&)ddrMax1, (Reg::RegTensor<uint16_t>&)tmpMax1, expMaskBF16, maskAll16);
        Reg::And((Reg::RegTensor<uint16_t>&)ddrMax2, (Reg::RegTensor<uint16_t>&)tmpMax2, expMaskBF16, maskAll16);

        Reg::Compare<uint16_t, CMPMODE::LT>(subnormMask1, (Reg::RegTensor<uint16_t>&)ddrMax1, yMaxExp, maskAll16);
        Reg::Compare<uint16_t, CMPMODE::EQ>(infMask1, (Reg::RegTensor<uint16_t>&)ddrMax1, expMaskBF16, maskAll16);

        // 进位后的结果（尾数进位可能导致指数变化）
        Reg::Sub((Reg::RegTensor<uint16_t>&)tmpMax1, (Reg::RegTensor<uint16_t>&)tmpMax1, subValue, maskAll16);
        // 右移7位，BF16的指数位移到了末8位
        Reg::ShiftRights(
            (Reg::RegTensor<uint16_t>&)tmpMax1, (Reg::RegTensor<uint16_t>&)tmpMax1, SHR_NUM_FOR_BF16, maskAll16);
        Reg::Select<uint16_t>(
            (Reg::RegTensor<uint16_t>&)tmpMax1, nanE8M0, (Reg::RegTensor<uint16_t>&)tmpMax1, infMask1);
        Reg::Select<uint16_t>(
            (Reg::RegTensor<uint16_t>&)tmpMax1, vregZero, (Reg::RegTensor<uint16_t>&)tmpMax1, subnormMask1);

        Reg::Compare<uint16_t, CMPMODE::LT>(subnormMask2, (Reg::RegTensor<uint16_t>&)ddrMax2, yMaxExp, maskAll16);
        Reg::Compare<uint16_t, CMPMODE::EQ>(infMask2, (Reg::RegTensor<uint16_t>&)ddrMax2, expMaskBF16, maskAll16);

        // 进位后的结果（尾数进位可能导致指数变化）
        Reg::Sub((Reg::RegTensor<uint16_t>&)tmpMax2, (Reg::RegTensor<uint16_t>&)tmpMax2, subValue, maskAll16);
        // 右移7位，BF16的指数位移到了末8位
        Reg::ShiftRights(
            (Reg::RegTensor<uint16_t>&)tmpMax2, (Reg::RegTensor<uint16_t>&)tmpMax2, SHR_NUM_FOR_BF16, maskAll16);
        Reg::Select<uint16_t>(
            (Reg::RegTensor<uint16_t>&)tmpMax2, nanE8M0, (Reg::RegTensor<uint16_t>&)tmpMax2, infMask2);
        Reg::Select<uint16_t>(
            (Reg::RegTensor<uint16_t>&)tmpMax2, vregZero, (Reg::RegTensor<uint16_t>&)tmpMax2, subnormMask2);

        AscendC::Reg::DeInterleave(
            (Reg::RegTensor<uint8_t>&)tmpMax1, (Reg::RegTensor<uint8_t>&)ddrMax1, (Reg::RegTensor<uint8_t>&)tmpMax1,
            (Reg::RegTensor<uint8_t>&)tmpMax2);

        Reg::DataCopy(level1ScaleUbAddr + 256 * i, (Reg::RegTensor<uint8_t>&)tmpMax1, maskAll8);

        Reg::Sub((Reg::RegTensor<uint8_t>&)tmpMax1, vreg254, (Reg::RegTensor<uint8_t>&)tmpMax1, maskAll8);

        Reg::Interleave(
            (Reg::RegTensor<uint8_t>&)tmpMax2, (Reg::RegTensor<uint8_t>&)tmpMax1, (Reg::RegTensor<uint8_t>&)tmpMax1,
            (Reg::RegTensor<uint8_t>&)vregZero);

        Reg::Interleave(
            (AscendC::Reg::RegTensor<uint16_t>&)ddrMax1, (AscendC::Reg::RegTensor<uint16_t>&)ddrMax2,
            (AscendC::Reg::RegTensor<uint16_t>&)tmpMax2, (AscendC::Reg::RegTensor<uint16_t>&)vregZero);

        Reg::Interleave(
            (AscendC::Reg::RegTensor<uint16_t>&)ddrMax3, (AscendC::Reg::RegTensor<uint16_t>&)ddrMax4,
            (AscendC::Reg::RegTensor<uint16_t>&)tmpMax1, (AscendC::Reg::RegTensor<uint16_t>&)vregZero);

        Reg::ShiftLefts(
            (AscendC::Reg::RegTensor<uint32_t>&)ddrMax1, (AscendC::Reg::RegTensor<uint32_t>&)ddrMax1, SHR_NUM_FOR_FP32,
            maskAll8);
        Reg::ShiftLefts(
            (AscendC::Reg::RegTensor<uint32_t>&)ddrMax2, (AscendC::Reg::RegTensor<uint32_t>&)ddrMax2, SHR_NUM_FOR_FP32,
            maskAll8);
        Reg::ShiftLefts(
            (AscendC::Reg::RegTensor<uint32_t>&)ddrMax3, (AscendC::Reg::RegTensor<uint32_t>&)ddrMax3, SHR_NUM_FOR_FP32,
            maskAll8);
        Reg::ShiftLefts(
            (AscendC::Reg::RegTensor<uint32_t>&)ddrMax4, (AscendC::Reg::RegTensor<uint32_t>&)ddrMax4, SHR_NUM_FOR_FP32,
            maskAll8);

        Reg::Mul(ddrMax1, ddrMax1, level0ReciprocalScale1, maskAll8);
        Reg::Mul(ddrMax2, ddrMax2, level0ReciprocalScale2, maskAll8);
        Reg::Mul(ddrMax3, ddrMax3, level0ReciprocalScale3, maskAll8);
        Reg::Mul(ddrMax4, ddrMax4, level0ReciprocalScale4, maskAll8);

        Reg::DataCopy(level1ScaleReciprocalUbAddr + 64 * (i * 4 + 0), ddrMax1, maskAll8);
        Reg::DataCopy(level1ScaleReciprocalUbAddr + 64 * (i * 4 + 1), ddrMax2, maskAll8);
        Reg::DataCopy(level1ScaleReciprocalUbAddr + 64 * (i * 4 + 2), ddrMax3, maskAll8);
        Reg::DataCopy(level1ScaleReciprocalUbAddr + 64 * (i * 4 + 3), ddrMax4, maskAll8);
    }
}

template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale, int64_t dstType, uint64_t scaleAlg>
__simd_vf__ inline void
DynamicDualLevelMxQuantOptimize<xDtype, roundMode, needSmoothScale, dstType, scaleAlg>::ComputeMxScalecuBLAS(
    int64_t loopNum, __ubuf__ float* level0ScaleReciprocalUbAddr, __ubuf__ xDtype* tmpMaxUbAddr,
    __ubuf__ uint8_t* level1ScaleUbAddr, __ubuf__ float* level1ScaleReciprocalUbAddr)
{
    Reg::RegTensor<float> cublasMax1, cublasMax2, cublasMax3, cublasMax4, level0ReciprocalScale1,
        level0ReciprocalScale2, level0ReciprocalScale3, level0ReciprocalScale4;
    Reg::RegTensor<xDtype> cublasTmp1, cublasTmp2;
    Reg::RegTensor<uint16_t> mxMaxAbs1, mxMaxAbs2;
    Reg::RegTensor<uint32_t> expFP32_1, expFP32_2, expFP32_3, expFP32_4, expFP32AddOne_1, expFP32AddOne_2;
    Reg::RegTensor<uint32_t> manFP32_1, manFP32_2, manFP32_3, manFP32_4;
    Reg::RegTensor<uint16_t> mxScale16_1, mxScale16_2, mxScale16_3, mxScale16_4;
    Reg::RegTensor<uint8_t> mxScaleB8_1, mxScaleB8_2;
    Reg::RegTensor<uint16_t> reversedShareExp1, reversedShareExp2;
    Reg::RegTensor<uint16_t> vregZero;
    Reg::RegTensor<uint16_t> absMask16Bit;
    Reg::RegTensor<uint32_t> manMaskFP32;
    Reg::RegTensor<uint16_t> maxEleRegTensor;
    Reg::RegTensor<uint16_t> biasRegTensor;
    Reg::RegTensor<uint16_t> nanRegTensor;
    Reg::RegTensor<uint16_t> specialExpRegTensor;
    Reg::RegTensor<float> invDstTypeMaxReg;
    Reg::RegTensor<uint8_t> vreg254;

    Reg::Duplicate(vreg254, (uint8_t)254);
    Reg::Duplicate(vregZero, 0);
    Reg::Duplicate(absMask16Bit, ABS_MASK_FOR_16BIT);
    Reg::Duplicate(manMaskFP32, MAN_MASK_FP32);
    Reg::Duplicate(maxEleRegTensor, MAX_EXP_FOR_BF16);
    Reg::Duplicate(biasRegTensor, BF16_EXP_BIAS);
    Reg::Duplicate(nanRegTensor, NAN_CUSTOMIZATION);
    Reg::Duplicate(specialExpRegTensor, SPECIAL_EXP_THRESHOLD);
    Reg::Duplicate(invDstTypeMaxReg, invDstTypeMax_);

    Reg::MaskReg maskAll8 = Reg::CreateMask<uint8_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg maskAll16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg maskAll32 = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg infMask1, infMask2, zeroMask1, zeroMask2, specialDataMask1, specialDataMask2;
    Reg::MaskReg p1, p2, p3, p4;

    for (uint16_t i = 0; i < 4; i++) {
        Reg::DataCopy<float, Reg::LoadDist::DIST_E2B_B32>(
            level0ReciprocalScale1, level0ScaleReciprocalUbAddr + i * 16 + 0);
        Reg::DataCopy<float, Reg::LoadDist::DIST_E2B_B32>(
            level0ReciprocalScale3, level0ScaleReciprocalUbAddr + i * 16 + 8);

        Reg::Interleave(level0ReciprocalScale1, level0ReciprocalScale2, level0ReciprocalScale1, level0ReciprocalScale1);
        Reg::Interleave(level0ReciprocalScale3, level0ReciprocalScale4, level0ReciprocalScale3, level0ReciprocalScale3);

        Reg::DataCopy(cublasTmp1, tmpMaxUbAddr + (i * 2) * DIGIT_128);
        Reg::DataCopy(cublasTmp2, tmpMaxUbAddr + (i * 2 + 1) * DIGIT_128);

        Reg::Interleave(
            (AscendC::Reg::RegTensor<uint16_t>&)cublasMax1, (AscendC::Reg::RegTensor<uint16_t>&)cublasMax2, vregZero,
            (AscendC::Reg::RegTensor<uint16_t>&)cublasTmp1);
        Reg::Interleave(
            (AscendC::Reg::RegTensor<uint16_t>&)cublasMax3, (AscendC::Reg::RegTensor<uint16_t>&)cublasMax4, vregZero,
            (AscendC::Reg::RegTensor<uint16_t>&)cublasTmp2);

        // half只用补0不等价，得用cast再转一次
        if constexpr (IsSameType<xDtype, half>::value) {
            Reg::Cast<float, xDtype, castTraitXdtypetoFp32One>(
                cublasMax1, (AscendC::Reg::RegTensor<xDtype>&)cublasMax1, maskAll16);
            Reg::Cast<float, xDtype, castTraitXdtypetoFp32One>(
                cublasMax2, (AscendC::Reg::RegTensor<xDtype>&)cublasMax2, maskAll16);
            Reg::Cast<float, xDtype, castTraitXdtypetoFp32One>(
                cublasMax3, (AscendC::Reg::RegTensor<xDtype>&)cublasMax3, maskAll16);
            Reg::Cast<float, xDtype, castTraitXdtypetoFp32One>(
                cublasMax4, (AscendC::Reg::RegTensor<xDtype>&)cublasMax4, maskAll16);
        }

        // 得到实际的量化后的max
        Reg::Mul(cublasMax1, cublasMax1, level0ReciprocalScale1, maskAll8);
        Reg::Mul(cublasMax2, cublasMax2, level0ReciprocalScale2, maskAll8);
        Reg::Mul(cublasMax3, cublasMax3, level0ReciprocalScale3, maskAll8);
        Reg::Mul(cublasMax4, cublasMax4, level0ReciprocalScale4, maskAll8);

        Reg::Mul(cublasMax1, cublasMax1, invDstTypeMaxReg, maskAll8);
        Reg::Mul(cublasMax2, cublasMax2, invDstTypeMaxReg, maskAll8);
        Reg::Mul(cublasMax3, cublasMax3, invDstTypeMaxReg, maskAll8);
        Reg::Mul(cublasMax4, cublasMax4, invDstTypeMaxReg, maskAll8);

        // 提取指数 E_int
        Reg::ShiftRights(expFP32_1, (Reg::RegTensor<uint32_t>&)cublasMax1, SHR_NUM_FOR_FP32, maskAll32);
        Reg::ShiftRights(expFP32_2, (Reg::RegTensor<uint32_t>&)cublasMax2, SHR_NUM_FOR_FP32, maskAll32);
        Reg::ShiftRights(expFP32_3, (Reg::RegTensor<uint32_t>&)cublasMax3, SHR_NUM_FOR_FP32, maskAll32);
        Reg::ShiftRights(expFP32_4, (Reg::RegTensor<uint32_t>&)cublasMax4, SHR_NUM_FOR_FP32, maskAll32);

        // 提取尾数 M_fixp
        Reg::And(manFP32_1, (Reg::RegTensor<uint32_t>&)cublasMax1, manMaskFP32, maskAll32);
        Reg::And(manFP32_2, (Reg::RegTensor<uint32_t>&)cublasMax2, manMaskFP32, maskAll32);
        Reg::And(manFP32_3, (Reg::RegTensor<uint32_t>&)cublasMax3, manMaskFP32, maskAll32);
        Reg::And(manFP32_4, (Reg::RegTensor<uint32_t>&)cublasMax4, manMaskFP32, maskAll32);

        // 条件判断：exp > 0 && exp < 254 && man > 0 时 exp + 1
        Reg::CompareScalar<uint32_t, CMPMODE::GT>(p1, expFP32_1, NUMBER_ZERO, maskAll32);
        Reg::CompareScalar<uint32_t, CMPMODE::LT>(p1, expFP32_1, NUMBER_TWO_FIVE_FOUR, p1);
        Reg::CompareScalar<uint32_t, CMPMODE::GT>(p1, manFP32_1, NUMBER_ZERO, p1);
        Reg::Adds((Reg::RegTensor<uint32_t>&)cublasMax1, expFP32_1, 1, p1);
        Reg::Select(expFP32_1, (Reg::RegTensor<uint32_t>&)cublasMax1, expFP32_1, p1);

        Reg::CompareScalar<uint32_t, CMPMODE::GT>(p2, expFP32_2, NUMBER_ZERO, maskAll32);
        Reg::CompareScalar<uint32_t, CMPMODE::LT>(p2, expFP32_2, NUMBER_TWO_FIVE_FOUR, p2);
        Reg::CompareScalar<uint32_t, CMPMODE::GT>(p2, manFP32_2, NUMBER_ZERO, p2);
        Reg::Adds((Reg::RegTensor<uint32_t>&)cublasMax2, expFP32_2, 1, p2);
        Reg::Select(expFP32_2, (Reg::RegTensor<uint32_t>&)cublasMax2, expFP32_2, p2);

        Reg::CompareScalar<uint32_t, CMPMODE::GT>(p3, expFP32_3, NUMBER_ZERO, maskAll32);
        Reg::CompareScalar<uint32_t, CMPMODE::LT>(p3, expFP32_3, NUMBER_TWO_FIVE_FOUR, p3);
        Reg::CompareScalar<uint32_t, CMPMODE::GT>(p3, manFP32_3, NUMBER_ZERO, p3);
        Reg::Adds((Reg::RegTensor<uint32_t>&)cublasMax3, expFP32_3, 1, p3);
        Reg::Select(expFP32_3, (Reg::RegTensor<uint32_t>&)cublasMax3, expFP32_3, p3);

        Reg::CompareScalar<uint32_t, CMPMODE::GT>(p4, expFP32_4, NUMBER_ZERO, maskAll32);
        Reg::CompareScalar<uint32_t, CMPMODE::LT>(p4, expFP32_4, NUMBER_TWO_FIVE_FOUR, p4);
        Reg::CompareScalar<uint32_t, CMPMODE::GT>(p4, manFP32_4, NUMBER_ZERO, p4);
        Reg::Adds((Reg::RegTensor<uint32_t>&)cublasMax4, expFP32_4, 1, p4);
        Reg::Select(expFP32_4, (Reg::RegTensor<uint32_t>&)cublasMax4, expFP32_4, p4);

        Reg::DeInterleave(
            (Reg::RegTensor<uint16_t>&)cublasTmp1, (Reg::RegTensor<uint16_t>&)expFP32_1,
            (Reg::RegTensor<uint16_t>&)expFP32_1, (Reg::RegTensor<uint16_t>&)expFP32_2);
        Reg::DeInterleave(
            (Reg::RegTensor<uint16_t>&)cublasTmp2, (Reg::RegTensor<uint16_t>&)expFP32_3,
            (Reg::RegTensor<uint16_t>&)expFP32_3, (Reg::RegTensor<uint16_t>&)expFP32_4);
        Reg::DeInterleave(
            (Reg::RegTensor<uint8_t>&)cublasTmp1, (Reg::RegTensor<uint8_t>&)expFP32_1,
            (Reg::RegTensor<uint8_t>&)cublasTmp1, (Reg::RegTensor<uint8_t>&)cublasTmp2);

        Reg::DataCopy(level1ScaleUbAddr + 256 * i, (Reg::RegTensor<uint8_t>&)cublasTmp1, maskAll8);

        Reg::Sub((Reg::RegTensor<uint8_t>&)cublasTmp1, vreg254, (Reg::RegTensor<uint8_t>&)cublasTmp1, maskAll8);

        Reg::Interleave(
            (Reg::RegTensor<uint8_t>&)cublasTmp2, (Reg::RegTensor<uint8_t>&)cublasTmp1,
            (Reg::RegTensor<uint8_t>&)cublasTmp1, (Reg::RegTensor<uint8_t>&)vregZero);

        Reg::Interleave(
            (AscendC::Reg::RegTensor<uint16_t>&)cublasMax1, (AscendC::Reg::RegTensor<uint16_t>&)cublasMax2,
            (AscendC::Reg::RegTensor<uint16_t>&)cublasTmp2, (AscendC::Reg::RegTensor<uint16_t>&)vregZero);

        Reg::Interleave(
            (AscendC::Reg::RegTensor<uint16_t>&)cublasMax3, (AscendC::Reg::RegTensor<uint16_t>&)cublasMax4,
            (AscendC::Reg::RegTensor<uint16_t>&)cublasTmp1, (AscendC::Reg::RegTensor<uint16_t>&)vregZero);

        Reg::ShiftLefts(
            (AscendC::Reg::RegTensor<uint32_t>&)cublasMax1, (AscendC::Reg::RegTensor<uint32_t>&)cublasMax1,
            SHR_NUM_FOR_FP32, maskAll8);
        Reg::ShiftLefts(
            (AscendC::Reg::RegTensor<uint32_t>&)cublasMax2, (AscendC::Reg::RegTensor<uint32_t>&)cublasMax2,
            SHR_NUM_FOR_FP32, maskAll8);
        Reg::ShiftLefts(
            (AscendC::Reg::RegTensor<uint32_t>&)cublasMax3, (AscendC::Reg::RegTensor<uint32_t>&)cublasMax3,
            SHR_NUM_FOR_FP32, maskAll8);
        Reg::ShiftLefts(
            (AscendC::Reg::RegTensor<uint32_t>&)cublasMax4, (AscendC::Reg::RegTensor<uint32_t>&)cublasMax4,
            SHR_NUM_FOR_FP32, maskAll8);

        Reg::Mul(cublasMax1, cublasMax1, level0ReciprocalScale1, maskAll8);
        Reg::Mul(cublasMax2, cublasMax2, level0ReciprocalScale2, maskAll8);
        Reg::Mul(cublasMax3, cublasMax3, level0ReciprocalScale3, maskAll8);
        Reg::Mul(cublasMax4, cublasMax4, level0ReciprocalScale4, maskAll8);

        Reg::DataCopy(level1ScaleReciprocalUbAddr + 64 * (i * 4 + 0), cublasMax1, maskAll8);
        Reg::DataCopy(level1ScaleReciprocalUbAddr + 64 * (i * 4 + 1), cublasMax2, maskAll8);
        Reg::DataCopy(level1ScaleReciprocalUbAddr + 64 * (i * 4 + 2), cublasMax3, maskAll8);
        Reg::DataCopy(level1ScaleReciprocalUbAddr + 64 * (i * 4 + 3), cublasMax4, maskAll8);
    }
}

template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale, int64_t dstType, uint64_t scaleAlg>
__simd_vf__ inline void
DynamicDualLevelMxQuantOptimize<xDtype, roundMode, needSmoothScale, dstType, scaleAlg>::ComputeY(
    int64_t loopNum, __ubuf__ xDtype* xUbAddr, __ubuf__ uint8_t* yAddr, __ubuf__ float* level1ScaleReciprocalUbAddr)
{
    Reg::RegTensor<xDtype> x1, x2, x3, x4;
    Reg::RegTensor<float> x11, x21, x31, x41, x12, x22, x32, x42;
    Reg::RegTensor<float> mxScaleReciprocal1, mxScaleReciprocal2;
    Reg::RegTensor<xDtype> smoothScale1, smoothScale2, smoothScale3, smoothScale4;
    Reg::MaskReg maskAll8 = Reg::CreateMask<uint8_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg maskAll16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();

    for (uint16_t i = 0; i < 64; i++) {
        Reg::DataCopy<float, Reg::LoadDist::DIST_E2B_B32>(mxScaleReciprocal1, level1ScaleReciprocalUbAddr + i * 16 + 0);
        Reg::DataCopy<float, Reg::LoadDist::DIST_E2B_B32>(mxScaleReciprocal2, level1ScaleReciprocalUbAddr + i * 16 + 8);

        Reg::DataCopy<uint32_t, Reg::LoadDist::DIST_DINTLV_B32>(
            (Reg::RegTensor<uint32_t>&)x1, (Reg::RegTensor<uint32_t>&)x2,
            (__ubuf__ uint32_t*)xUbAddr + (i * 2) * DIGIT_128);
        Reg::DataCopy<uint32_t, Reg::LoadDist::DIST_DINTLV_B32>(
            (Reg::RegTensor<uint32_t>&)x3, (Reg::RegTensor<uint32_t>&)x4,
            (__ubuf__ uint32_t*)xUbAddr + (i * 2 + 1) * DIGIT_128);

        // castTraitXdtypetoFp32Zero

        Reg::Cast<float, xDtype, castTraitXdtypetoFp32Zero>(x11, x1, maskAll16);
        Reg::Cast<float, xDtype, castTraitXdtypetoFp32One>(x12, x1, maskAll16);
        Reg::Cast<float, xDtype, castTraitXdtypetoFp32Zero>(x21, x2, maskAll16);
        Reg::Cast<float, xDtype, castTraitXdtypetoFp32One>(x22, x2, maskAll16);
        Reg::Cast<float, xDtype, castTraitXdtypetoFp32Zero>(x31, x3, maskAll16);
        Reg::Cast<float, xDtype, castTraitXdtypetoFp32One>(x32, x3, maskAll16);
        Reg::Cast<float, xDtype, castTraitXdtypetoFp32Zero>(x41, x4, maskAll16);
        Reg::Cast<float, xDtype, castTraitXdtypetoFp32One>(x42, x4, maskAll16);

        Reg::Mul(x11, x11, mxScaleReciprocal1, maskAll8);
        Reg::Mul(x12, x12, mxScaleReciprocal1, maskAll8);
        Reg::Mul(x21, x21, mxScaleReciprocal1, maskAll8);
        Reg::Mul(x22, x22, mxScaleReciprocal1, maskAll8);
        Reg::Mul(x31, x31, mxScaleReciprocal2, maskAll8);
        Reg::Mul(x32, x32, mxScaleReciprocal2, maskAll8);
        Reg::Mul(x41, x41, mxScaleReciprocal2, maskAll8);
        Reg::Mul(x42, x42, mxScaleReciprocal2, maskAll8);

        Reg::Cast<bfloat16_t, float, castTraitZeroFp32toBF16>((Reg::RegTensor<bfloat16_t>&)x11, x11, maskAll8);
        Reg::Cast<bfloat16_t, float, castTraitOneFp32toBF16>((Reg::RegTensor<bfloat16_t>&)x12, x12, maskAll8);
        Reg::Cast<bfloat16_t, float, castTraitZeroFp32toBF16>((Reg::RegTensor<bfloat16_t>&)x21, x21, maskAll8);
        Reg::Cast<bfloat16_t, float, castTraitOneFp32toBF16>((Reg::RegTensor<bfloat16_t>&)x22, x22, maskAll8);
        Reg::Cast<bfloat16_t, float, castTraitZeroFp32toBF16>((Reg::RegTensor<bfloat16_t>&)x31, x31, maskAll8);
        Reg::Cast<bfloat16_t, float, castTraitOneFp32toBF16>((Reg::RegTensor<bfloat16_t>&)x32, x32, maskAll8);
        Reg::Cast<bfloat16_t, float, castTraitZeroFp32toBF16>((Reg::RegTensor<bfloat16_t>&)x41, x41, maskAll8);
        Reg::Cast<bfloat16_t, float, castTraitOneFp32toBF16>((Reg::RegTensor<bfloat16_t>&)x42, x42, maskAll8);

        Reg::Or(
            (Reg::RegTensor<uint16_t>&)x1, (Reg::RegTensor<uint16_t>&)x11, (Reg::RegTensor<uint16_t>&)x12, maskAll8);
        Reg::Or(
            (Reg::RegTensor<uint16_t>&)x2, (Reg::RegTensor<uint16_t>&)x21, (Reg::RegTensor<uint16_t>&)x22, maskAll8);
        Reg::Or(
            (Reg::RegTensor<uint16_t>&)x3, (Reg::RegTensor<uint16_t>&)x31, (Reg::RegTensor<uint16_t>&)x32, maskAll8);
        Reg::Or(
            (Reg::RegTensor<uint16_t>&)x4, (Reg::RegTensor<uint16_t>&)x41, (Reg::RegTensor<uint16_t>&)x42, maskAll8);

        if constexpr (dstType == TPL_DST_TYPE_FP4E2M1) {
            Reg::Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBF16toFp4Zero>(
                (Reg::RegTensor<fp4x2_e2m1_t>&)x1, (Reg::RegTensor<bfloat16_t>&)x1, maskAll8);
            Reg::Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBF16toFp4Two>(
                (Reg::RegTensor<fp4x2_e2m1_t>&)x2, (Reg::RegTensor<bfloat16_t>&)x2, maskAll8);
            Reg::Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBF16toFp4Zero>(
                (Reg::RegTensor<fp4x2_e2m1_t>&)x3, (Reg::RegTensor<bfloat16_t>&)x3, maskAll8);
            Reg::Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBF16toFp4Two>(
                (Reg::RegTensor<fp4x2_e2m1_t>&)x4, (Reg::RegTensor<bfloat16_t>&)x4, maskAll8);
        } else {
            Reg::Cast<fp4x2_e1m2_t, bfloat16_t, castTraitBF16toFp4Zero>(
                (Reg::RegTensor<fp4x2_e1m2_t>&)x1, (Reg::RegTensor<bfloat16_t>&)x1, maskAll8);
            Reg::Cast<fp4x2_e1m2_t, bfloat16_t, castTraitBF16toFp4Two>(
                (Reg::RegTensor<fp4x2_e1m2_t>&)x2, (Reg::RegTensor<bfloat16_t>&)x2, maskAll8);
            Reg::Cast<fp4x2_e1m2_t, bfloat16_t, castTraitBF16toFp4Zero>(
                (Reg::RegTensor<fp4x2_e1m2_t>&)x3, (Reg::RegTensor<bfloat16_t>&)x3, maskAll8);
            Reg::Cast<fp4x2_e1m2_t, bfloat16_t, castTraitBF16toFp4Two>(
                (Reg::RegTensor<fp4x2_e1m2_t>&)x4, (Reg::RegTensor<bfloat16_t>&)x4, maskAll8);
        }

        Reg::Or((Reg::RegTensor<uint16_t>&)x1, (Reg::RegTensor<uint16_t>&)x1, (Reg::RegTensor<uint16_t>&)x2, maskAll8);
        Reg::Or((Reg::RegTensor<uint16_t>&)x3, (Reg::RegTensor<uint16_t>&)x3, (Reg::RegTensor<uint16_t>&)x4, maskAll8);

        AscendC::Reg::DeInterleave(
            (Reg::RegTensor<uint8_t>&)x1, (Reg::RegTensor<uint8_t>&)x3, (Reg::RegTensor<uint8_t>&)x1,
            (Reg::RegTensor<uint8_t>&)x3);

        Reg::DataCopy(yAddr + i * DIGIT_256, (Reg::RegTensor<uint8_t>&)x1, maskAll8);
    }
}

template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale, int64_t dstType, uint64_t scaleAlg>
__aicore__ inline void DynamicDualLevelMxQuantOptimize<xDtype, roundMode, needSmoothScale, dstType, scaleAlg>::CopyOut(
    int64_t yGmAddr, int64_t level0ScaleGmAddr, int64_t level1ScaleGmAddr, int64_t dataLen, int64_t outBurst)
{
    int64_t totalSize = dataLen * outBurst;

    DataCopyExtParams yOutParams = {
        static_cast<uint16_t>(outBurst), static_cast<uint32_t>(dataLen / 2), static_cast<uint32_t>(0),
        static_cast<uint32_t>(0), static_cast<uint32_t>(0)};

    DataCopyExtParams level0ScaleOutParams = {
        static_cast<uint16_t>(1), static_cast<uint32_t>(outBurst * sizeof(float)), static_cast<uint32_t>(0),
        static_cast<uint32_t>(0), static_cast<uint32_t>(0)};

    DataCopyExtParams level1ScaleOutParams = {
        static_cast<uint16_t>(1), static_cast<uint32_t>(ops::CeilDiv(totalSize, level1BlockSize_)),
        static_cast<uint32_t>(0), static_cast<uint32_t>(0), static_cast<uint32_t>(0)};

    LocalTensor<uint8_t> yLocal = outQueue.DeQue<uint8_t>();
    DataCopyPad(yGm_[yGmAddr / 2], yLocal, yOutParams);
    outQueue.FreeTensor(yLocal);

    LocalTensor<uint8_t> outScaleLocal = outScaleQueue.DeQue<uint8_t>();
    LocalTensor<float> level0ScaleLocal = outScaleLocal.ReinterpretCast<float>();
    DataCopyPad(level0ScaleGm_[level0ScaleGmAddr], level0ScaleLocal, level0ScaleOutParams);

    LocalTensor<uint8_t> level1ScaleLocal = outScaleLocal[level0ScaleBufferSize_];
    DataCopyPad(level1ScaleGm_[level1ScaleGmAddr], level1ScaleLocal, level1ScaleOutParams);
    outScaleQueue.FreeTensor(outScaleLocal);
}

} // namespace DynamicDualLevelMxQuant
#endif // DYNAMIC_DUAL_LEVEL_MX_QUANT_OPTIMIZE_H
