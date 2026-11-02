/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
 * FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
 * for the full text of the License.
 */

/*!
 * \file rms_norm_grad_regbase_dx_split_d.h
 * \brief RmsNormGrad Regbase DX Split D kernel File
 */

#ifndef RMS_NORM_GRAD_REGBASE_DX_SPLIT_D_H
#define RMS_NORM_GRAD_REGBASE_DX_SPLIT_D_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "rms_norm_grad_regbase_common.h"
namespace RmsNormGrad {
using AscendC::Reg::Cast;
using AscendC::Reg::CreateMask;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::LocalMemBar;
using AscendC::Reg::Reduce;
using AscendC::Reg::StoreAlign;
using AscendC::Reg::UpdateMask;
using namespace AscendC;
template <typename T_DY, typename T_X, typename T_GAMMA>
__simd_vf__ inline void RmsNormGradDxSplitDComputeLatterVF(__ubuf__ T_GAMMA* gammaAddr, __ubuf__ T_DY* dyAddr,
                                                           __ubuf__ T_X* xAddr, __ubuf__ float* rstdAddr,
                                                           __ubuf__ float* meanAddr, __ubuf__ T_X* dxAddr,
                                                           uint32_t sreg, uint16_t repeatCount)
{
    constexpr uint32_t oneRepeat = V_LENGTH;
    RegTensor<float> gammaReg, dyReg, xReg, rstdReg, negMeanReg, dxReg, mulReg0, mulReg2;
    MaskReg maskReg;
    LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr);
    LoadAlign<float, LoadDist::DIST_BRC_B32>(negMeanReg, meanAddr);
    for (uint16_t i = 0; i < repeatCount; i++) {
        maskReg = UpdateMask<float>(sreg);
        LoadAndCast(gammaReg, gammaAddr, maskReg, static_cast<uint32_t>(i * oneRepeat));
        LoadAndCast(dyReg, dyAddr, maskReg, static_cast<uint32_t>(i * oneRepeat));
        Mul(mulReg2, dyReg, gammaReg, maskReg);
        LoadAndCast(xReg, xAddr, maskReg, static_cast<uint32_t>(i * oneRepeat));
        Mul(mulReg0, xReg, rstdReg, maskReg);
        // FMA: dy * gamma + (x * rstd) * (-mean).
        AscendC::Reg::MulAddDst(mulReg2, mulReg0, negMeanReg, maskReg);
        Mul(dxReg, mulReg2, rstdReg, maskReg);
        if constexpr (IsSameType<T_X, float>::value) {
            AscendC::Reg::AddrReg arOff0 = AscendC::Reg::CreateAddrReg<T_X>(i, oneRepeat);
            StoreAlign(dxAddr, dxReg, arOff0, maskReg);
        } else {
            RegTensor<T_X> dxRegB16;
            Cast<T_X, float, castTraitB322B16>(dxRegB16, dxReg, maskReg);
            AscendC::Reg::AddrReg arOff1 = AscendC::Reg::CreateAddrReg<T_X>(i, oneRepeat);
            StoreAlign<T_X, StoreDist::DIST_PACK_B32>(dxAddr, dxRegB16, arOff1, maskReg);
        }
    }
}
template <bool IsBody, typename T_DY, typename T_X, typename T_GAMMA>
__simd_vf__ inline void RmsNormGradDxSplitDComputeMulVF(__ubuf__ T_GAMMA* gammaAddr, __ubuf__ T_DY* dyAddr,
                                                        __ubuf__ T_X* xAddr, __ubuf__ float* rstdAddr,
                                                        __ubuf__ float* reduceAddr, uint16_t repeatCount,
                                                        int64_t ubFactorD)
{
    constexpr uint32_t oneRepeat = V_LENGTH;
    RegTensor<float> gammaReg, dyReg, xReg, rstdReg, mulReg0, mulReg2, mulReg3;
    MaskReg maskReg = CreateMask<float, MaskPattern::ALL>();
    LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr);
    for (uint16_t i = 0; i < repeatCount; i++) {
        LoadAndCast(gammaReg, gammaAddr, maskReg, static_cast<uint32_t>(i * oneRepeat));
        LoadAndCast(dyReg, dyAddr, maskReg, static_cast<uint32_t>(i * oneRepeat));
        Mul(mulReg2, dyReg, gammaReg, maskReg);
        LoadAndCast(xReg, xAddr, maskReg, static_cast<uint32_t>(i * oneRepeat));
        Mul(mulReg0, xReg, rstdReg, maskReg);
        Mul(mulReg3, mulReg2, mulReg0, maskReg);
        if constexpr (IsBody) {
            AscendC::Reg::AddrReg arOff2 = AscendC::Reg::CreateAddrReg<float>(i, oneRepeat);
            StoreAlign(reduceAddr, mulReg3, arOff2, maskReg);
        } else {
            StoreAlign(reduceAddr + static_cast<uint32_t>(ubFactorD + i * oneRepeat), mulReg3,
                       maskReg); // 注意补零
        }
    }
}

template <typename T_DY, typename T_X, typename T_GAMMA, typename T_DGAMMA>
class RegbaseDxSplitD {
public:
    __aicore__ inline RegbaseDxSplitD(TPipe* pipe, const RmsNormGradRegbaseDxTilingData* tilingData)
        : Ppipe_(pipe), tiling_(tilingData)
    {}

    __aicore__ inline void Init(__gm__ uint8_t* dy, __gm__ uint8_t* x, __gm__ uint8_t* rstd, __gm__ uint8_t* gamma,
                                __gm__ uint8_t* dx, __gm__ uint8_t* dgamma)
    {
        usedCoreNum_ = tiling_->usedCoreNumDx;
        uint32_t coreIdx = GetBlockIdx();
        if (coreIdx >= usedCoreNum_) {
            return;
        }
        rows_ = tiling_->rows;
        cols_ = tiling_->cols;
        blockFactor_ = tiling_->blockFactorDx; // ceilDiv(rows_, usedCoreNum)
        ubFactorD_ = UB_FACTOR_DX_SPLIT_D;     // 固定值
        bodyPart_ = tiling_->bodyPart;         // 小于cols的最大二次幂
        avgFactor1_ = 1.0f / cols_;
        dyGm_.SetGlobalBuffer((__gm__ T_DY*)dy + coreIdx * blockFactor_ * cols_);
        xGm_.SetGlobalBuffer((__gm__ T_X*)x + coreIdx * blockFactor_ * cols_);
        rstdGm_.SetGlobalBuffer((__gm__ float*)rstd + coreIdx * blockFactor_);
        gammaGm_.SetGlobalBuffer((__gm__ T_GAMMA*)gamma);
        dxGm_.SetGlobalBuffer((__gm__ T_X*)dx + coreIdx * blockFactor_ * cols_);

        Ppipe_->InitBuffer(inQueueDy_, DB_NUM, ubFactorD_ * sizeof(float));
        Ppipe_->InitBuffer(inQueueX_, DB_NUM, ubFactorD_ * sizeof(float));
        Ppipe_->InitBuffer(inQueueRstd_, DB_NUM, V_LENGTH * sizeof(float));
        Ppipe_->InitBuffer(inQueueGamma_, DB_NUM, ubFactorD_ * sizeof(float));
        Ppipe_->InitBuffer(outQueueDx_, DB_NUM, ubFactorD_ * sizeof(float));
        Ppipe_->InitBuffer(reduceBuf_, DB_NUM * ubFactorD_ * sizeof(float));
        Ppipe_->InitBuffer(level0Buf_, ONCE_VECTOR_SIZE * sizeof(float));
        Ppipe_->InitBuffer(level1Buf_, ONCE_VECTOR_SIZE * sizeof(float));
        Ppipe_->InitBuffer(level2Buf_, ONCE_VECTOR_SIZE * sizeof(float));
        Ppipe_->InitBuffer(tmpSumBuf_, V_LENGTH * sizeof(float));
        Ppipe_->InitBuffer(workBuf_, ONCE_VECTOR_SIZE * sizeof(float));
    }
    __aicore__ inline void Process()
    {
        uint32_t coreIdx = GetBlockIdx();
        if (coreIdx >= usedCoreNum_) {
            return;
        }
        int64_t blockTail = rows_ - (usedCoreNum_ - 1) * blockFactor_;
        int64_t calcRowNum = coreIdx == usedCoreNum_ - 1 ? blockTail : blockFactor_;
        for (int64_t rowIdx = 0; rowIdx < calcRowNum; rowIdx++) {
            SubProcess(rowIdx);
        }
    }

    __aicore__ inline void SubProcess(int64_t rowIdx)
    {
        CopyInRstdCommon(inQueueRstd_, rstdGm_, rowIdx, 1);
        LocalTensor<float> rstdLocal = inQueueRstd_.DeQue<float>();
        FormerProcess(rstdLocal, rowIdx);
        LocalTensor<float> tmpSumLocal = tmpSumBuf_.Get<float>();
        Muls(tmpSumLocal, tmpSumLocal, -avgFactor1_, 1);
        LatterProcess(rstdLocal, rowIdx);
        inQueueRstd_.FreeTensor(rstdLocal);
    }

    __aicore__ inline void FormerProcess(LocalTensor<float>& rstdLocal, int64_t rowIdx)
    {
        uint32_t level0Offset = 0;
        uint32_t level1Offset = 0;
        uint32_t level2Offset = 0;
        InitLevelLocal();
        for (int64_t colIdx = 0; colIdx < bodyPart_; colIdx += ubFactorD_) {
            CopyInGamma(colIdx, ubFactorD_);
            CopyInDy(rowIdx, colIdx, ubFactorD_);
            CopyInX(rowIdx, colIdx, ubFactorD_);
            ComputeMul<true>(rstdLocal, ubFactorD_);
            int64_t tailCount = 0;
            if (bodyPart_ + colIdx < cols_) {
                int64_t remainCount = cols_ - bodyPart_ - colIdx; // must > 0
                tailCount = Min(remainCount, ubFactorD_);
                CopyInGamma(bodyPart_ + colIdx, tailCount);
                CopyInDy(rowIdx, bodyPart_ + colIdx, tailCount);
                CopyInX(rowIdx, bodyPart_ + colIdx, tailCount);
                ComputeMul<false>(rstdLocal, tailCount);
            }
            int64_t reduceCount = ubFactorD_ + tailCount; // [ubFactorD, 2*ubFactorD_]
            ComputeIntoMultiLevel(reduceCount, level0Offset, level1Offset, level2Offset);
        }
        FinalLevelReduce(level0Offset, level1Offset);
    }

    __aicore__ inline void InitLevelLocal()
    {
        LocalTensor<float> level0Local = level0Buf_.Get<float>();
        LocalTensor<float> level1Local = level1Buf_.Get<float>();
        LocalTensor<float> level2Local = level2Buf_.Get<float>();

        Duplicate(level0Local, 0.0f, ONCE_VECTOR_SIZE);
        Duplicate(level1Local, 0.0f, ONCE_VECTOR_SIZE);
        Duplicate(level2Local, 0.0f, ONCE_VECTOR_SIZE);
    }

    __aicore__ inline void ComputeIntoMultiLevel(int64_t count, uint32_t& level0Offset, uint32_t& level1Offset,
                                                 uint32_t& level2Offset)
    {
        LocalTensor<float> level0Local = level0Buf_.Get<float>();
        LocalTensor<float> level1Local = level1Buf_.Get<float>();
        LocalTensor<float> level2Local = level2Buf_.Get<float>();
        LocalTensor<float> reduceLocal = reduceBuf_.Get<float>();
        WholeReduceSum(level0Local, reduceLocal, count, level0Offset);
        level0Offset++;
        ComputeMultiLevelReduce(level0Local, level1Local, level2Local, level0Offset, level1Offset, level2Offset);
    }

    __aicore__ inline void FinalLevelReduce(uint32_t& level0Offset, uint32_t& level1Offset)
    {
        LocalTensor<float> level0Local = level0Buf_.Get<float>();
        LocalTensor<float> level1Local = level1Buf_.Get<float>();
        LocalTensor<float> level2Local = level2Buf_.Get<float>();
        LocalTensor<float> tmpSumLocal = tmpSumBuf_.Get<float>();
        ComputeMultiLevelMean(tmpSumLocal, 0, level0Local, level1Local, level2Local, level0Offset, level1Offset);
    }

    __aicore__ inline void CopyInGamma(int64_t colIdx, int64_t count)
    {
        LocalTensor<T_GAMMA> gammaLocal = inQueueGamma_.AllocTensor<T_GAMMA>();
        DataCopyExtParams copyParams{
            1,                                              // blockCount
            static_cast<uint32_t>(count * sizeof(T_GAMMA)), // blockLen
            0,                                              // srcStride
            0,                                              // dstStride
            0                                               // rsv
        };
        DataCopyPad(gammaLocal, gammaGm_[colIdx], copyParams, {true, 0, 0, 0});
        inQueueGamma_.EnQue(gammaLocal);
    }

    __aicore__ inline void CopyInDy(int64_t rowIdx, int64_t colIdx, int64_t count)
    {
        LocalTensor<T_DY> dyLocal = inQueueDy_.AllocTensor<T_DY>();
        DataCopyExtParams copyParams{
            1,                                           // blockCount
            static_cast<uint32_t>(count * sizeof(T_DY)), // blockLen
            0,                                           // srcStride
            0,                                           // dstStride
            0                                            // rsv
        };
        DataCopyPad(dyLocal, dyGm_[rowIdx * cols_ + colIdx], copyParams, {true, 0, 0, 0});
        inQueueDy_.EnQue(dyLocal);
    }

    __aicore__ inline void CopyInX(int64_t rowIdx, int64_t colIdx, int64_t count)
    {
        LocalTensor<T_X> xLocal = inQueueX_.AllocTensor<T_X>();
        DataCopyExtParams copyParams{
            1,                                          // blockCount
            static_cast<uint32_t>(count * sizeof(T_X)), // blockLen
            0,                                          // srcStride
            0,                                          // dstStride
            0                                           // rsv
        };
        DataCopyPad(xLocal, xGm_[rowIdx * cols_ + colIdx], copyParams, {true, 0, 0, 0});
        inQueueX_.EnQue(xLocal);
    }

    template <bool IsBody>
    __aicore__ inline void ComputeMul(LocalTensor<float>& rstdLocal, int64_t count)
    {
        LocalTensor<float> reduceLocal = reduceBuf_.Get<float>();
        LocalTensor<float> gammaLocal = inQueueGamma_.DeQue<float>();
        LocalTensor<float> dyLocal = inQueueDy_.DeQue<float>();
        LocalTensor<float> xLocal = inQueueX_.DeQue<float>();

        uint32_t sreg = count;
        constexpr uint32_t oneRepeat = V_LENGTH;
        uint16_t repeatCount = DivCeil(count, oneRepeat);
        __ubuf__ T_GAMMA* gammaAddr = (__ubuf__ T_GAMMA*)gammaLocal.GetPhyAddr();
        __ubuf__ T_DY* dyAddr = (__ubuf__ T_DY*)dyLocal.GetPhyAddr();
        __ubuf__ T_X* xAddr = (__ubuf__ T_X*)xLocal.GetPhyAddr();
        __ubuf__ float* rstdAddr = (__ubuf__ float*)rstdLocal.GetPhyAddr();
        __ubuf__ float* reduceAddr = (__ubuf__ float*)reduceLocal.GetPhyAddr();
        asc_vf_call<RmsNormGradDxSplitDComputeMulVF<IsBody, T_DY, T_X, T_GAMMA>>(gammaAddr, dyAddr, xAddr, rstdAddr,
                                                                                 reduceAddr, repeatCount, ubFactorD_);

        inQueueGamma_.FreeTensor(gammaLocal);
        inQueueDy_.FreeTensor(dyLocal);
        inQueueX_.FreeTensor(xLocal);
    }

    __aicore__ inline void WholeReduceSum(LocalTensor<float>& dstLocal, LocalTensor<float>& srcLocal, int64_t count,
                                          int32_t dstOffset)
    {
        // 对齐到512BYTE, reduce需要
        int64_t countBlockAlign = AlignUp(count, FLOAT_NUM_BLOCK); // 搬入已对齐
        int64_t count2VLAlign = AlignUp(count, FLOAT_NUM_2VL);
        if (count2VLAlign - countBlockAlign > 0) {
            Duplicate(srcLocal[countBlockAlign], 0.0f, count2VLAlign - countBlockAlign);
        }
        int64_t power = count2VLAlign < NUM_TWO * ubFactorD_ ?
                            ubFactorD_ :
                            NUM_TWO * ubFactorD_; // 等于2*UbFactorD_时设为相同大小，否则为其一半
        LocalTensor<float> workLocal = workBuf_.Get<float>();
        uint32_t remainTile = count2VLAlign - power;
        uint32_t remainSreg = remainTile;
        uint32_t remainRepeats = remainTile / (2 * V_LENGTH);

        uint32_t mergeTile = power / (2 * V_LENGTH);
        uint32_t mergeSreg = mergeTile;
        uint32_t mergeRepeats = mergeTile / (2 * V_LENGTH);

        uint32_t masterTile = power - remainTile;
        uint32_t masterSreg = masterTile;
        uint16_t masterRepeats = masterTile / (2 * V_LENGTH);

        uint32_t meanTile = mergeRepeats == 0 ? mergeTile : mergeRepeats;
        uint32_t meanSreg = meanTile;

        __ubuf__ float* mainAddr = (__ubuf__ float*)srcLocal.GetPhyAddr();
        __ubuf__ float* tailAddr = (__ubuf__ float*)srcLocal.GetPhyAddr() + int64_t(power);
        __ubuf__ float* masterAddr = (__ubuf__ float*)srcLocal.GetPhyAddr() + int64_t(remainTile);
        __ubuf__ float* workAddr = (__ubuf__ float*)workLocal.GetPhyAddr();
        __ubuf__ float* dstAddr = (__ubuf__ float*)dstLocal.GetPhyAddr();

        asc_vf_call<RmsNormGradReduceSumImplVF>(mainAddr, tailAddr, masterAddr, workAddr, dstAddr, dstOffset,
                                                remainRepeats, remainSreg, masterRepeats, masterSreg, mergeRepeats,
                                                mergeSreg, meanSreg);
    }

    __aicore__ inline void LatterProcess(LocalTensor<float>& rstdLocal, int64_t rowIdx)
    {
        for (int64_t colIdx = 0; colIdx < cols_; colIdx += ubFactorD_) {
            int64_t remainCount = cols_ - colIdx;
            int64_t calcCount = Min(remainCount, ubFactorD_);
            CopyInGamma(colIdx, calcCount);
            CopyInDy(rowIdx, colIdx, calcCount);
            CopyInX(rowIdx, colIdx, calcCount);
            ComputeLatter(rstdLocal, calcCount);
            CopyOutDx(rowIdx, colIdx, calcCount);
        }
    }

    __aicore__ inline void ComputeLatter(LocalTensor<float>& rstdLocal, int64_t count)
    {
        LocalTensor<float> gammaLocal = inQueueGamma_.DeQue<float>();
        LocalTensor<float> dyLocal = inQueueDy_.DeQue<float>();
        LocalTensor<float> xLocal = inQueueX_.DeQue<float>();
        LocalTensor<float> dxLocal = outQueueDx_.AllocTensor<float>();
        LocalTensor<float> tmpSumLocal = tmpSumBuf_.Get<float>();

        uint32_t sreg = count;
        constexpr uint32_t oneRepeat = V_LENGTH;
        uint16_t repeatCount = DivCeil(count, oneRepeat); // 可能会报错
        __ubuf__ T_GAMMA* gammaAddr = (__ubuf__ T_GAMMA*)gammaLocal.GetPhyAddr();
        __ubuf__ T_DY* dyAddr = (__ubuf__ T_DY*)dyLocal.GetPhyAddr();
        __ubuf__ T_X* xAddr = (__ubuf__ T_X*)xLocal.GetPhyAddr();
        __ubuf__ float* rstdAddr = (__ubuf__ float*)rstdLocal.GetPhyAddr();
        __ubuf__ float* meanAddr = (__ubuf__ float*)tmpSumLocal.GetPhyAddr();
        __ubuf__ T_X* dxAddr = (__ubuf__ T_X*)dxLocal.GetPhyAddr();
        asc_vf_call<RmsNormGradDxSplitDComputeLatterVF<T_DY, T_X, T_GAMMA>>(gammaAddr, dyAddr, xAddr, rstdAddr,
                                                                            meanAddr, dxAddr, sreg, repeatCount);

        inQueueGamma_.FreeTensor(gammaLocal);
        inQueueX_.FreeTensor(xLocal);
        inQueueDy_.FreeTensor(dyLocal);
        outQueueDx_.EnQue(dxLocal);
        // Mul mean
    }

    __aicore__ inline void CopyOutDx(int64_t rowIdx, int64_t colIdx, int64_t count)
    {
        LocalTensor<T_X> dxLocal = outQueueDx_.DeQue<T_X>();
        DataCopyExtParams copyParams{
            1,                                          // blockCount
            static_cast<uint32_t>(count * sizeof(T_X)), // blockLen
            0,                                          // srcStride
            0,                                          // dstStride
            0                                           // rsv
        };
        DataCopyPad(dxGm_[rowIdx * cols_ + colIdx], dxLocal, copyParams);
        outQueueDx_.FreeTensor(dxLocal);
    }

private:
    TPipe* Ppipe_;
    const RmsNormGradRegbaseDxTilingData* tiling_;
    GlobalTensor<T_DY> dyGm_;
    GlobalTensor<T_X> xGm_;
    GlobalTensor<T_GAMMA> gammaGm_;
    GlobalTensor<float> rstdGm_;
    GlobalTensor<T_X> dxGm_;
    TQue<QuePosition::VECIN, DEPTH_TWO> inQueueDy_;
    TQue<QuePosition::VECIN, DEPTH_TWO> inQueueX_;
    TQue<QuePosition::VECIN, DEPTH_TWO> inQueueRstd_;
    TQue<QuePosition::VECIN, DEPTH_TWO> inQueueGamma_;
    TQue<QuePosition::VECOUT, DEPTH_TWO> outQueueDx_;
    TBuf<TPosition::VECCALC> reduceBuf_;
    TBuf<TPosition::VECCALC> level0Buf_;
    TBuf<TPosition::VECCALC> level1Buf_;
    TBuf<TPosition::VECCALC> level2Buf_;
    TBuf<TPosition::VECCALC> tmpSumBuf_;
    TBuf<TPosition::VECCALC> workBuf_;
    uint32_t usedCoreNum_;
    int64_t rows_;
    int64_t cols_;
    int64_t blockFactor_;
    int64_t ubFactorD_;
    int64_t bodyPart_;
    float avgFactor1_;

private:
    static __simd_vf__ inline void RmsNormGradReduceSumImplVF(
        __ubuf__ float* mainAddr, __ubuf__ float* tailAddr, __ubuf__ float* masterAddr, __ubuf__ float* workAddr,
        __ubuf__ float* dstAddr, uint32_t offset, uint32_t remainRepeats, uint32_t remainSreg, uint16_t masterRepeats,
        uint32_t masterSreg, uint32_t mergeRepeats, uint32_t mergeSreg, uint32_t meanSreg)
    {
        RegTensor<float> mainAReg, mainBReg, tailAReg, tailBReg, vMeanReg;
        MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
        MaskReg pregLoop;

        for (uint16_t i = 0; i < (uint16_t)remainRepeats; ++i) {
            pregLoop = UpdateMask<float>(remainSreg);
            LoadAlign(mainAReg, mainAddr + static_cast<uint32_t>((i * 2 + 0) * V_LENGTH));
            LoadAlign(mainBReg, mainAddr + static_cast<uint32_t>((i * 2 + 1) * V_LENGTH));
            LoadAlign(tailAReg, tailAddr + static_cast<uint32_t>((i * 2 + 0) * V_LENGTH));
            LoadAlign(tailBReg, tailAddr + static_cast<uint32_t>((i * 2 + 1) * V_LENGTH));

            Add(mainAReg, mainAReg, tailAReg, pregLoop);
            Add(mainBReg, mainBReg, tailBReg, pregLoop);
            Add(mainAReg, mainAReg, mainBReg, pregLoop);
            Reduce<AscendC::Reg::ReduceType::SUM>(vMeanReg, mainAReg, pregLoop);
            AscendC::Reg::AddrReg arOff3 = AscendC::Reg::CreateAddrReg<float>(i, 1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr, vMeanReg, arOff3, pregMerge);
        }
        for (uint16_t i = 0; i < masterRepeats; ++i) {
            pregLoop = UpdateMask<float>(masterSreg);
            LoadAlign(mainAReg, masterAddr + static_cast<uint32_t>((i * 2 + 0) * V_LENGTH));
            LoadAlign(mainBReg, masterAddr + static_cast<uint32_t>((i * 2 + 1) * V_LENGTH));
            Add(mainAReg, mainAReg, mainBReg, pregLoop);
            Reduce<AscendC::Reg::ReduceType::SUM>(vMeanReg, mainAReg, pregLoop);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + static_cast<uint32_t>(remainRepeats + i),
                                                                 vMeanReg, pregMerge);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        for (uint16_t i = 0; i < (uint16_t)mergeRepeats; ++i) {
            pregLoop = UpdateMask<float>(mergeSreg);
            LoadAlign(mainAReg, workAddr + static_cast<uint32_t>((i * 2 + 0) * V_LENGTH));
            LoadAlign(mainBReg, workAddr + static_cast<uint32_t>((i * 2 + 1) * V_LENGTH));
            Add(mainAReg, mainAReg, mainBReg, pregLoop);
            Reduce<AscendC::Reg::ReduceType::SUM>(vMeanReg, mainAReg, pregLoop);
            AscendC::Reg::AddrReg arOff4 = AscendC::Reg::CreateAddrReg<float>(i, 1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr, vMeanReg, arOff4, pregMerge);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        {
            pregLoop = UpdateMask<float>(meanSreg);
            LoadAlign(mainAReg, workAddr + 0);
            Reduce<AscendC::Reg::ReduceType::SUM>(vMeanReg, mainAReg, pregLoop);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstAddr + offset, vMeanReg, pregMerge);
        }
    }
};
} // namespace RmsNormGrad
#endif // RMS_NORM_GRAD_REGBASE_DX_SPLIT_D_H
