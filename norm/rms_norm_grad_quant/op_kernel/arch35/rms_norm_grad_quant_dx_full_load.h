/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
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
 * \file rms_norm_grad_quant_regbase_dx_full_load.h
 * \brief RmsNormGradQuant Regbase DX Full Load kernel File
 */

#ifndef RMS_NORM_GRAD_Quant_DX_FULL_LOAD_H
#define RMS_NORM_GRAD_Quant_DX_FULL_LOAD_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "rms_norm_grad_quant_common.h"

namespace RmsNormGradQuant {
using AscendC::Reg::Cast;
using AscendC::Reg::CreateAddrReg;
using AscendC::Reg::CreateMask;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::StoreAlign;
using AscendC::Reg::UpdateMask;

using namespace AscendC;
// （dx = (dy*gamma - x*rstd*mean) * rstd 后按 scales/offsets 量化输出）
template <typename T_DY, typename T_X, typename T_GAMMA, typename T_DX, typename T_SCALES_X, typename T_OFFSET_X,
          bool HAS_OFFSET_X, bool DIV_MODE>
__simd_vf__ inline void RmsNormGradQuantDxFullLoadComputeDxVF(
    __ubuf__ T_GAMMA* gammaAddr, __ubuf__ T_DY* dyAddr, __ubuf__ T_X* xAddr, __ubuf__ float* rstdAddr,
    __ubuf__ float* meanAddr, __ubuf__ T_DX* dxAddr, __ubuf__ T_SCALES_X* scalesXAddr, __ubuf__ T_OFFSET_X* offsetXAddr,
    uint16_t loopRow, uint16_t repeatCount, int64_t colsVal, int64_t colsAlignBlock, int64_t colsAlign2VL,
    int64_t colsAlignHiFP8In, float avgFactor1)
{
    constexpr uint32_t oneRepeat = V_LENGTH;
    RegTensor<float> gammaReg, dyReg, xReg, rstdReg, meanReg, dxReg, mulReg0, mulReg2, mulReg4, subReg;
    RegTensor<float> scalesXReg, scalesXResultReg, offsetXReg;
    for (uint16_t r = 0; r < loopRow; r++) {
        uint32_t sreg = colsVal;
        int64_t cols = colsAlignBlock;
        int64_t colsAlignHiFP8 = colsAlignHiFP8In;
        MaskReg maskReg = CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::AddrReg arOff0 = AscendC::Reg::CreateAddrReg<float>(r, 1);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr, arOff0);
        AscendC::Reg::AddrReg arOff1 = AscendC::Reg::CreateAddrReg<float>(r, 1);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(meanReg, meanAddr, arOff1);
        Muls(meanReg, meanReg, avgFactor1, maskReg);
        for (uint16_t i = 0; i < repeatCount; i++) {
            maskReg = UpdateMask<float>(sreg);
            LoadAndCast(gammaReg, gammaAddr, maskReg, static_cast<uint32_t>(i * oneRepeat));

            AddrReg dyOff = CreateAddrReg<T_DY>(r, static_cast<uint32_t>(cols), i, oneRepeat);
            LoadAndCastAddrReg(dyReg, dyAddr, maskReg, dyOff);
            Mul(mulReg2, dyReg, gammaReg, maskReg);

            AddrReg xOff = CreateAddrReg<T_X>(r, static_cast<uint32_t>(cols), i, oneRepeat);
            LoadAndCastAddrReg(xReg, xAddr, maskReg, xOff);
            Mul(mulReg0, xReg, rstdReg, maskReg);
            Mul(mulReg4, mulReg0, meanReg, maskReg);
            Sub(subReg, mulReg2, mulReg4, maskReg);
            Mul(dxReg, subReg, rstdReg, maskReg);
            // cal quant
            LoadTensorForDtypeTIn(scalesXAddr, scalesXReg, maskReg);
            if constexpr (DIV_MODE) {
                Div(scalesXResultReg, dxReg, scalesXReg, maskReg);
            } else {
                Mul(scalesXResultReg, dxReg, scalesXReg, maskReg);
            }
            if constexpr (HAS_OFFSET_X) {
                LoadTensorForDtypeTIn(offsetXAddr, offsetXReg, maskReg);
                Add(scalesXResultReg, scalesXResultReg, offsetXReg, maskReg);
            }
            if constexpr (IsSameType<T_DX, hifloat8_t>::value) {
                RegTensor<T_DX> dxRegHif8;
                Cast<T_DX, float, castTraitFp322Hifp8>(dxRegHif8, scalesXResultReg, maskReg);
                AddrReg dxHif8Off = CreateAddrReg<T_DX>(r, static_cast<uint32_t>(colsAlignHiFP8), i, oneRepeat);
                StoreAlign<T_DX, StoreDist::DIST_PACK4_B32>(dxAddr, dxRegHif8, dxHif8Off, maskReg);
            } else if constexpr (IsSameType<T_DX, int8_t>::value) {
                RegTensor<T_DX> dxRegInt8;
                RegTensor<half> dxRegFp16;
                RegTensor<int32_t> dxRegInt32;
                Cast<int32_t, float, castTraitFp322Int32>(dxRegInt32, scalesXResultReg, maskReg);
                Cast<float, int32_t, castTraitInt322Fp32>(scalesXResultReg, dxRegInt32, maskReg);
                Cast<half, float, castTraitFp322Fp16>(dxRegFp16, scalesXResultReg, maskReg);
                Cast<T_DX, half, castTraitFp162Int8>(dxRegInt8, dxRegFp16, maskReg);
                AddrReg dxInt8Off = CreateAddrReg<T_DX>(r, static_cast<uint32_t>(colsAlignHiFP8), i, oneRepeat);
                StoreAlign<T_DX, StoreDist::DIST_PACK4_B32>(dxAddr, dxRegInt8, dxInt8Off, maskReg);
            }
        }
    }
}
template <typename T_DY, typename T_X, typename T_GAMMA>
__simd_vf__ inline void RmsNormGradQuantDxFullLoadComputeMulVF(__ubuf__ T_GAMMA* gammaAddr, __ubuf__ T_DY* dyAddr,
                                                               __ubuf__ T_X* xAddr, __ubuf__ float* rstdAddr,
                                                               __ubuf__ float* reduceAddr, uint16_t loopRow,
                                                               uint16_t repeatCount, int64_t colsVal,
                                                               int64_t colsAlignBlock, int64_t colsAlign2VL)
{
    constexpr uint32_t oneRepeat = V_LENGTH;
    RegTensor<float> gammaReg, dyReg, xReg, rstdReg, mulReg0, mulReg2, mulReg3;
    for (uint16_t r = 0; r < loopRow; r++) {
        uint32_t sreg = colsVal;
        MaskReg maskReg = CreateMask<float, MaskPattern::ALL>();
        AscendC::Reg::AddrReg arOff2 = AscendC::Reg::CreateAddrReg<float>(r, 1);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr, arOff2);
        for (uint16_t i = 0; i < repeatCount; i++) {
            maskReg = UpdateMask<float>(sreg);
            LoadAndCast(gammaReg, gammaAddr, maskReg, static_cast<uint32_t>(i * oneRepeat));
            AddrReg dyOff = CreateAddrReg<T_DY>(r, static_cast<uint32_t>(colsAlignBlock), i, oneRepeat);
            LoadAndCastAddrReg(dyReg, dyAddr, maskReg, dyOff);
            Mul(mulReg2, dyReg, gammaReg, maskReg);
            AddrReg xOff = CreateAddrReg<T_X>(r, static_cast<uint32_t>(colsAlignBlock), i, oneRepeat);
            LoadAndCastAddrReg(xReg, xAddr, maskReg, xOff);
            Mul(mulReg0, xReg, rstdReg, maskReg);
            Mul(mulReg3, mulReg2, mulReg0, maskReg);
            AddrReg reduceOff = CreateAddrReg<float>(r, static_cast<uint32_t>(colsAlign2VL), i, oneRepeat);
            StoreAlign(reduceAddr, mulReg3, reduceOff, maskReg);
        }
    }
}

template <typename T_DY, typename T_X, typename T_GAMMA, typename T_DX, typename T_DGAMMA, typename T_SCALES_X,
          typename T_OFFSET_X, bool HAS_OFFSET_X, bool DIV_MODE>
class RegbaseDxFullLoad {
public:
    __aicore__ inline RegbaseDxFullLoad(TPipe* pipe, const RmsNormGradQuantRegbaseDxTilingData* tilingData)
        : Ppipe_(pipe), tiling_(tilingData)
    {}

    __aicore__ inline void Init(__gm__ uint8_t* dy, __gm__ uint8_t* x, __gm__ uint8_t* rstd, __gm__ uint8_t* gamma,
                                __gm__ uint8_t* scales_x, __gm__ uint8_t* offset_x, __gm__ uint8_t* dx,
                                __gm__ uint8_t* dgamma)
    {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        if constexpr (IsSameType<T_DX, hifloat8_t>::value) {
            AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
        }
#endif
        usedCoreNum_ = tiling_->usedCoreNumDx;
        uint32_t coreIdx = GetBlockIdx();
        if (coreIdx >= usedCoreNum_) {
            return;
        }
        rows_ = tiling_->rows;
        cols_ = tiling_->cols;
        blockFactor_ = tiling_->blockFactorDx;

        colsAlignBlock_ = IsSameType<T_X, float>::value ? AlignUp(cols_, FLOAT_NUM_BLOCK) :
                                                          AlignUp(cols_, HALF_NUM_BLOCK);
        if constexpr (IsSameType<T_DX, hifloat8_t>::value || IsSameType<T_DX, int8_t>::value) {
            colsAlignHiFP8_ = AlignUp(cols_, HIFP8_NUM_BLOCK);
        }
        colsAlign2VL_ = AlignUp(cols_, FLOAT_NUM_2VL);

        ubFactor_ = UB_FACTOR_DX_FULL_LOAD;
        ubFactorD_ = colsAlign2VL_;
        ubFactorN_ = ubFactor_ / ubFactorD_;
        avgFactor1_ = 1.0f / cols_;

        dyGm_.SetGlobalBuffer((__gm__ T_DY*)dy + coreIdx * blockFactor_ * cols_);
        xGm_.SetGlobalBuffer((__gm__ T_X*)x + coreIdx * blockFactor_ * cols_);
        rstdGm_.SetGlobalBuffer((__gm__ float*)rstd + coreIdx * blockFactor_);
        gammaGm_.SetGlobalBuffer((__gm__ T_GAMMA*)gamma);
        dxGm_.SetGlobalBuffer((__gm__ T_DX*)dx + coreIdx * blockFactor_ * cols_);

        Ppipe_->InitBuffer(inQueueDy_, DB_NUM, ubFactor_ * sizeof(float));
        Ppipe_->InitBuffer(inQueueX_, DB_NUM, ubFactor_ * sizeof(float));
        Ppipe_->InitBuffer(inQueueRstd_, DB_NUM, AlignUp(ubFactorN_, V_LENGTH) * sizeof(float));
        Ppipe_->InitBuffer(outQueueDx_, DB_NUM, ubFactor_ * sizeof(float));
        Ppipe_->InitBuffer(inQueueGamma_, 1, ubFactor_ * sizeof(float));
        Ppipe_->InitBuffer(reduceBuf_, ubFactorN_ * colsAlign2VL_ * sizeof(float));
        Ppipe_->InitBuffer(tmpSumBuf_, AlignUp(ubFactorN_, V_LENGTH) * sizeof(float));
        scalesXGm_.SetGlobalBuffer((__gm__ T_SCALES_X*)scales_x);
        Ppipe_->InitBuffer(inQueueScalesX_, 1, sizeof(T_SCALES_X));
        if constexpr (HAS_OFFSET_X) {
            offsetXGm_.SetGlobalBuffer((__gm__ T_OFFSET_X*)offset_x);
            Ppipe_->InitBuffer(inQueueOffsetX_, 1, sizeof(T_OFFSET_X));
        }
    }
    __aicore__ inline void Process()
    {
        uint32_t coreIdx = GetBlockIdx();
        if (coreIdx >= usedCoreNum_) {
            return;
        }
        // copyInScalesX
        CopyInScalesX();
        if constexpr (HAS_OFFSET_X) {
            CopyInOffsetX();
        }
        int64_t blockTail = rows_ - (usedCoreNum_ - 1) * blockFactor_;
        int64_t calcRowNum = coreIdx == usedCoreNum_ - 1 ? blockTail : blockFactor_;
        int64_t calcRowNumRemain = calcRowNum;
        for (int64_t rowIdx = 0; rowIdx < calcRowNum; rowIdx += ubFactorN_) {
            int64_t calcRowNumSub = Min(ubFactorN_, calcRowNumRemain);
            SubProcess(rowIdx, calcRowNumSub);
            calcRowNumRemain -= ubFactorN_;
        }
        if (calcRowNum > 0) {
            inQueueGamma_.FreeTensor(gammaLocal_);
        }
        inQueueScalesX_.FreeTensor(scalesXLocal_);
        if constexpr (HAS_OFFSET_X) {
            inQueueOffsetX_.FreeTensor(offsetXLocal_);
        }
    }

    __aicore__ inline void SubProcess(int64_t rowIdx, int64_t calcRowNumSub)
    {
        if (rowIdx == 0) {
            CopyInGamma();
        }
        CopyInDy(rowIdx, calcRowNumSub);
        LocalTensor<float> dyLocal = inQueueDy_.DeQue<float>();
        CopyInX(rowIdx, calcRowNumSub);
        LocalTensor<float> xLocal = inQueueX_.DeQue<float>();
        CopyInRstd(rowIdx, calcRowNumSub);
        LocalTensor<float> rstdLocal = inQueueRstd_.DeQue<float>();
        LocalTensor<T_GAMMA> gammaLocal = gammaLocal_;
        LocalTensor<float> tmpSumLocal = tmpSumBuf_.Get<float>();

        LocalTensor<float> reduceLocal = reduceBuf_.Get<float>();
        uint16_t loopRow = calcRowNumSub;

        constexpr uint32_t oneRepeat = V_LENGTH;
        uint16_t repeatCount = DivCeil(cols_, oneRepeat);
        __ubuf__ T_GAMMA* gammaAddr = (__ubuf__ T_GAMMA*)gammaLocal.GetPhyAddr();
        __ubuf__ T_DY* dyAddr = (__ubuf__ T_DY*)dyLocal.GetPhyAddr();
        __ubuf__ T_X* xAddr = (__ubuf__ T_X*)xLocal.GetPhyAddr();
        __ubuf__ float* rstdAddr = (__ubuf__ float*)rstdLocal.GetPhyAddr();
        __ubuf__ float* reduceAddr = (__ubuf__ float*)reduceLocal.GetPhyAddr();
        asc_vf_call<RmsNormGradQuantDxFullLoadComputeMulVF<T_DY, T_X, T_GAMMA>>(gammaAddr, dyAddr, xAddr, rstdAddr,
                                                                                reduceAddr, loopRow, repeatCount, cols_,
                                                                                colsAlignBlock_, colsAlign2VL_);

        MultiReduceSum(tmpSumLocal, reduceLocal, calcRowNumSub);
        LocalTensor<T_DX> dxLocal = outQueueDx_.AllocTensor<T_DX>();
        LocalTensor<T_SCALES_X> scalesXLocal;
        LocalTensor<T_OFFSET_X> offsetXLocal;
        __ubuf__ float* meanAddr = (__ubuf__ float*)tmpSumLocal.GetPhyAddr();
        __ubuf__ T_DX* dxAddr = (__ubuf__ T_DX*)dxLocal.GetPhyAddr();
        __ubuf__ T_SCALES_X* scalesXAddr;
        __ubuf__ T_OFFSET_X* offsetXAddr = nullptr;

        scalesXLocal = scalesXLocal_;
        scalesXAddr = (__ubuf__ T_SCALES_X*)scalesXLocal.GetPhyAddr();
        if constexpr (HAS_OFFSET_X) {
            offsetXLocal = offsetXLocal_;
            offsetXAddr = (__ubuf__ T_OFFSET_X*)offsetXLocal.GetPhyAddr();
        }

        asc_vf_call<RmsNormGradQuantDxFullLoadComputeDxVF<T_DY, T_X, T_GAMMA, T_DX, T_SCALES_X, T_OFFSET_X,
                                                          HAS_OFFSET_X, DIV_MODE>>(
            gammaAddr, dyAddr, xAddr, rstdAddr, meanAddr, dxAddr, scalesXAddr, offsetXAddr, loopRow, repeatCount, cols_,
            colsAlignBlock_, colsAlign2VL_, colsAlignHiFP8_, avgFactor1_);
        inQueueDy_.FreeTensor(dyLocal);
        inQueueX_.FreeTensor(xLocal);
        inQueueRstd_.FreeTensor(rstdLocal);
        outQueueDx_.EnQue(dxLocal);
        CopyOutDx(rowIdx, calcRowNumSub);
    }

    __aicore__ inline void CopyInRstd(int64_t rowIdx, int64_t count)
    {
        LocalTensor<float> rstdLocal = inQueueRstd_.AllocTensor<float>();
        DataCopyExtParams copyParams{
            1,                                            // blockCount
            static_cast<uint32_t>(count * sizeof(float)), // blockLen
            0,                                            // srcStride
            0,                                            // dstStride
            0                                             // rsv
        };
        DataCopyPad(rstdLocal, rstdGm_[rowIdx], copyParams, {true, 0, 0, 0});
        inQueueRstd_.EnQue(rstdLocal);
    }

    __aicore__ inline void CopyInGamma()
    {
        LocalTensor<T_GAMMA> gammaLocal = inQueueGamma_.AllocTensor<T_GAMMA>();
        DataCopyExtParams copyParams{
            1,                                              // blockCount
            static_cast<uint32_t>(cols_ * sizeof(T_GAMMA)), // blockLen
            0,                                              // srcStride
            0,                                              // dstStride
            0                                               // rsv
        };

        DataCopyPad(gammaLocal, gammaGm_, copyParams, {true, 0, 0, 0});
        inQueueGamma_.EnQue(gammaLocal);
        gammaLocal_ = inQueueGamma_.DeQue<T_GAMMA>();
    }

    __aicore__ inline void CopyInScalesX()
    {
        LocalTensor<T_SCALES_X> scalesXLocal = inQueueScalesX_.AllocTensor<T_SCALES_X>();
        DataCopyExtParams copyParams{
            1,                                             // blockCount
            static_cast<uint32_t>(1 * sizeof(T_SCALES_X)), // blockLen
            0,                                             // srcStride
            0,                                             // dstStride
            0                                              // rsv
        };

        DataCopyPad(scalesXLocal, scalesXGm_, copyParams, {true, 0, 0, 0});
        inQueueScalesX_.EnQue(scalesXLocal);
        scalesXLocal_ = inQueueScalesX_.DeQue<T_SCALES_X>();
    }

    __aicore__ inline void CopyInOffsetX()
    {
        LocalTensor<T_OFFSET_X> offsetXLocal = inQueueOffsetX_.AllocTensor<T_OFFSET_X>();
        DataCopyExtParams copyParams{
            1,                                             // blockCount
            static_cast<uint32_t>(1 * sizeof(T_OFFSET_X)), // blockLen
            0,                                             // srcStride
            0,                                             // dstStride
            0                                              // rsv
        };

        DataCopyPad(offsetXLocal, offsetXGm_, copyParams, {true, 0, 0, 0});
        inQueueOffsetX_.EnQue(offsetXLocal);
        offsetXLocal_ = inQueueOffsetX_.DeQue<T_OFFSET_X>();
    }

    __aicore__ inline void CopyInDy(int64_t rowIdx, int64_t calcRow)
    {
        LocalTensor<T_DY> dyLocal = inQueueDy_.AllocTensor<T_DY>();
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(calcRow),              // blockCount
            static_cast<uint32_t>(cols_ * sizeof(T_DY)), // blockLen
            0,                                           // srcStride
            0,                                           // dstStride
            0                                            // rsv
        };

        DataCopyPad(dyLocal, dyGm_[rowIdx * cols_], copyParams, {true, 0, 0, 0});
        inQueueDy_.EnQue(dyLocal);
    }

    __aicore__ inline void CopyInX(int64_t rowIdx, int64_t calcRow)
    {
        LocalTensor<T_X> xLocal = inQueueX_.AllocTensor<T_X>();
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(calcRow),             // blockCount
            static_cast<uint32_t>(cols_ * sizeof(T_X)), // blockLen
            0,                                          // srcStride
            0,                                          // dstStride
            0                                           // rsv
        };

        DataCopyPad(xLocal, xGm_[rowIdx * cols_], copyParams, {true, 0, 0, 0});
        inQueueX_.EnQue(xLocal);
    }

    __aicore__ inline void MultiReduceSum(LocalTensor<float>& dstLocal, LocalTensor<float>& srcLocal, int64_t rows)
    {
        __ubuf__ float* srcAddr = (__ubuf__ float*)srcLocal.GetPhyAddr();
        uint32_t colsTail = colsAlign2VL_ - cols_;
        if (colsTail > V_LENGTH) {
            // 当要补的个数大于64时，需要两个寄存器进行填充（一个完整的全0 regtensor
            // 加上 利用shiftleft将非对齐位置补0）
            uint32_t colsStartLastTwoVL = colsAlign2VL_ - V_LENGTH * NUM_TWO;
            uint32_t colsStartLastOneVL = colsAlign2VL_ - V_LENGTH;
            uint32_t colsValidLastTwoVL = V_LENGTH * NUM_TWO - colsTail;
            asc_vf_call<RmsNormGradQuantDxFullLoadZeroTailMoreVF>(srcAddr, rows, colsAlign2VL_, colsStartLastTwoVL,
                                                                  colsStartLastOneVL, colsValidLastTwoVL);
        } else if (colsTail == V_LENGTH) {
            // 当要补的个数等于64时，直接dup一个全0的regtensor进行填充
            uint32_t colsStartLastOneVL = colsAlign2VL_ - V_LENGTH;
            asc_vf_call<RmsNormGradQuantDxFullLoadZeroTailEqualVF>(srcAddr, rows, colsAlign2VL_, colsStartLastOneVL);
        } else if (colsTail > 0) {
            // 当要补的个数小于64时，利用shiftleft将非对齐位置补0
            uint32_t colsStartLastOneVL = colsAlign2VL_ - V_LENGTH;
            uint32_t colsValidLastOneVL = V_LENGTH - colsTail;
            asc_vf_call<RmsNormGradQuantDxFullLoadZeroTailLessVF>(srcAddr, rows, colsAlign2VL_, colsStartLastOneVL,
                                                                  colsValidLastOneVL);
        }
        uint32_t srcShape[2] = {uint32_t(rows), uint32_t(colsAlign2VL_)};
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(dstLocal, srcLocal, srcShape, false);
    }

    __aicore__ inline void CopyOutDx(int64_t rowIdx, int64_t calcRow)
    {
        LocalTensor<T_DX> dxLocal = outQueueDx_.DeQue<T_DX>();
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(calcRow),              // blockCount
            static_cast<uint32_t>(cols_ * sizeof(T_DX)), // blockLen
            0,                                           // srcStride
            0,                                           // dstStride
            0                                            // rsv
        };
        DataCopyPad(dxGm_[rowIdx * cols_], dxLocal, copyParams);
        outQueueDx_.FreeTensor(dxLocal);
    }

private:
    TPipe* Ppipe_;
    const RmsNormGradQuantRegbaseDxTilingData* tiling_;
    GlobalTensor<T_DY> dyGm_;
    GlobalTensor<T_X> xGm_;
    GlobalTensor<T_GAMMA> gammaGm_;
    GlobalTensor<float> rstdGm_;
    GlobalTensor<T_DX> dxGm_;
    GlobalTensor<T_SCALES_X> scalesXGm_;
    GlobalTensor<T_OFFSET_X> offsetXGm_;
    TQue<QuePosition::VECIN, DEPTH_TWO> inQueueDy_;
    TQue<QuePosition::VECIN, DEPTH_TWO> inQueueX_;
    TQue<QuePosition::VECIN, DEPTH_TWO> inQueueRstd_;
    TQue<QuePosition::VECOUT, DEPTH_TWO> outQueueDx_;
    TQue<QuePosition::VECIN, DEPTH_TWO> inQueueGamma_;
    TQue<QuePosition::VECIN, DEPTH_TWO> inQueueScalesX_;
    TQue<QuePosition::VECIN, DEPTH_TWO> inQueueOffsetX_;
    TBuf<TPosition::VECCALC> reduceBuf_;
    TBuf<TPosition::VECCALC> tmpSumBuf_;
    LocalTensor<T_GAMMA> gammaLocal_;
    LocalTensor<T_SCALES_X> scalesXLocal_;
    LocalTensor<T_OFFSET_X> offsetXLocal_;

    uint32_t usedCoreNum_;
    int64_t rows_;
    int64_t cols_;
    int64_t colsAlignBlock_;
    int64_t colsAlign2VL_;
    int64_t colsAlignHiFP8_;
    int64_t blockFactor_;
    int64_t ubFactor_;
    int64_t ubFactorN_;
    int64_t ubFactorD_;
    float avgFactor1_;

private:
    // （colsTail == V_LENGTH：整寄存器补零）
    static __simd_vf__ inline void RmsNormGradQuantDxFullLoadZeroTailEqualVF(__ubuf__ float* srcAddr, int64_t rows,
                                                                             uint32_t colsAlign2VL,
                                                                             uint32_t colsStartLastOneVL)
    {
        RegTensor<float> srcReg;
        MaskReg maskRegAll = CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        Duplicate(srcReg, 0.0f, maskRegAll);
        for (uint16_t r = 0; r < (uint16_t)rows; r++) {
            AddrReg zeroOff = CreateAddrReg<float>(r, colsAlign2VL);
            StoreAlign(srcAddr + colsStartLastOneVL, srcReg, zeroOff, maskRegAll);
        }
    }

    // （0 < colsTail < V_LENGTH：ShiftLefts 抹尾）
    static __simd_vf__ inline void RmsNormGradQuantDxFullLoadZeroTailLessVF(__ubuf__ float* srcAddr, int64_t rows,
                                                                            uint32_t colsAlign2VL,
                                                                            uint32_t colsStartLastOneVL,
                                                                            uint32_t colsValidLastOneVL)
    {
        RegTensor<float> xTailReg;
        RegTensor<float> xTailRegshiftLeft;
        MaskReg pregTail = UpdateMask<float>(colsValidLastOneVL);
        MaskReg maskRegAll = CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        for (uint16_t r = 0; r < (uint16_t)rows; r++) {
            AddrReg tailOff = CreateAddrReg<float>(r, colsAlign2VL);
            LoadAlign(xTailReg, srcAddr + colsStartLastOneVL, tailOff);
            // 利用shiftleft将非对齐位置补0
            ShiftLefts((RegTensor<uint32_t>&)xTailRegshiftLeft, (RegTensor<uint32_t>&)xTailReg, static_cast<int16_t>(0),
                       pregTail);
            StoreAlign(srcAddr + colsStartLastOneVL, xTailRegshiftLeft, tailOff, maskRegAll);
        }
    }

    // （colsTail > V_LENGTH：整寄存器补零 + ShiftLefts 抹尾）
    static __simd_vf__ inline void RmsNormGradQuantDxFullLoadZeroTailMoreVF(__ubuf__ float* srcAddr, int64_t rows,
                                                                            uint32_t colsAlign2VL,
                                                                            uint32_t colsStartLastTwoVL,
                                                                            uint32_t colsStartLastOneVL,
                                                                            uint32_t colsValidLastTwoVL)
    {
        RegTensor<float> xTailReg;
        RegTensor<float> xTailRegshiftLeft;
        RegTensor<float> srcReg;
        MaskReg pregTail = UpdateMask<float>(colsValidLastTwoVL);
        MaskReg maskRegAll = CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        Duplicate(srcReg, 0.0f, maskRegAll);
        for (uint16_t r = 0; r < (uint16_t)rows; r++) {
            AddrReg tailTwoOff = CreateAddrReg<float>(r, colsAlign2VL);
            AddrReg tailOneOff = CreateAddrReg<float>(r, colsAlign2VL);
            LoadAlign(xTailReg, srcAddr + colsStartLastTwoVL, tailTwoOff);
            // 利用shiftleft将非对齐位置补0
            ShiftLefts((RegTensor<uint32_t>&)xTailRegshiftLeft, (RegTensor<uint32_t>&)xTailReg, static_cast<int16_t>(0),
                       pregTail);
            StoreAlign(srcAddr + colsStartLastTwoVL, xTailRegshiftLeft, tailTwoOff, maskRegAll);
            StoreAlign(srcAddr + colsStartLastOneVL, srcReg, tailOneOff, maskRegAll);
        }
    }
};
} // namespace RmsNormGradQuant
#endif // RMS_NORM_GRAD_REGBASE_DX_FULL_LOAD_H
