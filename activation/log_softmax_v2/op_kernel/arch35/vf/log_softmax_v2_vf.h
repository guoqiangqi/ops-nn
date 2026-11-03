/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file log_softmax_v2_vf.h
 * \brief Register-level vector functions (__simd_vf__) for LogSoftmaxV2 on Ascend 950.
 *
 * These __simd_vf__ functions operate on UB addresses and scalar arguments.
 * GM transfers, queue management, and dispatch are handled by the caller.
 *
 * Note: VF 体内禁止调用 __aicore__ 标记的宿主函数（如 CeilDivision），
 * 块内此类循环次数计算已展开为等价算术 (num + VL - 1) / VL（分母为非零常量，与
 * CeilDivision 的 (num1 + num2 - 1) / num2 分支完全等价）。
 */

#ifndef ASCENDC_LOG_SOFTMAX_V2_VF_H_
#define ASCENDC_LOG_SOFTMAX_V2_VF_H_

#include "kernel_operator.h"
#include "../../../softmax_v2/arch35/softmax_v2_base.h"

#ifndef INFINITY
#define INFINITY (__builtin_inff())
#endif

namespace LogSoftmaxV2Ops {
using namespace AscendC;
using namespace AscendC::Reg;
using namespace SoftmaxV2Ops;

// 原 log_softmax_v2_ar_recompute.h 的命名空间级常量（宿主 Process 与 ArRecomputeCalculateMaxVF 共用）
constexpr static float CONST_FP32_MIN = -(__builtin_inff());

// 原 log_softmax_v2_ara_full_load.h 的行偏移常量（宿主 SumRLessThan4/8 与 VF 体内共用）
constexpr uint32_t ROW_TWO_OFFSET = 2;
constexpr uint32_t ROW_THREE_OFFSET = 3;
constexpr uint32_t ROW_FOUR_OFFSET = 4;
constexpr uint32_t ROW_FIVE_OFFSET = 5;
constexpr uint32_t ROW_SIX_OFFSET = 6;
constexpr uint32_t ROW_SEVEN_OFFSET = 7;

// ---------------------------------------------------------------------------
// __simd_callee__ helpers：dtype 自适应 Load/Store 与行累加（仅被本文件 VF 体内调用）。
// ---------------------------------------------------------------------------

// （xToFp32_ == !IsSameType<Tx, float>::value 等价展开）
template <typename T>
__simd_callee__ inline void LoadTensorForDtypeT(__ubuf__ T* src, AscendC::Reg::RegTensor<float>& dst,
                                                AscendC::Reg::MaskReg& preg, uint32_t offset)
{
    if constexpr (!IsSameType<T, float>::value) {
        AscendC::Reg::RegTensor<T> xFp16;
        AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(xFp16, ((__ubuf__ T*)src + offset));
        AscendC::Reg::Cast<float, T, castTraitFp16ToFp32>(dst, xFp16, preg);
    } else {
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(dst, (__ubuf__ float*)src + offset);
    }
}

template <typename T>
__simd_callee__ inline void LoadTensorForDtypeTIn(__ubuf__ T* src, AscendC::Reg::RegTensor<float>& dst,
                                                  AscendC::Reg::MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T, float>::value) {
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(dst, src + offset);
    } else {
        AscendC::Reg::RegTensor<T> xFp16;
        LoadAlign<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(xFp16, src + offset);
        Cast<float, T, castTraitFp16ToFp32>(dst, xFp16, preg);
    }
}

// （两者完全一致）
template <typename T>
__simd_callee__ inline void LoadTensorForDtypeT1(__ubuf__ T* src, AscendC::Reg::RegTensor<float>& dst,
                                                 AscendC::Reg::MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T, float>::value) {
        LoadAlign<float, LoadDist::DIST_NORM>(dst, (__ubuf__ float*)src + offset);
    } else { // fp16、bf16
        RegTensor<T> xFp16;
        LoadAlign<T, LoadDist::DIST_UNPACK_B16>(xFp16, ((__ubuf__ T*)src + offset));
        Cast<float, T, castTraitFp16ToFp32>(dst, xFp16, preg);
    }
}

template <typename T>
__simd_callee__ inline void StoreTensorForDtypeTOut(__ubuf__ T* dst, AscendC::Reg::RegTensor<float>& src,
                                                    AscendC::Reg::MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T, float>::value) {
        StoreAlign<T, AscendC::Reg::StoreDist::DIST_NORM>(dst + offset, src, preg);
    } else {
        AscendC::Reg::RegTensor<T> xFp16;
        Cast<T, float, castTraitFp32ToFp16>(xFp16, src, preg);
        StoreAlign<T, AscendC::Reg::StoreDist::DIST_PACK_B32>(dst + offset, xFp16, preg);
    }
}

__simd_callee__ inline void TwoRowAddExpWithTail(RegTensor<float>& dst, __ubuf__ float* input, MaskReg& preg,
                                                 uint32_t offset1, uint32_t offset2, uint32_t offset3, uint32_t offset4,
                                                 RegTensor<float>& rem, RegTensor<float>& nextRow,
                                                 RegTensor<float>& remNextRow)
{
    LoadAlign(dst, ((__ubuf__ float*)(input) + (offset1)));
    LoadAlign(rem, ((__ubuf__ float*)(input) + (offset2)));
    Exp(dst, dst, preg);
    Exp(rem, rem, preg);
    Add(dst, dst, rem, preg);
    LoadAlign(nextRow, ((__ubuf__ float*)(input) + (offset3)));
    LoadAlign(remNextRow, ((__ubuf__ float*)(input) + (offset4)));
    Exp(nextRow, nextRow, preg);
    Exp(remNextRow, remNextRow, preg);
    Add(nextRow, nextRow, remNextRow, preg);
    Add(dst, dst, nextRow, preg);
}

// 与 softmax_v2_vf.h 的无 Exp 同名版本语义不同，二者分属不同命名空间互不影响）
__simd_callee__ inline void TwoRowAdd(RegTensor<float>& dst, __ubuf__ float* input, MaskReg& preg, uint32_t offset1,
                                      uint32_t offset2, RegTensor<float>& nextRow)
{
    LoadAlign(dst, ((__ubuf__ float*)(input) + (offset1)));
    LoadAlign(nextRow, ((__ubuf__ float*)(input) + (offset2)));
    Exp(dst, dst, preg);
    Exp(nextRow, nextRow, preg);
    Add(dst, dst, nextRow, preg);
}

__simd_callee__ inline void BinaryAddVF(__ubuf__ float* binaryAddTmpAddr, uint32_t rLoopStride, uint32_t offset,
                                        uint16_t binaryAddKLoop, uint16_t binaryAddInnerLoop,
                                        uint16_t binaryAddLastLoop, MaskReg& pregLoop, RegTensor<float>& x1,
                                        RegTensor<float>& x2, RegTensor<float>& x3, RegTensor<float>& x4)
{
    uint16_t curBinaryAddInnerLoop = binaryAddInnerLoop;
    for (uint16_t i = 0; i < binaryAddKLoop; i++) {
        curBinaryAddInnerLoop = curBinaryAddInnerLoop / ROW_FOUR_OFFSET;
        for (uint16_t j = 0; j < curBinaryAddInnerLoop; j++) {
            // 四路行折叠: 行索引 j*4+N 非循环变量, 保持标量 offset 寻址(与原版一致)
            __ubuf__ float* binBase = (__ubuf__ float*)binaryAddTmpAddr + offset;
            LoadAlign(x1, binBase + static_cast<uint32_t>(j * ROW_FOUR_OFFSET) * rLoopStride);
            LoadAlign(x2, binBase + static_cast<uint32_t>(j * ROW_FOUR_OFFSET + 1) * rLoopStride);
            Add(x1, x1, x2, pregLoop);
            LoadAlign(x3, binBase + static_cast<uint32_t>(j * ROW_FOUR_OFFSET + ROW_TWO_OFFSET) * rLoopStride);
            LoadAlign(x4, binBase + static_cast<uint32_t>(j * ROW_FOUR_OFFSET + ROW_THREE_OFFSET) * rLoopStride);
            Add(x3, x3, x4, pregLoop);
            Add(x1, x1, x3, pregLoop);
            AscendC::Reg::AddrReg binOutRegAddr = AscendC::Reg::CreateAddrReg<float>(j, rLoopStride);
            StoreAlign(binBase, x1, binOutRegAddr, pregLoop);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }
    for (uint16_t i = 0; i < binaryAddLastLoop; i++) {
        LoadAlign(x1, ((__ubuf__ float*)binaryAddTmpAddr + offset));
        LoadAlign(x2, ((__ubuf__ float*)binaryAddTmpAddr + rLoopStride + offset));
        Add(x1, x1, x2, pregLoop);
        StoreAlign(((__ubuf__ float*)binaryAddTmpAddr + offset), x1, pregLoop);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }
}

// ---------------------------------------------------------------------------
// ArSmallR：CalcMaxSubExp / CalcOutput
// ---------------------------------------------------------------------------

// 块内类成员 tl_->tileA0Len 由宿主取值后经 tileA0Len 传入
template <typename Tx>
__simd_vf__ inline void ArSmallRCalcMaxSubExpVF(__ubuf__ Tx* xAddr, __ubuf__ float* tmpAddr, __ubuf__ float* tmpAddr2,
                                                uint16_t aLoopTimes, uint16_t rLoopTimes, uint32_t curTileA0Len,
                                                uint32_t tileA0Len)
{
    Reg::RegTensor<Tx> reg0;
    Reg::RegTensor<float> reg1, reg2, reg3, maxReg;
    Reg::MaskReg mask;
    uint32_t width = curTileA0Len;
    uint32_t tileA0LenLocal = tileA0Len;

    for (uint16_t j = 0; j < aLoopTimes; j++) {
        mask = Reg::UpdateMask<uint32_t>(width);
        Reg::Duplicate<float>(maxReg, static_cast<float>(-INFINITY));

        for (uint16_t i = 0; i < rLoopTimes; i++) {
            uint32_t offset = j * VL_FP32 + i * tileA0LenLocal;
            LoadTensorForDtypeT(xAddr, reg1, mask, offset);
            Reg::Max(maxReg, maxReg, reg1, mask);
        }

        for (uint16_t i = 0; i < rLoopTimes; i++) {
            uint32_t offset = j * VL_FP32 + i * tileA0LenLocal;
            LoadTensorForDtypeT(xAddr, reg2, mask, offset);
            Reg::Sub(reg2, reg2, maxReg, mask);
            Reg::StoreAlign(tmpAddr2 + offset, reg2, mask);
            Reg::Exp(reg2, reg2, mask);
            Reg::StoreAlign(tmpAddr + offset, reg2, mask);
        }
    }
}

// 块内类成员 tl_->tileA0Len 由宿主取值后经 tileA0Len 传入，
// 类内 static constexpr yToFp32_ 等价展开为 IsSameType<Ty, float>::value
template <typename Ty>
__simd_vf__ inline void ArSmallRCalcOutputVF(__ubuf__ float* sumAddr, __ubuf__ float* tmpAddr2, __ubuf__ Ty* tmpAddrTy,
                                             uint16_t aLoopTimes, uint16_t rLoopTimes, uint32_t curTileA0Len,
                                             uint32_t tileA0Len)
{
    Reg::RegTensor<float> reg1;
    Reg::RegTensor<float> sumReg, lnReg;
    Reg::MaskReg mask;

    uint32_t sreg = curTileA0Len;
    uint32_t tileA0LenLocal = tileA0Len;

    for (uint16_t j = 0; j < aLoopTimes; j++) { // 列
        mask = Reg::UpdateMask<float>(sreg);
        // sum 每列一个, 一维地址寄存器按 VL_FP32 步进
        Reg::AddrReg sumRegAddr = Reg::CreateAddrReg<float>(j, VL_FP32);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(sumReg, (__ubuf__ float*)sumAddr, sumRegAddr);
        Reg::Ln(lnReg, sumReg, mask);

        for (uint16_t i = 0; i < rLoopTimes; i++) { // 行
            uint32_t offset = j * VL_FP32 + i * tileA0LenLocal;

            Reg::LoadAlign(reg1, tmpAddr2 + offset);
            Reg::Sub(reg1, reg1, lnReg, mask);

            if constexpr (IsSameType<Ty, float>::value) {
                Reg::StoreAlign(tmpAddrTy + offset, reg1, mask);
            } else { // fp16、bf16
                Reg::RegTensor<Ty> xFp16;
                Reg::Cast<Ty, float, castTraitFp32ToFp16>(xFp16, reg1, mask);
                Reg::StoreAlign<Ty, Reg::StoreDist::DIST_PACK_B32>(tmpAddrTy + offset, xFp16, mask);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// AR FullLoad：FirstNormCompute / SecondNormComputePost（小/大分支）/
// SecondNormComputeWithExpPost（小/大分支）/ SecondNormCompute
// ---------------------------------------------------------------------------

template <typename T_in>
__simd_vf__ inline void ArFullLoadFirstNormComputeVF(__ubuf__ T_in* xInAddr, __ubuf__ float* xTmpLocalAddr,
                                                     uint16_t ubActualA, int64_t rAligned, int64_t ubActualR,
                                                     int64_t tailUbBlockSize, uint16_t rLoopCount,
                                                     uint16_t rLoopCountTmp)
{
    AscendC::Reg::RegTensor<float> vreg0;
    AscendC::Reg::RegTensor<float> vreg1;
    AscendC::Reg::RegTensor<float> vreg2;
    AscendC::Reg::RegTensor<float> vreg3;
    AscendC::Reg::RegTensor<float> vreg4;
    AscendC::Reg::RegTensor<float> vreg5;

    AscendC::Reg::MaskReg maskTail;
    AscendC::Reg::MaskReg maskSub;
    AscendC::Reg::MaskReg maskMax;
    AscendC::Reg::MaskReg maskAll;

    uint32_t sreg0 = tailUbBlockSize;
    uint32_t sreg1 = VL_FP32;
    maskTail = AscendC::Reg::UpdateMask<float>(sreg0);
    maskAll = AscendC::Reg::UpdateMask<float>(sreg1);

    for (uint16_t k = 0; k < ubActualA; k++) {
        uint32_t tailAddrPtr = k * rAligned + VL_FP32 * (rLoopCount - 1);
        AscendC::Reg::Duplicate(vreg0, static_cast<float>(-INFINITY), maskAll);
        LoadTensorForDtypeTIn(xInAddr, vreg1, maskTail, tailAddrPtr);
        AscendC::Reg::Max(vreg1, vreg0, vreg1, maskTail);
        AscendC::Reg::Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vreg0, vreg1, maskTail);

        uint32_t sreg2 = static_cast<uint32_t>(ubActualR - tailUbBlockSize);
        for (uint16_t i = 0; i < rLoopCountTmp; i++) {
            maskMax = AscendC::Reg::UpdateMask<float>(sreg2);
            uint32_t addrPtr = i * VL_FP32 + k * rAligned;
            LoadTensorForDtypeTIn(xInAddr, vreg1, maskMax, addrPtr);
            AscendC::Reg::Max(vreg0, vreg0, vreg1, maskMax);
        }
        AscendC::Reg::Reduce<AscendC::Reg::ReduceType::MAX>(vreg2, vreg0, maskAll);
        AscendC::Reg::Duplicate(vreg3, vreg2, maskAll);

        // 求sub
        uint32_t sreg3 = ubActualR;
        for (uint16_t i = 0; i < rLoopCount; i++) {
            maskSub = AscendC::Reg::UpdateMask<float>(sreg3);
            uint32_t addrPtr = i * VL_FP32 + k * rAligned;
            LoadTensorForDtypeTIn(xInAddr, vreg1, maskSub, addrPtr);
            AscendC::Reg::Sub(vreg4, vreg1, vreg3, maskSub);
            AscendC::Reg::StoreAlign(((__ubuf__ float*)xTmpLocalAddr + addrPtr), vreg4, maskSub);
        }
    }
}

template <typename T_out>
__simd_vf__ inline void ArFullLoadSecondNormPostSmallVF(__ubuf__ T_out* dst, __ubuf__ float* src,
                                                        __ubuf__ float* oriSrc, uint16_t loopTimes, int64_t stride,
                                                        int64_t rSize, uint16_t rLoopCount, uint16_t oriR,
                                                        uint16_t oriRAligned)
{
    uint32_t count = static_cast<uint32_t>(rSize);
    AscendC::Reg::RegTensor<float> aReg, bReg, cReg, dReg;
    AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);
    AscendC::Reg::MaskReg pFull = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg maskOri;
    for (uint16_t i = 0; i < loopTimes; ++i) {
        LoadAlign(aReg, (__ubuf__ float*)src + i * static_cast<uint32_t>(stride));
        Reduce<AscendC::Reg::ReduceType::SUM>(bReg, aReg, pMask);
        Duplicate(cReg, bReg, pFull);
        Log(cReg, cReg, pFull);
        uint32_t sreg0 = static_cast<uint32_t>(oriR);
        for (uint16_t j = 0; j < rLoopCount; ++j) {
            maskOri = AscendC::Reg::UpdateMask<float>(sreg0);
            uint32_t addrPtr = j * VL_FP32 + i * oriRAligned;
            LoadAlign(dReg, ((__ubuf__ float*)oriSrc + addrPtr));
            Sub(dReg, dReg, cReg, maskOri);
            StoreTensorForDtypeTOut(dst, dReg, maskOri, addrPtr);
        }
    }
}

template <typename T_out>
__simd_vf__ inline void ArFullLoadSecondNormPostLargeVF(__ubuf__ T_out* dst, __ubuf__ float* src0, __ubuf__ float* src1,
                                                        __ubuf__ float* oriSrc, uint16_t loopTimes, int64_t stride,
                                                        int64_t rSize, uint16_t rLoopCount, uint16_t oriR,
                                                        uint16_t oriRAligned)
{
    uint32_t count = static_cast<uint32_t>(rSize - VL_FP32);
    AscendC::Reg::RegTensor<float> aReg, bReg, cReg, dReg, eReg;
    AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);
    AscendC::Reg::MaskReg pFull = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg maskOri;
    for (uint16_t i = 0; i < loopTimes; ++i) {
        LoadAlign(aReg, (__ubuf__ float*)src0 + i * static_cast<uint32_t>(stride));
        LoadAlign(bReg, (__ubuf__ float*)src1 + i * static_cast<uint32_t>(stride));
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        Add<float, AscendC::Reg::MaskMergeMode::MERGING>(aReg, aReg, bReg, pMask);
#else
        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pMask);
        Move<float, AscendC::Reg::MaskMergeMode::MERGING>(aReg, cReg, pMask);
#endif
        Reduce<AscendC::Reg::ReduceType::SUM>(bReg, aReg, pFull);
        Duplicate(dReg, bReg, pFull);
        Log(dReg, dReg, pFull);
        uint32_t sreg0 = static_cast<uint32_t>(oriR);
        for (uint16_t j = 0; j < rLoopCount; ++j) {
            maskOri = AscendC::Reg::UpdateMask<float>(sreg0);
            uint32_t addrPtr = j * VL_FP32 + i * oriRAligned;
            LoadAlign(eReg, ((__ubuf__ float*)oriSrc + addrPtr));
            Sub(eReg, eReg, dReg, maskOri);
            StoreTensorForDtypeTOut(dst, eReg, maskOri, addrPtr);
        }
    }
}

template <typename T_out>
__simd_vf__ inline void ArFullLoadSecondNormExpPostSmallVF(__ubuf__ T_out* dst, __ubuf__ float* src,
                                                           __ubuf__ float* oriSrc, uint16_t loopTimes, int64_t stride,
                                                           int64_t rSize, uint16_t rLoopCount, uint16_t oriR,
                                                           uint16_t oriRAligned)
{
    uint32_t count = static_cast<uint32_t>(rSize);
    AscendC::Reg::RegTensor<float> aReg, bReg, cReg, dReg;
    AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);
    AscendC::Reg::MaskReg pFull = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg maskOri;
    for (uint16_t i = 0; i < loopTimes; ++i) {
        AscendC::Reg::AddrReg arsrc = AscendC::Reg::CreateAddrReg<float>(i, stride);
        LoadAlign(aReg, (__ubuf__ float*)src, arsrc);
        Exp(aReg, aReg, pMask);
        Reduce<AscendC::Reg::ReduceType::SUM>(bReg, aReg, pMask);
        Duplicate(cReg, bReg, pFull);
        Log(cReg, cReg, pFull);
        uint32_t sreg0 = static_cast<uint32_t>(oriR);
        for (uint16_t j = 0; j < rLoopCount; ++j) {
            maskOri = AscendC::Reg::UpdateMask<float>(sreg0);
            uint32_t addrPtr = j * VL_FP32 + i * oriRAligned;
            LoadAlign(dReg, ((__ubuf__ float*)oriSrc + addrPtr));
            Sub(dReg, dReg, cReg, maskOri);
            StoreTensorForDtypeTOut(dst, dReg, maskOri, addrPtr);
        }
    }
}

template <typename T_out>
__simd_vf__ inline void ArFullLoadSecondNormExpPostLargeVF(__ubuf__ T_out* dst, __ubuf__ float* src0,
                                                           __ubuf__ float* src1, __ubuf__ float* oriSrc,
                                                           uint16_t loopTimes, int64_t stride, int64_t rSize,
                                                           uint16_t rLoopCount, uint16_t oriR, uint16_t oriRAligned)
{
    uint32_t count = static_cast<uint32_t>(rSize - VL_FP32);
    AscendC::Reg::RegTensor<float> aReg, bReg, cReg, dReg, eReg;
    AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);
    AscendC::Reg::MaskReg pFull = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg maskOri;
    for (uint16_t i = 0; i < loopTimes; ++i) {
        AscendC::Reg::AddrReg arsrc0 = AscendC::Reg::CreateAddrReg<float>(i, stride);
        LoadAlign(aReg, (__ubuf__ float*)src0, arsrc0);
        AscendC::Reg::AddrReg arsrc1 = AscendC::Reg::CreateAddrReg<float>(i, stride);
        LoadAlign(bReg, (__ubuf__ float*)src1, arsrc1);
        Exp(aReg, aReg, pFull);
        Exp(bReg, bReg, pMask);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        Add<float, AscendC::Reg::MaskMergeMode::MERGING>(aReg, aReg, bReg, pMask);
#else
        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pMask);
        Move<float, AscendC::Reg::MaskMergeMode::MERGING>(aReg, cReg, pMask);
#endif
        Reduce<AscendC::Reg::ReduceType::SUM>(bReg, aReg, pFull);
        Duplicate(dReg, bReg, pFull);
        Log(dReg, dReg, pFull);
        uint32_t sreg0 = static_cast<uint32_t>(oriR);
        for (uint16_t j = 0; j < rLoopCount; ++j) {
            maskOri = AscendC::Reg::UpdateMask<float>(sreg0);
            uint32_t addrPtr = j * VL_FP32 + i * oriRAligned;
            LoadAlign(eReg, ((__ubuf__ float*)oriSrc + addrPtr));
            Sub(eReg, eReg, dReg, maskOri);
            StoreTensorForDtypeTOut(dst, eReg, maskOri, addrPtr);
        }
    }
}

// 块内 reduceSumTempTensor.GetPhyAddr() 由包装取值后经 reduceSumTempBase 传入
__simd_vf__ inline void ArFullLoadSecondNormComputeVF(__ubuf__ float* reduceSumTempBase, __ubuf__ float* foldSrcA,
                                                      __ubuf__ float* foldSrcB, __ubuf__ float* tailSrcA,
                                                      __ubuf__ float* tailSrcB, __ubuf__ float* unFoldSrc,
                                                      uint16_t outerLoopTimes, uint16_t mainFoldLoopTimes,
                                                      uint16_t tailFoldLoopTimes, uint16_t unFoldLoopTimes,
                                                      uint32_t outerLoopStride, uint32_t innerLoopStride,
                                                      uint32_t outerLoopDstStride, uint32_t tailFoldElemCount)
{
    __ubuf__ float* dst = (__ubuf__ float*)reduceSumTempBase;
    AscendC::Reg::MaskReg pFull = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::UnalignRegForStore UReg;

    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        dst = (__ubuf__ float*)reduceSumTempBase + i * outerLoopDstStride;
        for (uint16_t j = 0; j < mainFoldLoopTimes; ++j) {
            AscendC::Reg::RegTensor<float> aReg, bReg, cReg, dReg;
            AscendC::Reg::AddrReg arfoldSrcA2d = AscendC::Reg::CreateAddrReg<float>(i, outerLoopStride, j,
                                                                                    innerLoopStride);
            LoadAlign(aReg, (__ubuf__ float*)foldSrcA, arfoldSrcA2d);
            AscendC::Reg::AddrReg arfoldSrcB2d = AscendC::Reg::CreateAddrReg<float>(i, outerLoopStride, j,
                                                                                    innerLoopStride);
            LoadAlign(bReg, (__ubuf__ float*)foldSrcB, arfoldSrcB2d);
            Exp(aReg, aReg, pFull);
            Exp(bReg, bReg, pFull);
            Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pFull);
            Reduce<AscendC::Reg::ReduceType::SUM>(dReg, cReg, pFull);
            AscendC::Reg::StoreUnAlign((__ubuf__ float*&)dst, dReg, UReg, 1);
        }
        for (uint16_t j = 0; j < tailFoldLoopTimes; ++j) {
            uint32_t count = static_cast<uint32_t>(tailFoldElemCount);
            AscendC::Reg::RegTensor<float> aReg, bReg, cReg;
            AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);
            AscendC::Reg::AddrReg artailSrcA2d = AscendC::Reg::CreateAddrReg<float>(i, outerLoopStride, j,
                                                                                    innerLoopStride);
            LoadAlign(aReg, (__ubuf__ float*)tailSrcA, artailSrcA2d);
            AscendC::Reg::AddrReg artailSrcB2d = AscendC::Reg::CreateAddrReg<float>(i, outerLoopStride, j,
                                                                                    innerLoopStride);
            LoadAlign(bReg, (__ubuf__ float*)tailSrcB, artailSrcB2d);
            Exp(aReg, aReg, pFull);
            Exp(bReg, bReg, pFull);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
            Add<float, AscendC::Reg::MaskMergeMode::MERGING>(aReg, aReg, bReg, pMask);
#else
            Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pMask);
            Move<float, AscendC::Reg::MaskMergeMode::MERGING>(aReg, cReg, pMask);
#endif
            Reduce<AscendC::Reg::ReduceType::SUM>(bReg, aReg, pFull);
            AscendC::Reg::StoreUnAlign((__ubuf__ float*&)dst, bReg, UReg, 1);
        }
        for (uint16_t j = 0; j < unFoldLoopTimes; ++j) {
            AscendC::Reg::RegTensor<float> aReg, bReg;
            AscendC::Reg::AddrReg arunFoldSrc2d = AscendC::Reg::CreateAddrReg<float>(i, outerLoopStride, j,
                                                                                     innerLoopStride);
            LoadAlign(aReg, (__ubuf__ float*)unFoldSrc, arunFoldSrc2d);
            Exp(aReg, aReg, pFull);
            Reduce<AscendC::Reg::ReduceType::SUM>(bReg, aReg, pFull);
            AscendC::Reg::StoreUnAlign((__ubuf__ float*&)dst, bReg, UReg, 1);
        }
        AscendC::Reg::StoreUnAlignPost((__ubuf__ float*&)dst, UReg, 0);
    }
}

// ---------------------------------------------------------------------------
// ArRecompute：CalculateMax / CalculateOut / MainBlockCastSubExp / FoldBlockCastSubExp / UpdateCache
// ---------------------------------------------------------------------------

// 类内 static constexpr xToFp32_ 等价展开为 !IsSameType<Tx, float>::value，
// 块内 CeilDivision 为 __aicore__ 宿主函数，展开为等价算术
template <typename Tx>
__simd_vf__ inline void ArRecomputeCalculateMaxVF(__ubuf__ float* xMaxPtr, __ubuf__ Tx* xPtr, uint32_t ubFactor)
{
    AscendC::Reg::RegTensor<float> vreg1, vreg2, maxReg;
    AscendC::Reg::RegTensor<Tx> vreg3;
    AscendC::Reg::MaskReg maskTail, maskOne, maskFull;

    uint32_t constOne = 1;
    maskFull = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    maskOne = AscendC::Reg::UpdateMask<float>(constOne); // 用于读写1个元素

    uint16_t repeatTimes = (ubFactor + VL_FP32 - 1) / VL_FP32; // CeilDivision(ubFactor, VL_FP32) 等价展开
    uint16_t repeatTimesTmp = repeatTimes - 1;

    // 尾块处理
    uint32_t tail = static_cast<uint32_t>(ubFactor - VL_FP32 * (repeatTimes - 1));
    maskTail = AscendC::Reg::UpdateMask<float>(tail);
    uint16_t j = repeatTimes - 1;
    auto xAddr = xPtr + j * VL_FP32;

    AscendC::Reg::Duplicate(maxReg, CONST_FP32_MIN);

    if constexpr (!IsSameType<Tx, float>::value) {
        AscendC::Reg::LoadAlign<Tx, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(vreg3, xAddr);
        AscendC::Reg::Cast<float, Tx, castTraitFp16ToFp32>(vreg1, vreg3, maskTail);
    } else {
        AscendC::Reg::LoadAlign(vreg1, xAddr);
    }
    AscendC::Reg::Max(vreg1, maxReg, vreg1, maskTail);
    AscendC::Reg::Move<float, AscendC::Reg::MaskMergeMode::MERGING>(maxReg, vreg1, maskTail);

    // 整块处理
    for (uint16_t j = 0; j < repeatTimesTmp; j++) {
        auto xAddr = xPtr + j * VL_FP32;
        if constexpr (!IsSameType<Tx, float>::value) {
            AscendC::Reg::LoadAlign<Tx, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(vreg3, xAddr);
            AscendC::Reg::Cast<float, Tx, castTraitFp16ToFp32>(vreg1, vreg3, maskFull);
        } else {
            AscendC::Reg::LoadAlign(vreg1, xAddr);
        }
        AscendC::Reg::Max(maxReg, maxReg, vreg1, maskFull);
    }
    AscendC::Reg::LoadAlign(vreg2, xMaxPtr);

    AscendC::Reg::Reduce<AscendC::Reg::ReduceType::MAX>(maxReg, maxReg, maskFull);
    AscendC::Reg::Max(maxReg, maxReg, vreg2, maskOne);
    AscendC::Reg::StoreAlign(xMaxPtr, maxReg, maskOne);
}

// 类内 static constexpr xToFp32_/yToFp32_ 等价展开为 IsSameType 判断，
// 块内 CeilDivision 为 __aicore__ 宿主函数，展开为等价算术
template <typename Tx, typename Ty>
__simd_vf__ inline void ArRecomputeCalculateOutVF(__ubuf__ Ty* yPtr, __ubuf__ Tx* xPtr, __ubuf__ float* xMaxPtr,
                                                  __ubuf__ float* xSumPtr, uint32_t ubFactor)
{
    AscendC::Reg::RegTensor<Tx> vreg0;
    AscendC::Reg::RegTensor<float> sumReg, lnReg, maxReg, vreg1, vreg2, vreg3;
    AscendC::Reg::RegTensor<Ty> vreg4;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::MaskReg maskAll = Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();

    uint32_t width = ubFactor;
    uint16_t repeatTimes = (ubFactor + VL_FP32 - 1) / VL_FP32; // CeilDivision(ubFactor, VL_FP32) 等价展开

    AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(maxReg, xMaxPtr);
    AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(sumReg, xSumPtr);
    AscendC::Reg::Ln(lnReg, sumReg, maskAll);

    for (uint16_t j = 0; j < repeatTimes; j++) {
        mask = AscendC::Reg::UpdateMask<float>(width);
        auto xAddr = xPtr + j * VL_FP32;
        auto yAddr = yPtr + j * VL_FP32;

        if constexpr (!IsSameType<Tx, float>::value) {
            AscendC::Reg::LoadAlign<Tx, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(vreg0, xAddr);
            AscendC::Reg::Cast<float, Tx, castTraitFp16ToFp32>(vreg1, vreg0, mask);
        } else {
            AscendC::Reg::LoadAlign(vreg1, xAddr);
        }

        AscendC::Reg::Sub(vreg2, vreg1, maxReg, mask);
        AscendC::Reg::Sub(vreg3, vreg2, lnReg, mask);

        if constexpr (IsSameType<Ty, float>::value) {
            AscendC::Reg::StoreAlign(yAddr, vreg3, mask);
        } else {
            AscendC::Reg::Cast<Ty, float, castTraitFp32ToFp16>(vreg4, vreg3, mask);
            AscendC::Reg::StoreAlign<Ty, AscendC::Reg::StoreDist::DIST_PACK_B32>(yAddr, vreg4, mask);
        }
    }
}

// 类内 static constexpr xToFp32_ 等价展开为 !IsSameType<Tx, float>::value，
// 块内 CeilDivision 为 __aicore__ 宿主函数，展开为等价算术
template <typename Tx>
__simd_vf__ inline void ArRecomputeMainBlockCastSubExpVF(__ubuf__ float* xFp32Ptr, __ubuf__ Tx* xPtr,
                                                         __ubuf__ float* xMaxPtr, uint32_t ubFactor)
{
    AscendC::Reg::RegTensor<Tx> vreg0;
    AscendC::Reg::RegTensor<float> vreg1, vreg2, vreg3, maxReg;
    AscendC::Reg::MaskReg mask;

    uint32_t width = ubFactor;
    uint16_t repeatTimes = (ubFactor + VL_FP32 - 1) / VL_FP32; // CeilDivision(ubFactor, VL_FP32) 等价展开

    AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(maxReg, xMaxPtr);
    for (uint16_t j = 0; j < repeatTimes; j++) {
        mask = AscendC::Reg::UpdateMask<float>(width);
        auto xAddr = xPtr + j * VL_FP32;
        auto xFp32Addr = xFp32Ptr + j * VL_FP32;

        if constexpr (!IsSameType<Tx, float>::value) {
            AscendC::Reg::LoadAlign<Tx, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(vreg0, xAddr);
            AscendC::Reg::Cast<float, Tx, castTraitFp16ToFp32>(vreg1, vreg0, mask);
        } else {
            AscendC::Reg::LoadAlign(vreg1, xAddr);
        }

        AscendC::Reg::Sub(vreg2, vreg1, maxReg, mask);
        AscendC::Reg::Exp(vreg3, vreg2, mask);

        AscendC::Reg::StoreAlign(xFp32Addr, vreg3, mask);
    }
}

// 类内 static constexpr xToFp32_ 等价展开为 !IsSameType<Tx, float>::value，
// 块内 CeilDivision 为 __aicore__ 宿主函数，展开为等价算术
template <typename Tx>
__simd_vf__ inline void ArRecomputeFoldBlockCastSubExpVF(__ubuf__ float* dstPtr, __ubuf__ Tx* xPtr,
                                                         __ubuf__ float* xMaxPtr, uint32_t ubFactor)
{
    AscendC::Reg::RegTensor<Tx> vreg0;
    AscendC::Reg::RegTensor<float> vreg1, vreg2, vreg3, maxReg, dstReg;
    AscendC::Reg::MaskReg mask;

    uint32_t width = ubFactor;
    uint16_t repeatTimes = (ubFactor + VL_FP32 - 1) / VL_FP32; // CeilDivision(ubFactor, VL_FP32) 等价展开

    AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(maxReg, xMaxPtr);
    for (uint16_t j = 0; j < repeatTimes; j++) {
        mask = AscendC::Reg::UpdateMask<float>(width);
        auto xAddr = xPtr + j * VL_FP32;
        auto dstAddr = dstPtr + j * VL_FP32;

        if constexpr (!IsSameType<Tx, float>::value) {
            AscendC::Reg::LoadAlign<Tx, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(vreg0, xAddr);
            AscendC::Reg::Cast<float, Tx, castTraitFp16ToFp32>(vreg1, vreg0, mask);
        } else {
            AscendC::Reg::LoadAlign(vreg1, xAddr);
        }

        AscendC::Reg::Sub(vreg2, vreg1, maxReg, mask);
        AscendC::Reg::Exp(vreg3, vreg2, mask);

        AscendC::Reg::LoadAlign(dstReg, dstAddr);
        AscendC::Reg::Add(dstReg, dstReg, vreg3, mask);

        AscendC::Reg::StoreAlign(dstAddr, dstReg, mask);
    }
}

__simd_vf__ inline void ArRecomputeUpdateCacheVF(__ubuf__ float* dst, __ubuf__ float* cache, __ubuf__ float* src,
                                                 uint16_t outerLoopTimes, uint16_t innerLoopTimes,
                                                 uint32_t outerLoopStride, uint32_t innerLoopStride, int64_t count)
{
    uint32_t sreg = static_cast<uint32_t>(count);
    AscendC::Reg::RegTensor<float> aReg, bReg;
    AscendC::Reg::MaskReg pMask;
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        pMask = AscendC::Reg::UpdateMask<float>(sreg);
        // src/cache 一维 i 步进(共用); dst 二维 i/j 步进
        AscendC::Reg::AddrReg arsrc = AscendC::Reg::CreateAddrReg<float>(i, outerLoopStride);
        LoadAlign(aReg, (__ubuf__ float*)src, arsrc);
        for (uint16_t j = 0; j < innerLoopTimes; ++j) {
            AscendC::Reg::AddrReg ardst = AscendC::Reg::CreateAddrReg<float>(i, outerLoopStride, j, innerLoopStride);
            AscendC::Reg::LoadAlign(bReg, (__ubuf__ float*)dst, ardst);
            AscendC::Reg::Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
        }
        AscendC::Reg::StoreAlign((__ubuf__ float*)cache, aReg, arsrc, pMask);
    }
}

// ---------------------------------------------------------------------------
// ARA FullLoad：VFShiftVector / SumRLessThan2/4/8 / SumRMoreThan8 / VFCalculateOutput
// ---------------------------------------------------------------------------

// 块外宿主局部 tileA0Len（源自类成员 tilingData_->tileA0Len）经参数传入
template <typename T1>
__simd_vf__ inline void AraShiftVectorVF(__ubuf__ float* xTmpLocal, __ubuf__ T1* xLocal, uint16_t curTileRLen,
                                         uint16_t curTileA0Len, uint16_t loopA0Num, uint32_t tileA0Len)
{
    RegTensor<float> x;
    RegTensor<float> maxReg;

    MaskReg pregMask;
    uint32_t sreg = curTileA0Len;

    for (uint16_t k = 0; k < loopA0Num; k++) {
        pregMask = UpdateMask<float>(sreg);
        // get max
        Duplicate(maxReg, static_cast<float>(-INFINITY), pregMask);
        for (uint16_t i = 0; i < curTileRLen; i++) {
            uint32_t xOffset = i * tileA0Len + k * VL_FP32;
            // load x
            LoadTensorForDtypeT1(xLocal, x, pregMask, xOffset);
            Max(maxReg, maxReg, x, pregMask);
        }
        // shift vector
        for (uint16_t i = 0; i < curTileRLen; i++) {
            uint32_t xOffset1 = i * tileA0Len + k * VL_FP32;
            LoadTensorForDtypeT1(xLocal, x, pregMask, xOffset1);
            Sub(x, x, maxReg, pregMask);
            StoreAlign(((__ubuf__ float*)xTmpLocal) + xOffset1, x, pregMask);
        }
    }
}

// log_softmax 需先对每个加载值做 Exp 再累加（softmax_v2 直接累加）
__simd_vf__ inline void AraSumRLessThan2VF(__ubuf__ float* xTmpLocal, __ubuf__ float* xReduceLocal,
                                           uint32_t curTileA0Len, uint32_t rStride, uint16_t rLoopCount,
                                           uint16_t aLoopCount)
{
    RegTensor<float> xld;
    RegTensor<float> sum;
    MaskReg pregLoop;
    uint32_t sreg0 = curTileA0Len;
    for (uint16_t k = 0; k < aLoopCount; k++) {
        pregLoop = UpdateMask<float>(sreg0);
        Duplicate(sum, 0.0, pregLoop);
        // xReduce 一维 k 步进(外层一次建址)
        Reg::AddrReg xReduceRegAddr = Reg::CreateAddrReg<float>(k, VL_FP32);
        for (uint16_t i = 0; i < rLoopCount; i++) {
            // xTmp 二维: 外层 k 按 VL_FP32, 内层 i 按 rStride; 内层循环体内建址
            Reg::AddrReg xTmpRegAddr = Reg::CreateAddrReg<float>(k, VL_FP32, i, rStride);
            LoadAlign(xld, (__ubuf__ float*)xTmpLocal, xTmpRegAddr);
            Exp(xld, xld, pregLoop);
            Add(sum, sum, xld, pregLoop);
        }
        StoreAlign((__ubuf__ float*)xReduceLocal, sum, xReduceRegAddr, pregLoop);
    }
}

// padding 值为 -INFINITY（exp 后归零，与 softmax_v2 的 0.0 padding 不同）
__simd_vf__ inline void AraSumRLessThan4VF(__ubuf__ float* xTmpLocal, __ubuf__ float* xReduceLocal,
                                           uint32_t curTileA0Len, uint16_t aLoopCount, uint32_t validNumInXUb,
                                           uint32_t aLength, uint32_t remainderTailOffset0,
                                           uint32_t remainderTailOffset1)
{
    RegTensor<float> x1;
    RegTensor<float> nextRow;
    RegTensor<float> rem;
    RegTensor<float> remNextRow;

    MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> nInf;
    Duplicate(nInf, static_cast<float>(-INFINITY), pregMain);

    MaskReg pregLoop;
    uint32_t sreg0 = curTileA0Len;
    for (uint16_t k = 0; k < aLoopCount; k++) {
        pregLoop = UpdateMask<float>(sreg0);
        uint32_t aLoopOffset = k * VL_FP32;
        StoreAlign(((__ubuf__ float*)xTmpLocal + validNumInXUb + aLoopOffset), nInf, pregLoop);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        TwoRowAddExpWithTail(x1, xTmpLocal, pregLoop, aLoopOffset, remainderTailOffset0 + aLoopOffset,
                             aLength + aLoopOffset, remainderTailOffset1 + aLoopOffset, rem, nextRow, remNextRow);
        StoreAlign(((__ubuf__ float*)xReduceLocal + aLoopOffset), x1, pregLoop);
    }
}

__simd_vf__ inline void AraSumRLessThan8VF(__ubuf__ float* xTmpLocal, __ubuf__ float* xReduceLocal,
                                           uint32_t curTileA0Len, uint16_t aLoopCount, uint32_t validNumInXUb,
                                           uint32_t aLength, uint32_t remainderTailOffset0,
                                           uint32_t remainderTailOffset1, uint32_t remainderTailOffset2,
                                           uint32_t remainderTailOffset3)
{
    RegTensor<float> x1;
    RegTensor<float> x2;
    RegTensor<float> nextRow;
    RegTensor<float> rem;
    RegTensor<float> remNextRow;

    MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> nInf;
    Duplicate(nInf, static_cast<float>(-INFINITY), pregMain);

    MaskReg pregLoop;
    uint32_t sreg0 = curTileA0Len;
    for (uint16_t k = 0; k < aLoopCount; k++) {
        pregLoop = UpdateMask<float>(sreg0);
        uint32_t aLoopOffset = k * VL_FP32;
        StoreAlign(((__ubuf__ float*)xTmpLocal + validNumInXUb + aLoopOffset), nInf, pregLoop);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        TwoRowAddExpWithTail(x1, xTmpLocal, pregLoop, aLoopOffset, remainderTailOffset0 + aLoopOffset,
                             aLength + aLoopOffset, remainderTailOffset1 + aLoopOffset, rem, nextRow, remNextRow);
        TwoRowAddExpWithTail(x2, xTmpLocal, pregLoop, ROW_TWO_OFFSET * aLength + aLoopOffset,
                             remainderTailOffset2 + aLoopOffset, ROW_THREE_OFFSET * aLength + aLoopOffset,
                             remainderTailOffset3 + aLoopOffset, rem, nextRow, remNextRow);
        Add(x1, x1, x2, pregLoop);
        StoreAlign(((__ubuf__ float*)xReduceLocal + aLoopOffset), x1, pregLoop);
    }
}

// 块外宿主局部（源自类成员 tilingData_*）经参数传入
__simd_vf__ inline void AraSumRMoreThan8VF(
    __ubuf__ float* xInUb, __ubuf__ float* yInUb, __ubuf__ float* xReduceLocal, uint32_t curTileA0Len,
    uint16_t aLoopCount, uint16_t remainderLoopCount, uint16_t remainderLoopCountTmp, uint16_t quotientLoopCount,
    uint32_t remainderOffset, uint32_t baseLineOffset, uint32_t aLength, uint16_t binaryAddKLoop,
    uint16_t binaryAddInnerLoop, uint16_t binaryAddLastLoop, uint32_t validNumInXUb, uint32_t quotientTailOffset,
    uint32_t remainderTailOffset0, uint32_t remainderTailOffset1, uint32_t remainderTailOffset2,
    uint32_t remainderTailOffset3, uint32_t remainderTailOffset4, uint32_t remainderTailOffset5,
    uint32_t remainderTailOffset6, uint32_t remainderTailOffset7)
{
    RegTensor<float> x1;
    RegTensor<float> x2;
    RegTensor<float> x3;
    RegTensor<float> x4;

    RegTensor<float> nextRow;
    RegTensor<float> rem;
    RegTensor<float> remNextRow;

    MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> nInf;
    Duplicate(nInf, static_cast<float>(-INFINITY), pregMain);

    MaskReg pregLoop;
    uint32_t sreg0 = curTileA0Len;
    for (uint16_t k = 0; k < aLoopCount; k++) {
        pregLoop = UpdateMask<float>(sreg0);
        uint32_t aLoopOffset = k * VL_FP32;
        StoreAlign(((__ubuf__ float*)xInUb + validNumInXUb + aLoopOffset), nInf, pregLoop);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        // 前半部分与后半部分中，都为8行的部分
        for (uint16_t i = 0; i < remainderLoopCountTmp; i++) {
            uint32_t quotOffset = i * baseLineOffset + aLoopOffset;
            uint32_t remOffset = i * baseLineOffset + remainderOffset + aLoopOffset;
            TwoRowAddExpWithTail(x1, xInUb, pregLoop, quotOffset, remOffset, quotOffset + aLength, remOffset + aLength,
                                 rem, nextRow, remNextRow);
            TwoRowAddExpWithTail(x2, xInUb, pregLoop, quotOffset + ROW_TWO_OFFSET * aLength,
                                 remOffset + ROW_TWO_OFFSET * aLength, quotOffset + ROW_THREE_OFFSET * aLength,
                                 remOffset + ROW_THREE_OFFSET * aLength, rem, nextRow, remNextRow);
            Add(x1, x1, x2, pregLoop);
            TwoRowAddExpWithTail(x3, xInUb, pregLoop, quotOffset + ROW_FOUR_OFFSET * aLength,
                                 remOffset + ROW_FOUR_OFFSET * aLength, quotOffset + ROW_FIVE_OFFSET * aLength,
                                 remOffset + ROW_FIVE_OFFSET * aLength, rem, nextRow, remNextRow);
            TwoRowAddExpWithTail(x4, xInUb, pregLoop, quotOffset + ROW_SIX_OFFSET * aLength,
                                 remOffset + ROW_SIX_OFFSET * aLength, quotOffset + ROW_SEVEN_OFFSET * aLength,
                                 remOffset + ROW_SEVEN_OFFSET * aLength, rem, nextRow, remNextRow);
            Add(x3, x3, x4, pregLoop);
            Add(x1, x1, x3, pregLoop);
            StoreAlign((__ubuf__ float*)yInUb + static_cast<uint32_t>(i * aLength + aLoopOffset), x1, pregLoop);
        }
        // 前半部分为8行，后半部分可能不足8行
        {
            TwoRowAddExpWithTail(x1, xInUb, pregLoop, quotientTailOffset + aLoopOffset,
                                 remainderTailOffset0 + aLoopOffset, quotientTailOffset + aLength + aLoopOffset,
                                 remainderTailOffset1 + aLoopOffset, rem, nextRow, remNextRow);
            TwoRowAddExpWithTail(x2, xInUb, pregLoop, quotientTailOffset + ROW_TWO_OFFSET * aLength + aLoopOffset,
                                 remainderTailOffset2 + aLoopOffset,
                                 quotientTailOffset + ROW_THREE_OFFSET * aLength + aLoopOffset,
                                 remainderTailOffset3 + aLoopOffset, rem, nextRow, remNextRow);
            Add(x1, x1, x2, pregLoop);
            TwoRowAddExpWithTail(x3, xInUb, pregLoop, quotientTailOffset + ROW_FOUR_OFFSET * aLength + aLoopOffset,
                                 remainderTailOffset4 + aLoopOffset,
                                 quotientTailOffset + ROW_FIVE_OFFSET * aLength + aLoopOffset,
                                 remainderTailOffset5 + aLoopOffset, rem, nextRow, remNextRow);
            TwoRowAddExpWithTail(x4, xInUb, pregLoop, quotientTailOffset + ROW_SIX_OFFSET * aLength + aLoopOffset,
                                 remainderTailOffset6 + aLoopOffset,
                                 quotientTailOffset + ROW_SEVEN_OFFSET * aLength + aLoopOffset,
                                 remainderTailOffset7 + aLoopOffset, rem, nextRow, remNextRow);
            Add(x3, x3, x4, pregLoop);
            Add(x1, x1, x3, pregLoop);
            StoreAlign(((__ubuf__ float*)yInUb + (remainderLoopCount - 1) * aLength + aLoopOffset), x1, pregLoop);
        }
        // 剩余的前半部分，一次for循环，处理8行
        for (uint16_t i = 0; i < quotientLoopCount; i++) {
            uint32_t baseOffset = (remainderLoopCount + i) * baseLineOffset + aLoopOffset;
            TwoRowAdd(x1, xInUb, pregLoop, baseOffset, baseOffset + aLength, nextRow);
            TwoRowAdd(x2, xInUb, pregLoop, baseOffset + ROW_TWO_OFFSET * aLength,
                      baseOffset + ROW_THREE_OFFSET * aLength, nextRow);
            Add(x1, x1, x2, pregLoop);
            TwoRowAdd(x3, xInUb, pregLoop, baseOffset + ROW_FOUR_OFFSET * aLength,
                      baseOffset + ROW_FIVE_OFFSET * aLength, nextRow);
            TwoRowAdd(x4, xInUb, pregLoop, baseOffset + ROW_SIX_OFFSET * aLength,
                      baseOffset + ROW_SEVEN_OFFSET * aLength, nextRow);
            Add(x3, x3, x4, pregLoop);
            Add(x1, x1, x3, pregLoop);
            StoreAlign(((__ubuf__ float*)yInUb + (remainderLoopCount + i) * aLength + aLoopOffset), x1, pregLoop);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        BinaryAddVF((__ubuf__ float*)yInUb, aLength, aLoopOffset, binaryAddKLoop, binaryAddInnerLoop, binaryAddLastLoop,
                    pregLoop, x1, x2, x3, x4);
        LoadAlign(x1, ((__ubuf__ float*)yInUb + aLoopOffset));
        StoreAlign(((__ubuf__ float*)xReduceLocal + aLoopOffset), x1, pregLoop);
    }
}

// 块外宿主局部 tileA0Len（源自类成员 tilingData_->tileA0Len）经参数传入
template <typename T2>
__simd_vf__ inline void AraCalculateOutputVF(__ubuf__ float* yLocal, __ubuf__ float* xTmpLocal,
                                             __ubuf__ float* xReduceLocal, uint16_t curTileRLen, uint16_t curTileA0Len,
                                             uint16_t loopA0Num, uint32_t tileA0Len)
{
    RegTensor<float> xReg;
    RegTensor<float> yReg;
    RegTensor<float> sumReg;

    MaskReg pregMask;
    uint32_t sreg = curTileA0Len;

    for (uint16_t k = 0; k < loopA0Num; k++) {
        pregMask = UpdateMask<float>(sreg);
        Reg::AddrReg arxReduceLocalBrc = Reg::CreateAddrReg<float>(k, VL_FP32);
        LoadAlign<float, LoadDist::DIST_NORM>(sumReg, (__ubuf__ float*)xReduceLocal, arxReduceLocalBrc);
        Log(sumReg, sumReg, pregMask);
        for (uint16_t i = 0; i < curTileRLen; i++) {
            uint32_t xOffset = i * tileA0Len + k * VL_FP32;

            LoadAlign<float, LoadDist::DIST_NORM>(xReg, (__ubuf__ float*)xTmpLocal + xOffset);
            Sub(yReg, xReg, sumReg, pregMask);

            // copy out
            if constexpr (IsSameType<T2, float>::value) {
                StoreAlign(((__ubuf__ float*)yLocal) + xOffset, yReg, pregMask);
            } else { // fp16、bf16
                RegTensor<T2> xFp16;
                Cast<T2, float, castTraitFp32ToFp16>(xFp16, yReg, pregMask);
                StoreAlign<T2, StoreDist::DIST_PACK_B32>(((__ubuf__ T2*)yLocal) + xOffset, xFp16, pregMask);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// ARA Recompute：CalcReduceMax（初始化/累加）/ ProcessMainBlock / ProcessFoldBlock / CalcOutput
// ---------------------------------------------------------------------------

__simd_vf__ inline void AraRecomputeReduceMaxInitVF(__ubuf__ float* xMaxLocal, uint32_t curTileA0Len,
                                                    uint16_t loopA0Num)
{
    RegTensor<float> maxReg;
    MaskReg pregMask;
    uint32_t sreg = curTileA0Len;
    for (uint16_t k = 0; k < loopA0Num; k++) {
        pregMask = UpdateMask<float>(sreg);
        Duplicate(maxReg, static_cast<float>(-INFINITY), pregMask);
        // max 每列一个, 一维地址寄存器按 VL_FP32 步进
        Reg::AddrReg maxRegAddr = Reg::CreateAddrReg<float>(k, VL_FP32);
        StoreAlign(((__ubuf__ float*)xMaxLocal), maxReg, maxRegAddr, pregMask);
    }
}

// 块外宿主局部 tileA0Len（源自类成员 tilingData_->tileA0Len）经参数传入
template <typename T1>
__simd_vf__ inline void AraRecomputeReduceMaxVF(__ubuf__ float* xMaxLocal, __ubuf__ T1* xLocal, uint32_t curTileA0Len,
                                                uint16_t loopA0Num, uint16_t curTileRLenVl, uint32_t tileA0Len)
{
    RegTensor<float> x;
    RegTensor<float> maxReg;

    MaskReg pregMask;
    uint32_t sreg = curTileA0Len;

    for (uint16_t k = 0; k < loopA0Num; k++) {
        pregMask = UpdateMask<float>(sreg);
        // max 读/写共用一维地址寄存器(k 按 VL_FP32 步进)
        Reg::AddrReg maxRegAddr = Reg::CreateAddrReg<float>(k, VL_FP32);
        // load max
        LoadAlign<float, LoadDist::DIST_NORM>(maxReg, (__ubuf__ float*)xMaxLocal, maxRegAddr);

        for (uint16_t i = 0; i < curTileRLenVl; i++) {
            uint32_t offset = i * tileA0Len + k * VL_FP32;
            // load x
            LoadTensorForDtypeT1(xLocal, x, pregMask, offset);
            Max(maxReg, maxReg, x, pregMask);
        }
        StoreAlign(((__ubuf__ float*)xMaxLocal), maxReg, maxRegAddr, pregMask);
    }
}

// 块外宿主局部 outerLoopSrcStride（源自类成员 tilingData_->tileA0Len）经参数传入
template <typename T1>
__simd_vf__ inline void AraRecomputeMainBlockVF(__ubuf__ float* dst, __ubuf__ T1* src, __ubuf__ float* xMaxLocal,
                                                uint16_t loopA0Num, uint16_t outerLoopTimes,
                                                uint32_t outerLoopSrcStride, int64_t curTileA0Len)
{
    MaskReg pregMask;
    uint32_t sreg = curTileA0Len;

    RegTensor<float> srcReg;
    RegTensor<float> maxReg;
    RegTensor<float> dstReg;

    for (uint16_t j = 0; j < loopA0Num; ++j) {
        pregMask = UpdateMask<float>(sreg);
        Reg::AddrReg arxMaxLocalBrc = Reg::CreateAddrReg<float>(j, VL_FP32);
        LoadAlign<float, LoadDist::DIST_NORM>(maxReg, (__ubuf__ float*)xMaxLocal, arxMaxLocalBrc);
        for (uint16_t i = 0; i < outerLoopTimes; ++i) {
            uint32_t xOffset = i * outerLoopSrcStride + j * VL_FP32;
            LoadTensorForDtypeT1(src, srcReg, pregMask, xOffset);
            Sub(dstReg, srcReg, maxReg, pregMask);
            Exp(dstReg, dstReg, pregMask);
            StoreAlign((__ubuf__ float*)dst + xOffset, dstReg, pregMask);
        }
    }
}

// 块外宿主局部 outerLoopSrcStride（源自类成员 tilingData_->tileA0Len）经参数传入
template <typename T1>
__simd_vf__ inline void AraRecomputeFoldBlockVF(__ubuf__ float* dst, __ubuf__ T1* src, __ubuf__ float* xMaxLocal,
                                                uint16_t loopA0Num, uint16_t outerLoopTimes,
                                                uint32_t outerLoopSrcStride, int64_t curTileA0Len)
{
    MaskReg pregMask;
    uint32_t sreg = curTileA0Len;

    RegTensor<float> srcReg;
    RegTensor<float> maxReg;
    RegTensor<float> dstReg;

    for (uint16_t j = 0; j < loopA0Num; ++j) {
        pregMask = UpdateMask<float>(sreg);
        Reg::AddrReg arxMaxLocalBrc = Reg::CreateAddrReg<float>(j, VL_FP32);
        LoadAlign<float, LoadDist::DIST_NORM>(maxReg, (__ubuf__ float*)xMaxLocal, arxMaxLocalBrc);
        for (uint16_t i = 0; i < outerLoopTimes; ++i) {
            uint32_t xOffset = i * outerLoopSrcStride + j * VL_FP32;
            LoadTensorForDtypeT1(src, srcReg, pregMask, xOffset);
            Sub(dstReg, srcReg, maxReg, pregMask);
            Exp(dstReg, dstReg, pregMask);
            LoadAlign(srcReg, (__ubuf__ float*)dst + xOffset);
            Add(dstReg, dstReg, srcReg, pregMask);
            StoreAlign((__ubuf__ float*)dst + xOffset, dstReg, pregMask);
        }
    }
}

// 块外宿主局部 tileA0Len（源自类成员 tilingData_->tileA0Len）经参数传入
template <typename T1, typename T2>
__simd_vf__ inline void AraRecomputeCalcOutputVF(__ubuf__ T1* xLocal, __ubuf__ T2* yLocal, __ubuf__ float* xMaxLocal,
                                                 __ubuf__ float* xSumLocal, uint32_t curTileA0Len, uint16_t loopA0Num,
                                                 uint16_t curTileRLenVl, uint32_t tileA0Len)
{
    RegTensor<float> xReg;
    RegTensor<float> yReg;
    RegTensor<float> sumReg;
    RegTensor<float> maxReg;

    MaskReg pregMask;
    uint32_t sreg = curTileA0Len;

    for (uint16_t k = 0; k < loopA0Num; k++) {
        pregMask = UpdateMask<float>(sreg);
        Reg::AddrReg arxSumLocalBrc = Reg::CreateAddrReg<float>(k, VL_FP32);
        LoadAlign<float, LoadDist::DIST_NORM>(sumReg, (__ubuf__ float*)xSumLocal, arxSumLocalBrc);
        Reg::AddrReg arxMaxLocalBrc = Reg::CreateAddrReg<float>(k, VL_FP32);
        LoadAlign<float, LoadDist::DIST_NORM>(maxReg, (__ubuf__ float*)xMaxLocal, arxMaxLocalBrc);
        Log(sumReg, sumReg, pregMask);
        for (uint16_t i = 0; i < curTileRLenVl; i++) {
            uint32_t xOffset = i * tileA0Len + k * VL_FP32;
            LoadTensorForDtypeT1(xLocal, xReg, pregMask, xOffset);

            Sub(xReg, xReg, maxReg, pregMask);
            Sub(yReg, xReg, sumReg, pregMask);

            // copy out
            if constexpr (IsSameType<T2, float>::value) {
                StoreAlign(((__ubuf__ float*)yLocal) + xOffset, yReg, pregMask);
            } else { // fp16、bf16
                RegTensor<T2> xFp16;
                Cast<T2, float, castTraitFp32ToFp16>(xFp16, yReg, pregMask);
                StoreAlign<T2, StoreDist::DIST_PACK_B32>(((__ubuf__ T2*)yLocal) + xOffset, xFp16, pregMask);
            }
        }
    }
}

} // namespace LogSoftmaxV2Ops

#endif // ASCENDC_LOG_SOFTMAX_V2_VF_H_
