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
 * \file add_rms_norm_cast_regbase_common.h
 * \brief AddRmsNormCast regbase common.
 */
#ifndef OPS_BUILT_IN_TBE_IMPL_ASCENDC_ADD_RMS_NORM_CAST_REGBASE_COMMON_H
#define OPS_BUILT_IN_TBE_IMPL_ASCENDC_ADD_RMS_NORM_CAST_REGBASE_COMMON_H

#include "kernel_operator.h"
#include "kernel_operator_utils_intf.h"
#include "../inc/platform.h"
#include "../../norm_common/reduce_common_regbase.h"
#include "../../rms_norm/arch35/rms_norm_regbase_common.h"

namespace AddRmsNormCast {
using namespace AscendC;
using namespace AscendC::Reg;
using AscendC::Reg::CreateMask;
using AscendC::Reg::LoadDist;
using AscendC::Reg::LocalMemBar;
using AscendC::Reg::MaskPattern;
using AscendC::Reg::MaskReg;
using AscendC::Reg::MemType;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreDist;
using AscendC::Reg::UpdateMask;
using namespace NormCommon;
using namespace NormCommon::NormCommonRegbase;
using NormCommon::NormCommonRegbase::LoadRegForDtype;
using NormCommon::NormCommonRegbase::StoreRegForDtype;

constexpr uint64_t UB_BLOCK_SIZE = platform::GetUbBlockSize();
constexpr uint64_t BLOCK_SIZE = UB_BLOCK_SIZE;
constexpr uint64_t B32_BLOCK_NUM = UB_BLOCK_SIZE / sizeof(float);
constexpr uint64_t B8_BLOCK_NUM = UB_BLOCK_SIZE / sizeof(int8_t);
constexpr uint64_t ALIGN_32_FACTOR = UB_BLOCK_SIZE;
constexpr uint64_t ALIGN_512_FACTOR = 512;
constexpr uint32_t SUM_COUNT = 2;
constexpr uint32_t DOUBLE_BUFFER_NUM = 2;
constexpr uint32_t CONST_FACTOR_2 = 2;
constexpr int32_t NDDMA_DIM = 5;
constexpr int32_t VL_SIZE = GetVRegSize();
constexpr int32_t V_LENGTH = (VL_SIZE / static_cast<int32_t>(sizeof(float)));
constexpr uint64_t MIGIC_AND_WONDERFUL_BYTES = 128;

template <HardEvent ent>
__aicore__ inline void SimpleNativePipeSync()
{
    event_t event = static_cast<event_t>(GetTPipePtr()->FetchEventID(ent));
    SetFlag<ent>(event);
    WaitFlag<ent>(event);
}

} // namespace AddRmsNormCast

// VF 定义依赖上方声明的常量（V_LENGTH 等）与 using 声明
namespace AddRmsNormCast {
using namespace AscendC;
using namespace AscendC::Reg;
using namespace NormCommon;

// ---------------------------------------------------------------------------
// VF 体（__simd_vf__），由各宿主薄包装经 asc_vf_call 启动
// ---------------------------------------------------------------------------

// y1Local/y2Local = xLocal * rstd * gammaLocal，单行
template <typename U_X, typename U_GAMMA>
__simd_vf__ inline void AddRmsNormCastComputeYVF(__ubuf__ float* xAddr1, __ubuf__ float* xAddr2,
                                                 __ubuf__ U_GAMMA* gammaAddr1, __ubuf__ U_GAMMA* gammaAddr2,
                                                 __ubuf__ float* rstdAddr, __ubuf__ float* y1Addr1,
                                                 __ubuf__ float* y1Addr2, __ubuf__ U_X* y2Addr1, __ubuf__ U_X* y2Addr2,
                                                 uint32_t rstdOffset, uint32_t calCount, uint16_t repeatTimes)
{
    uint32_t sreg = (uint32_t)calCount;
    RegTensor<U_X> yB16Reg1, yB16Reg2;
    RegTensor<float> rstdReg;
    RegTensor<float> xReg1, dst1Reg, gammaFp32Reg1, yReg1;
    RegTensor<float> xReg2, dst2Reg, gammaFp32Reg2, yReg2;
    MaskReg maskReg;
    LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + rstdOffset);
    for (uint16_t i = 0; i < (uint16_t)repeatTimes; i++) {
        uint16_t offset = i * V_LENGTH;
        maskReg = UpdateMask<float>(sreg);
        LoadAlign(xReg1, xAddr1 + offset);
        LoadAlign(xReg2, xAddr2 + offset);
        NormCommon::LoadCastRegVFCallee(gammaFp32Reg1, gammaAddr1, i, maskReg);
        NormCommon::LoadCastRegVFCallee(gammaFp32Reg2, gammaAddr2, i, maskReg);
        Mul(dst1Reg, xReg1, rstdReg, maskReg);
        Mul(dst2Reg, xReg2, rstdReg, maskReg);
        Mul(yReg1, dst1Reg, gammaFp32Reg1, maskReg);
        Mul(yReg2, dst2Reg, gammaFp32Reg2, maskReg);
        StoreAlign(y1Addr1 + offset, yReg1, maskReg);
        StoreAlign(y1Addr2 + offset, yReg2, maskReg);
        Cast<U_X, float, castTraitB322B16>(yB16Reg1, yReg1, maskReg);
        Cast<U_X, float, castTraitB322B16>(yB16Reg2, yReg2, maskReg);
        StoreAlign<U_X, StoreDist::DIST_PACK_B32>(y2Addr1 + offset, yB16Reg1, maskReg);
        StoreAlign<U_X, StoreDist::DIST_PACK_B32>(y2Addr2 + offset, yB16Reg2, maskReg);
    }
}

// y1Local/y2Local = xLocal * rstd * gammaLocal，多行
template <typename U_X, typename U_GAMMA>
__simd_vf__ inline void AddRmsNormCastComputeYMultiVF(__ubuf__ float* xAddr1, __ubuf__ float* xAddr2,
                                                      __ubuf__ U_GAMMA* gammaAddr1, __ubuf__ U_GAMMA* gammaAddr2,
                                                      __ubuf__ float* rstdAddr, __ubuf__ float* y1Addr1,
                                                      __ubuf__ float* y1Addr2, __ubuf__ U_X* y2Addr1,
                                                      __ubuf__ U_X* y2Addr2, uint32_t rstdOffset, uint32_t calCount,
                                                      uint16_t repeatTimes, uint64_t count, uint64_t curRows)
{
    for (uint16_t row = 0; row < (uint16_t)curRows; row++) {
        uint32_t sreg = calCount;
        RegTensor<U_X> yB16Reg1, yB16Reg2;
        RegTensor<float> rstdReg;
        RegTensor<float> xReg1, dst1Reg, gammaFp32Reg1, yReg1;
        RegTensor<float> xReg2, dst2Reg, gammaFp32Reg2, yReg2;
        MaskReg pregMask;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + rstdOffset);
        for (uint16_t i = 0; i < (uint16_t)repeatTimes; i++) {
            uint16_t offset = i * V_LENGTH;
            pregMask = UpdateMask<float>(sreg);
            LoadAlign(xReg1, xAddr1 + offset);
            LoadAlign(xReg2, xAddr2 + offset);
            NormCommon::LoadCastRegVFCallee(gammaFp32Reg1, gammaAddr1, i, pregMask);
            NormCommon::LoadCastRegVFCallee(gammaFp32Reg2, gammaAddr2, i, pregMask);
            Mul(dst1Reg, xReg1, rstdReg, pregMask);
            Mul(dst2Reg, xReg2, rstdReg, pregMask);
            Mul(yReg1, dst1Reg, gammaFp32Reg1, pregMask);
            Mul(yReg2, dst2Reg, gammaFp32Reg2, pregMask);
            StoreAlign(y1Addr1 + offset, yReg1, pregMask);
            StoreAlign(y1Addr2 + offset, yReg2, pregMask);
            Cast<U_X, float, castTraitB322B16>(yB16Reg1, yReg1, pregMask);
            Cast<U_X, float, castTraitB322B16>(yB16Reg2, yReg2, pregMask);
            StoreAlign<U_X, StoreDist::DIST_PACK_B32>(y2Addr1 + offset, yB16Reg1, pregMask);
            StoreAlign<U_X, StoreDist::DIST_PACK_B32>(y2Addr2 + offset, yB16Reg2, pregMask);
        }
        rstdOffset++;
        xAddr1 += count;
        xAddr2 += count;
        y1Addr1 += count;
        y1Addr2 += count;
        y2Addr1 += count;
        y2Addr2 += count;
    }
}

// xOut = x1 + x2 并保存 FP32（vlFp32 为 VL_FP32，由宿主取值传参）
template <typename T>
__simd_vf__ inline void AddRmsNormCastXAddVF(__ubuf__ T* x1InUb, __ubuf__ T* x2InUb, __ubuf__ T* xOutInUb,
                                             __ubuf__ float* xFp32Tmp, uint16_t loopCount, uint32_t tileLen,
                                             uint32_t vlFp32)
{
    RegTensor<float> x1;
    RegTensor<float> x2;
    RegTensor<float> xSum;
    MaskReg pregLoop;
    for (uint16_t i = 0; i < loopCount; ++i) {
        uint32_t offset = i * vlFp32;
        pregLoop = UpdateMask<float>(tileLen);
        NormCommon::LoadRegForDtypeCallee<T>(x1InUb, x1, pregLoop, offset);
        NormCommon::LoadRegForDtypeCallee<T>(x2InUb, x2, pregLoop, offset);
        Add(xSum, x1, x2, pregLoop);
        NormCommon::StoreRegForDtypeCallee<T>(xOutInUb, xSum, pregLoop, offset);
        StoreAlign<float, StoreDist::DIST_NORM_B32>(xFp32Tmp + offset, xSum, pregLoop);
    }
}

// y1/y2 = xFp32 * rstd * gamma（vlFp32 / numOne / numTwo 为 VL_FP32 与 NUM_ONE/NUM_TWO，由宿主取值传参）
template <typename T>
__simd_vf__ inline void AddRmsNormCastY1Y2VF(__ubuf__ float* xFp32Tmp, __ubuf__ T* gammaInUb, __ubuf__ float* y1InUb,
                                             __ubuf__ T* y2InUb, __ubuf__ float* rstdInUb, uint16_t loopRowsFold,
                                             uint16_t loopRowsHasLast, uint16_t loopCols, uint32_t reduceNum,
                                             uint32_t numColAlign, uint32_t vlFp32, uint32_t numOne, uint32_t numTwo)
{
    RegTensor<float> x1Reg;
    RegTensor<float> x2Reg;
    RegTensor<float> rstd1Reg;
    RegTensor<float> rstd2Reg;
    RegTensor<float> gammaReg;
    RegTensor<float> mul1Reg;
    RegTensor<float> mul2Reg;
    RegTensor<float> mul1UnrollReg;
    RegTensor<float> mul2UnrollReg;

    for (uint16_t i = 0; i < loopRowsFold; ++i) {
        uint32_t sregCount = reduceNum;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rstd1Reg, rstdInUb + numTwo * i);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rstd2Reg, rstdInUb + (numTwo * i + numOne));
        for (uint16_t r = 0; r < loopCols; ++r) {
            uint32_t offset1 = (numTwo * i) * numColAlign + r * vlFp32;
            uint32_t offset2 = (numTwo * i + numOne) * numColAlign + r * vlFp32;
            MaskReg regCurLoop = UpdateMask<float>(sregCount);
            NormCommon::LoadRegForDtypeCallee<float>(xFp32Tmp, x1Reg, regCurLoop, offset1);
            NormCommon::LoadRegForDtypeCallee<float>(xFp32Tmp, x2Reg, regCurLoop, offset2);
            Mul(mul1Reg, x1Reg, rstd1Reg, regCurLoop);
            Mul(mul1UnrollReg, x2Reg, rstd2Reg, regCurLoop);
            NormCommon::LoadRegForDtypeCallee<T>(gammaInUb, gammaReg, regCurLoop, static_cast<uint32_t>(r * vlFp32));
            Mul(mul2Reg, mul1Reg, gammaReg, regCurLoop);
            Mul(mul2UnrollReg, mul1UnrollReg, gammaReg, regCurLoop);
            NormCommon::StoreRegForDtypeCallee<float>(y1InUb, mul2Reg, regCurLoop, offset1);
            NormCommon::StoreRegForDtypeCallee<float>(y1InUb, mul2UnrollReg, regCurLoop, offset2);
            NormCommon::StoreRegForDtypeCallee<T>(y2InUb, mul2Reg, regCurLoop, offset1);
            NormCommon::StoreRegForDtypeCallee<T>(y2InUb, mul2UnrollReg, regCurLoop, offset2);
        }
    }
    for (uint16_t i = 0; i < loopRowsHasLast; ++i) {
        uint32_t sregCount = reduceNum;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rstd1Reg, rstdInUb + numTwo * loopRowsFold);
        for (uint16_t r = 0; r < loopCols; ++r) {
            uint32_t offset = (numTwo * loopRowsFold) * numColAlign + r * vlFp32;
            MaskReg regCurLoop = UpdateMask<float>(sregCount);
            NormCommon::LoadRegForDtypeCallee<float>(xFp32Tmp, x1Reg, regCurLoop, offset);
            Mul(mul1Reg, x1Reg, rstd1Reg, regCurLoop);
            NormCommon::LoadRegForDtypeCallee<T>(gammaInUb, gammaReg, regCurLoop, static_cast<uint32_t>(r * vlFp32));
            Mul(mul2Reg, mul1Reg, gammaReg, regCurLoop);
            NormCommon::StoreRegForDtypeCallee<float>(y1InUb, mul2Reg, regCurLoop, offset);
            NormCommon::StoreRegForDtypeCallee<T>(y2InUb, mul2Reg, regCurLoop, offset);
        }
    }
}

} // namespace AddRmsNormCast
namespace AddRmsNormCast {

/*!
 * @brief yLocal = xLocal * rstd * gammaLocal
 *
 * @param y1Local output y1Local
 * @param y2Local output y2Local
 * @param xLocal input xLocal
 * @param gammaLocal input gammaLocal
 * @param rstdLocal input rstdLocal
 * @param rstdOffset elem offset of rstdLocal
 * @param count vector commpute length
 * @return void
 */
template <typename U_X, typename U_GAMMA>
__aicore__ inline void ComputeY(LocalTensor<float>& y1Local, LocalTensor<U_X>& y2Local, LocalTensor<float>& xLocal,
                                LocalTensor<U_GAMMA>& gammaLocal, LocalTensor<float>& rstdLocal, uint32_t rstdOffset,
                                uint64_t count)
{
    uint32_t calCount = (uint32_t)(count / 2); // Unroll
    uint16_t repeatTimes = CeilDivision(calCount, V_LENGTH);

    __ubuf__ float* xAddr1 = (__ubuf__ float*)xLocal.GetPhyAddr();
    __ubuf__ float* xAddr2 = (__ubuf__ float*)xLocal.GetPhyAddr() + calCount;
    __ubuf__ U_GAMMA* gammaAddr1 = (__ubuf__ U_GAMMA*)gammaLocal.GetPhyAddr();
    __ubuf__ U_GAMMA* gammaAddr2 = (__ubuf__ U_GAMMA*)gammaLocal.GetPhyAddr() + calCount;
    __ubuf__ float* rstdAddr = (__ubuf__ float*)rstdLocal.GetPhyAddr();
    __ubuf__ float* y1Addr1 = (__ubuf__ float*)y1Local.GetPhyAddr();
    __ubuf__ float* y1Addr2 = (__ubuf__ float*)y1Local.GetPhyAddr() + calCount;
    __ubuf__ U_X* y2Addr1 = (__ubuf__ U_X*)y2Local.GetPhyAddr();
    __ubuf__ U_X* y2Addr2 = (__ubuf__ U_X*)y2Local.GetPhyAddr() + calCount;

    asc_vf_call<AddRmsNormCastComputeYVF<U_X, U_GAMMA>>(xAddr1, xAddr2, gammaAddr1, gammaAddr2, rstdAddr, y1Addr1,
                                                        y1Addr2, y2Addr1, y2Addr2, rstdOffset, calCount, repeatTimes);
}

/*!
 * @brief Multi N yLocal = xLocal * rstd * gammaLocal
 *
 * @param y1Local output y1Local
 * @param y2Local output y2Local
 * @param xLocal input xLocal
 * @param gammaLocal input gammaLocal
 * @param rstdLocal input rstd
 * @param rstdOffsetStart elem offset of rstdLocal
 * @param count vector commpute length
 * @param curRows repeat
 * @return void
 */
template <typename U_X, typename U_GAMMA>
__aicore__ inline void ComputeYMulti(LocalTensor<float>& y1Local, LocalTensor<U_X>& y2Local, LocalTensor<float>& xLocal,
                                     LocalTensor<U_GAMMA>& gammaLocal, LocalTensor<float>& rstdLocal,
                                     uint64_t rstdOffsetStart, uint64_t count, uint64_t curRows)
{
    uint32_t rstdOffset = (uint32_t)rstdOffsetStart;
    uint32_t calCount = (uint32_t)(count / 2); // Unroll
    uint16_t repeatTimes = CeilDivision(calCount, V_LENGTH);

    __ubuf__ float* xAddr1 = (__ubuf__ float*)xLocal.GetPhyAddr();
    __ubuf__ float* xAddr2 = (__ubuf__ float*)xLocal.GetPhyAddr() + calCount;
    __ubuf__ U_GAMMA* gammaAddr1 = (__ubuf__ U_GAMMA*)gammaLocal.GetPhyAddr();
    __ubuf__ U_GAMMA* gammaAddr2 = (__ubuf__ U_GAMMA*)gammaLocal.GetPhyAddr() + calCount;
    __ubuf__ float* rstdAddr = (__ubuf__ float*)rstdLocal.GetPhyAddr();
    __ubuf__ float* y1Addr1 = (__ubuf__ float*)y1Local.GetPhyAddr();
    __ubuf__ float* y1Addr2 = (__ubuf__ float*)y1Local.GetPhyAddr() + calCount;
    __ubuf__ U_X* y2Addr1 = (__ubuf__ U_X*)y2Local.GetPhyAddr();
    __ubuf__ U_X* y2Addr2 = (__ubuf__ U_X*)y2Local.GetPhyAddr() + calCount;

    asc_vf_call<AddRmsNormCastComputeYMultiVF<U_X, U_GAMMA>>(xAddr1, xAddr2, gammaAddr1, gammaAddr2, rstdAddr, y1Addr1,
                                                             y1Addr2, y2Addr1, y2Addr2, rstdOffset, calCount,
                                                             repeatTimes, count, curRows);
}

} // namespace AddRmsNormCast
#endif // OPS_BUILT_IN_TBE_IMPL_ASCENDC_ADD_RMS_NORM_CAST_REGBASE_COMMON_H
