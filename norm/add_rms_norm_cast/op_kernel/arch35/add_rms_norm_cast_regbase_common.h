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
#include "vf/add_rms_norm_cast_vf.h"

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
