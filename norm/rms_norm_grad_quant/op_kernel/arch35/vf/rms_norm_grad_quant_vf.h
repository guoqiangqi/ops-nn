/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file rms_norm_grad_quant_vf.h
 * \brief RmsNormGradQuant 的 SIMD VF 计算段（__simd_vf__）与 VF 体内专用的 __simd_callee__ 辅助函数。
 *
 */

#ifndef RMS_NORM_GRAD_QUANT_VF_H_
#define RMS_NORM_GRAD_QUANT_VF_H_

#include "kernel_operator.h"
#include "../rms_norm_grad_quant_common.h"

namespace RmsNormGradQuant {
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

// ---------------------------------------------------------------------------
// __simd_callee__ 辅助函数
// （自 rms_norm_grad_quant_dgamma_helper.h / rms_norm_grad_quant_dgamma_big_m.h /
// rms_norm_grad_quant_dx_full_load.h / rms_norm_grad_quant_dx_split_d.h 迁入，
// 仅被下方 VF 体内调用；原 __aicore__ 版本在非 VF 上下文无调用点，直接改标记/迁出，签名不变）
// ---------------------------------------------------------------------------

template <typename DY_TYPE, typename X_TYPE, typename RSTD_TYPE>
__simd_callee__ inline void CalcMulRes(__ubuf__ DY_TYPE* dyAddr, __ubuf__ X_TYPE* xAddr, __ubuf__ RSTD_TYPE* rstdAddr,
                                       __ubuf__ float* dgammaOutAddr, MaskReg& preg, uint32_t offset0, uint32_t k)
{
    RegTensor<float> xFp32, rstdFp32, dyFp32, temp_res, mul_res;

    if constexpr (IsSameType<DY_TYPE, float>::value) {
        LoadAlign<DY_TYPE, LoadDist::DIST_NORM>(dyFp32, (__ubuf__ float*)(dyAddr + offset0));
    } else {
        RegTensor<DY_TYPE> dstRegB16;
        LoadAlign<DY_TYPE, LoadDist::DIST_UNPACK_B16>(dstRegB16, (__ubuf__ DY_TYPE*)(dyAddr + offset0));
        Cast<float, DY_TYPE, castTraitB162B32>(dyFp32, dstRegB16, preg);
    }

    if constexpr (IsSameType<X_TYPE, float>::value) {
        LoadAlign<X_TYPE, LoadDist::DIST_NORM>(xFp32, (__ubuf__ float*)(xAddr + offset0));
    } else {
        RegTensor<X_TYPE> dstRegB16;
        LoadAlign<X_TYPE, LoadDist::DIST_UNPACK_B16>(dstRegB16, (__ubuf__ X_TYPE*)(xAddr + offset0));
        Cast<float, X_TYPE, castTraitB162B32>(xFp32, dstRegB16, preg);
    }

    LoadAlign<RSTD_TYPE, LoadDist::DIST_BRC_B32>(rstdFp32, ((__ubuf__ float*)rstdAddr + k));

    Mul(temp_res, xFp32, rstdFp32, preg);
    Mul(mul_res, dyFp32, temp_res, preg);

    StoreAlign<float, StoreDist::DIST_NORM_B32>((__ubuf__ float*)(dgammaOutAddr + offset0), mul_res, preg);
}

__simd_callee__ inline void reduceSumCompressedBy8(__ubuf__ float* dyAddr, MaskReg& preg, uint32_t offset,
                                                   uint32_t ub_offset)
{
    RegTensor<float> temp_reg0_0, temp_reg0_1, temp_reg1_0, temp_reg1_1, temp_reg2_0, temp_reg2_1, temp_reg3_0,
        temp_reg3_1, temp_reg4_0, temp_reg4_1, temp_reg5_0, temp_reg5_1, temp_reg6_0, temp_reg6_1, temp_reg7_0,
        temp_reg7_1;
    __ubuf__ float* currentAddr = dyAddr + REDUCEBY8ELENUM * ub_offset;

    //
    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg0_0, (__ubuf__ float*)(currentAddr));
    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg0_1, (__ubuf__ float*)(currentAddr + offset));
    AscendC::Reg::Add(temp_reg0_0, temp_reg0_0, temp_reg0_1, preg);

    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg1_0, (__ubuf__ float*)(currentAddr + 2 * offset));
    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg1_1, (__ubuf__ float*)(currentAddr + 3 * offset));
    AscendC::Reg::Add(temp_reg1_0, temp_reg1_0, temp_reg1_1, preg);

    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg2_0, (__ubuf__ float*)(currentAddr + 4 * offset));
    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg2_1, (__ubuf__ float*)(currentAddr + 5 * offset));
    AscendC::Reg::Add(temp_reg2_0, temp_reg2_0, temp_reg2_1, preg);

    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg3_0, (__ubuf__ float*)(currentAddr + 6 * offset));
    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg3_1, (__ubuf__ float*)(currentAddr + 7 * offset));
    AscendC::Reg::Add(temp_reg3_0, temp_reg3_0, temp_reg3_1, preg);

    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg4_0, (__ubuf__ float*)(currentAddr + 8 * offset));
    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg4_1, (__ubuf__ float*)(currentAddr + 9 * offset));
    AscendC::Reg::Add(temp_reg4_0, temp_reg4_0, temp_reg4_1, preg);

    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg5_0, (__ubuf__ float*)(currentAddr + 10 * offset));
    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg5_1, (__ubuf__ float*)(currentAddr + 11 * offset));
    AscendC::Reg::Add(temp_reg5_0, temp_reg5_0, temp_reg5_1, preg);

    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg6_0, (__ubuf__ float*)(currentAddr + 12 * offset));
    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg6_1, (__ubuf__ float*)(currentAddr + 13 * offset));
    AscendC::Reg::Add(temp_reg6_0, temp_reg6_0, temp_reg6_1, preg);

    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg7_0, (__ubuf__ float*)(currentAddr + 14 * offset));
    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg7_1, (__ubuf__ float*)(currentAddr + 15 * offset));
    AscendC::Reg::Add(temp_reg7_0, temp_reg7_0, temp_reg7_1, preg);

    //
    AscendC::Reg::Add(temp_reg0_0, temp_reg0_0, temp_reg1_0, preg);
    AscendC::Reg::Add(temp_reg2_0, temp_reg2_0, temp_reg3_0, preg);
    AscendC::Reg::Add(temp_reg4_0, temp_reg4_0, temp_reg5_0, preg);
    AscendC::Reg::Add(temp_reg6_0, temp_reg6_0, temp_reg7_0, preg);

    AscendC::Reg::Add(temp_reg0_0, temp_reg0_0, temp_reg2_0, preg);
    AscendC::Reg::Add(temp_reg4_0, temp_reg4_0, temp_reg6_0, preg);

    AscendC::Reg::Add(temp_reg0_0, temp_reg0_0, temp_reg4_0, preg);

    StoreAlign<float, StoreDist::DIST_NORM_B32>((__ubuf__ float*)(dyAddr + ub_offset), temp_reg0_0, preg);
}

__simd_callee__ inline void reduceSumCompressedBy4(__ubuf__ float* dyAddr, MaskReg& preg, uint32_t offset,
                                                   uint32_t ub_offset)
{
    RegTensor<float> temp_reg0_0, temp_reg0_1, temp_reg1_0, temp_reg1_1, temp_reg2_0, temp_reg2_1, temp_reg3_0,
        temp_reg3_1;
    __ubuf__ float* currentAddr = dyAddr + COMPRESSBY8ELENUM * ub_offset;
    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg0_0, (__ubuf__ float*)(currentAddr));
    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg0_1, (__ubuf__ float*)(currentAddr + offset));
    AscendC::Reg::Add(temp_reg0_0, temp_reg0_0, temp_reg0_1, preg);

    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg1_0, (__ubuf__ float*)(currentAddr + 2 * offset));
    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg1_1, (__ubuf__ float*)(currentAddr + 3 * offset));
    AscendC::Reg::Add(temp_reg1_0, temp_reg1_0, temp_reg1_1, preg);

    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg2_0, (__ubuf__ float*)(currentAddr + 4 * offset));
    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg2_1, (__ubuf__ float*)(currentAddr + 5 * offset));
    AscendC::Reg::Add(temp_reg2_0, temp_reg2_0, temp_reg2_1, preg);

    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg3_0, (__ubuf__ float*)(currentAddr + 6 * offset));
    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg3_1, (__ubuf__ float*)(currentAddr + 7 * offset));
    AscendC::Reg::Add(temp_reg3_0, temp_reg3_0, temp_reg3_1, preg);

    AscendC::Reg::Add(temp_reg0_0, temp_reg0_0, temp_reg1_0, preg);
    AscendC::Reg::Add(temp_reg2_0, temp_reg2_0, temp_reg3_0, preg);

    AscendC::Reg::Add(temp_reg0_0, temp_reg0_0, temp_reg2_0, preg);

    StoreAlign<float, StoreDist::DIST_NORM_B32>((__ubuf__ float*)(dyAddr + ub_offset), temp_reg0_0, preg);
}

__simd_callee__ inline void reduceSumCompressedBy2(__ubuf__ float* dyAddr, MaskReg& preg, uint32_t offset,
                                                   uint32_t ub_offset)
{
    RegTensor<float> temp_reg0_0, temp_reg0_1, temp_reg1_0, temp_reg1_1;

    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg0_0, (__ubuf__ float*)(dyAddr));
    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg0_1, (__ubuf__ float*)(dyAddr + offset));
    AscendC::Reg::Add(temp_reg0_0, temp_reg0_0, temp_reg0_1, preg);

    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg1_0, (__ubuf__ float*)(dyAddr + 2 * offset));
    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg1_1, (__ubuf__ float*)(dyAddr + 3 * offset));
    AscendC::Reg::Add(temp_reg1_0, temp_reg1_0, temp_reg1_1, preg);

    AscendC::Reg::Add(temp_reg0_0, temp_reg0_0, temp_reg1_0, preg);
    StoreAlign<float, StoreDist::DIST_NORM_B32>((__ubuf__ float*)(dyAddr + ub_offset), temp_reg0_0, preg);
}

__simd_callee__ inline void reduceSumCompressedBy1(__ubuf__ float* dyAddr, MaskReg& preg, uint32_t offset)
{
    RegTensor<float> temp_reg0_0, temp_reg0_1;

    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg0_0, (__ubuf__ float*)(dyAddr));
    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg0_1, (__ubuf__ float*)(dyAddr + offset));
    AscendC::Reg::Add(temp_reg0_0, temp_reg0_0, temp_reg0_1, preg);

    StoreAlign<float, StoreDist::DIST_NORM_B32>((__ubuf__ float*)(dyAddr), temp_reg0_0, preg);
}

__simd_callee__ inline void reduceSumCompressedBy8WithOutPad(__ubuf__ float* src1Addr, __ubuf__ float* src2Addr,
                                                             MaskReg& preg, uint32_t ub_offset, uint32_t vlFp32)
{
    for (uint16_t i = 0; i < 8; i++) {
        RegTensor<float> temp_reg0_0, temp_reg0_1;
        uint32_t tempOffset = i * vlFp32;
        LoadAlign<float, LoadDist::DIST_NORM>(temp_reg0_0, (__ubuf__ float*)(src1Addr + ub_offset + tempOffset));
        LoadAlign<float, LoadDist::DIST_NORM>(temp_reg0_1, (__ubuf__ float*)(src2Addr + ub_offset + tempOffset));
        AscendC::Reg::Add(temp_reg0_0, temp_reg0_0, temp_reg0_1, preg);
        StoreAlign<float, StoreDist::DIST_NORM_B32>((__ubuf__ float*)(src1Addr + ub_offset + tempOffset), temp_reg0_0,
                                                    preg);
    }
}

__simd_callee__ inline void reduceSumCompressedBy8WithPad(__ubuf__ float* src1Addr, __ubuf__ float* src2Addr,
                                                          MaskReg& preg, uint32_t ub_offset, uint32_t rowsBoundLine,
                                                          uint32_t vlFp32, uint32_t tailDataOffset)
{
    for (uint16_t i = 0; i < 8; i++) {
        RegTensor<float> temp_reg0_0, temp_reg0_1;
        uint32_t temp_off_set_0 = ub_offset + i * vlFp32;
        uint32_t temp_off_set_1 = tailDataOffset + temp_off_set_0 < rowsBoundLine ? tailDataOffset + temp_off_set_0 :
                                                                                    rowsBoundLine;
        LoadAlign<float, LoadDist::DIST_NORM>(temp_reg0_0, (__ubuf__ float*)(src1Addr + temp_off_set_0));
        LoadAlign<float, LoadDist::DIST_NORM>(temp_reg0_1, (__ubuf__ float*)(src2Addr + temp_off_set_1));

        AscendC::Reg::Add(temp_reg0_0, temp_reg0_0, temp_reg0_1, preg);
        StoreAlign<float, StoreDist::DIST_NORM_B32>((__ubuf__ float*)(src1Addr + temp_off_set_0), temp_reg0_0, preg);
    }
}

template <typename T1>
__simd_callee__ inline void LoadOneTensor(Reg::RegTensor<float>& dst, const __ubuf__ void* input, Reg::MaskReg& preg,
                                          uint32_t offset)
{
    if constexpr (!IsSameType<T1, float>::value) {
        Reg::RegTensor<T1> xFp16;
        LoadAlign<T1, Reg::LoadDist::DIST_UNPACK_B16>(xFp16, (__ubuf__ T1*)(input) + offset);
        Cast<float, T1, castTraitB162B32>(dst, xFp16, preg);
    } else {
        LoadAlign(dst, (__ubuf__ float*)(input) + offset);
    }
}

// RegbaseDxFullLoad::LoadTensorForDtypeTIn / RegbaseDxSplitD::LoadTensorForDtypeTIn（类私有成员迁出为自由函数）
template <typename T_IN>
__simd_callee__ inline void LoadTensorForDtypeTIn(__ubuf__ T_IN* src, RegTensor<float>& dst, MaskReg& preg)
{
    if constexpr (IsSameType<T_IN, float>::value) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(dst, src);
    } else if constexpr (IsSameType<T_IN, int32_t>::value) {
        RegTensor<T_IN> xIn;
        LoadAlign<int32_t, LoadDist::DIST_BRC_B32>(xIn, src);
        Cast<float, T_IN, castTraitInt322Fp32>(dst, xIn, preg);
    } else {
        RegTensor<T_IN> xIn;
        LoadAlign<T_IN, LoadDist::DIST_BRC_B16>(xIn, src);
        Cast<float, T_IN, castTraitB162B32>(dst, xIn, preg);
    }
}

// ---------------------------------------------------------------------------
// VF 体（__simd_vf__），由各宿主薄包装经 asc_vf_call 启动
// ---------------------------------------------------------------------------

} // namespace RmsNormGradQuant

#endif // RMS_NORM_GRAD_QUANT_VF_H_
