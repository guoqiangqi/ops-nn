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
 * \file bn3_d_training_update_kernel.h
 * \brief
 */
#ifndef BN3_D_TRAINING_UPDATE_KERNEL_FWD_H
#define BN3_D_TRAINING_UPDATE_KERNEL_FWD_H

#include "kernel_operator.h"

// ============================================================
// MulAddDstVF — VF wrapper for Reg::MulAddDst (dst = src0*src1 + dst).
//   Pre-condition: dst buffer already holds the broadcast `add` values.
//   Post-condition: dst holds y = x*mult + add (in-place overwrite).
// Marked __simd_vf__ so it can be invoked via asc_vf_call<> (hardware fusion).
// Signature mirrors adam MulAddVF (proven on ascend950).
// ============================================================
template <typename T>
__simd_vf__ inline void MulAddDstVF(__ubuf__ T* dstAddr, __ubuf__ T* src0Addr,
                                    __ubuf__ T* src1Addr, uint32_t count,
                                    uint32_t oneRepeatSize, uint16_t repeatTimes);

// ============================================================
// MulAddDstVF body (definition; forward-declared above).
//   Computes y = dst = src0 * src1 + dst in TWO STEPS inside the VF:
//     tmp = round_fp32(src0 * src1)      (Reg::Mul)
//     dst = round_fp32(tmp + dst)        (Reg::Add)
//   The two-step (non-fused) sequence intentionally matches the numpy golden
//   `mul_b * xf + add_b` (Mul then Add, two roundings): a fused FMA is
//   mathematically more accurate but diverges ~1 ULP at catastrophic-
//   cancellation points (y ≈ 0), which stat_rel_err reports as a large
//   relative error. Still wrapped in __simd_vf__ + asc_vf_call (S_B4 fusion
//   per Task-24); the intermediate tmp lives in a register only.
// ============================================================
template <typename T>
__simd_vf__ inline void MulAddDstVF(__ubuf__ T* dstAddr, __ubuf__ T* src0Addr,
                                    __ubuf__ T* src1Addr, uint32_t count,
                                    uint32_t oneRepeatSize, uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> srcReg0, srcReg1, dstReg, tmpReg;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        uint32_t remain = count - static_cast<uint32_t>(i) * oneRepeatSize;
        mask = AscendC::Reg::UpdateMask<T>(remain);
        AscendC::Reg::LoadAlign(srcReg0, src0Addr, aReg);
        AscendC::Reg::LoadAlign(srcReg1, src1Addr, aReg);
        AscendC::Reg::LoadAlign(dstReg,   dstAddr,   aReg);
        AscendC::Reg::Mul<T>(tmpReg, srcReg0, srcReg1, mask);
        AscendC::Reg::Add<T>(dstReg, tmpReg, dstReg, mask);
        AscendC::Reg::StoreAlign(dstAddr, dstReg, aReg, mask);
    }
}

// ============================================================
// VfMulAddDst — the actual fused call site used by the kernel:
//   y_dst = x_src0 * mult_src1 + y_dst (per-element, in-place on dst).
//   Computes VL / repeatTimes from `count` the same way the kernel does.
// ============================================================
template <typename T>
__aicore__ inline void VfMulAddDst(__ubuf__ T* dstAddr, __ubuf__ T* src0Addr,
                                   __ubuf__ T* src1Addr, uint32_t count)
{
    const uint32_t vl = AscendC::GetVecLen() / sizeof(T);
    asc_vf_call<MulAddDstVF<T>>(dstAddr, src0Addr, src1Addr, count, vl,
                                static_cast<uint16_t>(AscendC::CeilDivision(count, vl)));
}

// The BN3DTrainingUpdateKernel<T, RANK> class (uses VfMulAddDst) lives in
// arch35/bn3_d_training_update_kernel.h per CANN arch35 layout.
#include "arch35/bn3_d_training_update_kernel.h"

#endif
