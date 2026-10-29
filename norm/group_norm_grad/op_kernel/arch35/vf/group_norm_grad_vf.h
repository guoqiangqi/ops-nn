/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR
 * A PARTICULAR PURPOSE. See LICENSE in the root of the software repository for
 * the full text of the License.
 */

/* !
 * \file group_norm_grad_vf.h
 * \brief SIMD VF bodies (__simd_vf__) for group_norm_grad
 *        (base / common / g_full_load / recompute / small_ng_c_full_load).
 *
 * The __aicore__ entry wrappers in the host files launch these VF bodies via
 * asc_vf_call.
 *
 * Cast traits, the dtype load/store helpers and TwoRowAdd / TwoRowAddWithTail
 * are shared
 * __simd_callee__ definitions (their call sites all live inside __simd_vf__
 * bodies). CANN Reg APIs (LoadAlign/StoreAlign/Add/Mul/Axpy/MulDstAdd/
 * MulAddDst/Move/Duplicate/Cast/Or/Pack/UnPack/LoadUnAlign/StoreUnAlign/LoadUnAlignPre/
 * StoreUnAlignPost/UpdateMask/CreateMask/LocalMemBar/Reduce/plt_b32 ...) are
 * intrinsic
 * __simd_callee__ overloads resolved via ADL and are kept as-is.
 */

#ifndef GROUP_NORM_GRAD_VF_H
#define GROUP_NORM_GRAD_VF_H

#include "kernel_operator.h"

namespace GroupNormGrad {
using namespace AscendC;
using AscendC::Reg::CreateMask;
using AscendC::Reg::LoadDist;
using AscendC::Reg::LoadUnAlignPre;
using AscendC::Reg::LocalMemBar;
using AscendC::Reg::MaskPattern;
using AscendC::Reg::MaskReg;
using AscendC::Reg::MemType;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreDist;
using AscendC::Reg::StoreUnAlignPost;
using AscendC::Reg::UnalignRegForLoad;
using AscendC::Reg::UnalignRegForStore;
using AscendC::Reg::UpdateMask;

// Moved verbatim from group_norm_grad_common.h (all users are now VF bodies in
// this file).
constexpr static AscendC::Reg::CastTrait castTraitB162B32 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

constexpr static AscendC::Reg::CastTrait castTraitB322B16 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

// ======================= dtype helpers moved from group_norm_grad_common.h
// ======================= Only called inside __simd_vf__ VF bodies (all
// original call sites moved into VF bodies).






// ======================= row helpers moved from GroupNormGradBase
// ======================= Only called inside __simd_vf__ VF bodies (all
// original call sites moved into VF bodies).

__simd_callee__ inline void TwoRowAddWithTail(RegTensor<float>& dst, __ubuf__ float* input, MaskReg& preg,
                                              uint32_t offset1, uint32_t offset2, uint32_t offset3, uint32_t offset4,
                                              RegTensor<float>& rem, RegTensor<float>& nextRow,
                                              RegTensor<float>& remNextRow)
{
    LoadAlign(dst, ((__ubuf__ float*)(input) + (offset1)));
    LoadAlign(rem, ((__ubuf__ float*)(input) + (offset2)));
    Add(dst, dst, rem, preg);
    LoadAlign(nextRow, ((__ubuf__ float*)(input) + (offset3)));
    LoadAlign(remNextRow, ((__ubuf__ float*)(input) + (offset4)));
    Add(nextRow, nextRow, remNextRow, preg);
    Add(dst, dst, nextRow, preg);
}

__simd_callee__ inline void TwoRowAdd(RegTensor<float>& dst, __ubuf__ float* input, MaskReg& preg, uint32_t offset1,
                                      uint32_t offset2, RegTensor<float>& nextRow)
{
    LoadAlign(dst, ((__ubuf__ float*)(input) + (offset1)));
    LoadAlign(nextRow, ((__ubuf__ float*)(input) + (offset2)));
    Add(dst, dst, nextRow, preg);
}

// ======================= group_norm_grad_base.h =======================

// ======================= group_norm_grad_common.h =======================

template <typename T>
__simd_vf__ inline void GroupNormGradCastFloat2TVF(__ubuf__ T* ubAddrOut, __ubuf__ float* ubAddrIn, uint32_t length,
                                                   uint32_t vecLen, uint16_t loopCnt)
{
    __ubuf__ float* srcAddr = ubAddrIn;
    __ubuf__ T* dstAddr = ubAddrOut;
    uint32_t sregMask = (uint32_t)length;
    MaskReg preg;
    uint32_t sregvl = (uint32_t)vecLen;

    for (uint16_t i = 0; i < loopCnt; ++i) {
        preg = UpdateMask<float>(sregMask);
        if constexpr (IsSameType<T, half>::value) {
            RegTensor<half> vregB16;
            RegTensor<float> vregF32;
            AscendC::Reg::AddrReg arOff0 = AscendC::Reg::CreateAddrReg<float>(i, sregvl);
            LoadAlign(vregF32, srcAddr, arOff0);
            Cast<half, float, castTraitB322B16>(vregB16, vregF32, preg);
            AscendC::Reg::AddrReg arOff1 = AscendC::Reg::CreateAddrReg<T>(i, sregvl);
            StoreAlign<half, StoreDist::DIST_PACK_B32>(dstAddr, vregB16, arOff1, preg);
        } else if constexpr (IsSameType<T, bfloat16_t>::value) {
            RegTensor<bfloat16_t> vregBF16;
            RegTensor<float> vregF32;
            AscendC::Reg::AddrReg arOff2 = AscendC::Reg::CreateAddrReg<float>(i, sregvl);
            LoadAlign(vregF32, srcAddr, arOff2);
            Cast<bfloat16_t, float, castTraitB322B16>(vregBF16, vregF32, preg);
            AscendC::Reg::AddrReg arOff3 = AscendC::Reg::CreateAddrReg<T>(i, sregvl);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dstAddr, vregBF16, arOff3, preg);
        }
    }
}

template <typename T>
__simd_vf__ inline void GroupNormGradCastT2FloatVF(__ubuf__ float* ubAddrOut, __ubuf__ T* ubAddrIn, uint32_t length,
                                                   uint32_t vecLen, uint16_t loopCnt)
{
    __ubuf__ T* srcAddr = ubAddrIn;
    __ubuf__ float* dstAddr = ubAddrOut;
    uint32_t sregMask = (uint32_t)length;
    MaskReg preg;
    uint32_t sregvl = (uint32_t)vecLen;

    for (uint16_t i = 0; i < loopCnt; ++i) {
        preg = UpdateMask<float>(sregMask);
        if constexpr (IsSameType<T, half>::value) {
            RegTensor<half> vregB16;
            RegTensor<float> vregF32;
            AscendC::Reg::AddrReg arOff4 = AscendC::Reg::CreateAddrReg<T>(i, sregvl);
            LoadAlign<half, LoadDist::DIST_UNPACK_B16>(vregB16, srcAddr, arOff4);
            Cast<float, half, castTraitB162B32>(vregF32, vregB16, preg);
            AscendC::Reg::AddrReg arOff5 = AscendC::Reg::CreateAddrReg<float>(i, sregvl);
            StoreAlign(dstAddr, vregF32, arOff5, preg);
        } else if constexpr (IsSameType<T, bfloat16_t>::value) {
            RegTensor<bfloat16_t> vregBF16;
            RegTensor<float> vregF32;
            AscendC::Reg::AddrReg arOff6 = AscendC::Reg::CreateAddrReg<T>(i, sregvl);
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(vregBF16, srcAddr, arOff6);
            Cast<float, bfloat16_t, castTraitB162B32>(vregF32, vregBF16, preg);
            AscendC::Reg::AddrReg arOff7 = AscendC::Reg::CreateAddrReg<float>(i, sregvl);
            StoreAlign(dstAddr, vregF32, arOff7, preg);
        }
    }
}

// ======================= group_norm_grad_g_full_load.h =======================

// ======================= group_norm_grad_recompute.h =======================

// ======================= group_norm_grad_small_ng_c_full_load.h
// =======================

} // namespace GroupNormGrad

#endif // GROUP_NORM_GRAD_VF_H
