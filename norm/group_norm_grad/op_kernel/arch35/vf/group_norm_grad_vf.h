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

template <typename T>
__simd_callee__ inline void LoadTwoTensorForDtypeT(__ubuf__ T* src1, __ubuf__ T* src2, RegTensor<float>& dst1,
                                                   RegTensor<float>& dst2, MaskReg& dst1Preg, MaskReg& dst2Preg,
                                                   uint32_t src1Offset, uint32_t src2Offset)
{
    if constexpr (IsSameType<T, half>::value) {
        RegTensor<half> xFp16Q;
        RegTensor<half> xFp16R;
        LoadAlign<half, LoadDist::DIST_UNPACK_B16>(xFp16Q, ((__ubuf__ half*)(src1) + (src1Offset)));
        LoadAlign<half, LoadDist::DIST_UNPACK_B16>(xFp16R, ((__ubuf__ half*)(src2) + (src2Offset)));
        Cast<float, half, castTraitB162B32>(dst1, xFp16Q, dst1Preg);
        Cast<float, half, castTraitB162B32>(dst2, xFp16R, dst2Preg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        RegTensor<bfloat16_t> xFp16Q;
        RegTensor<bfloat16_t> xFp16R;
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(xFp16Q, ((__ubuf__ bfloat16_t*)(src1) + (src1Offset)));
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(xFp16R, ((__ubuf__ bfloat16_t*)(src2) + (src2Offset)));
        Cast<float, bfloat16_t, castTraitB162B32>(dst1, xFp16Q, dst1Preg);
        Cast<float, bfloat16_t, castTraitB162B32>(dst2, xFp16R, dst2Preg);
    } else {
        LoadAlign(dst1, ((__ubuf__ float*)(src1) + (src1Offset)));
        LoadAlign(dst2, ((__ubuf__ float*)(src2) + (src2Offset)));
    }
}

template <typename T>
__simd_callee__ inline void LoadOneTensorForDtypeT(__ubuf__ T* input, RegTensor<float>& dst, MaskReg& preg,
                                                   uint32_t offset)
{
    if constexpr (IsSameType<T, half>::value) {
        RegTensor<half> xFp16;
        LoadAlign<half, LoadDist::DIST_UNPACK_B16>(xFp16, ((__ubuf__ half*)(input) + (offset)));
        Cast<float, half, castTraitB162B32>(dst, xFp16, preg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        RegTensor<bfloat16_t> xBf16;
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(xBf16, ((__ubuf__ bfloat16_t*)(input) + (offset)));
        Cast<float, bfloat16_t, castTraitB162B32>(dst, xBf16, preg);
    } else {
        LoadAlign(dst, ((__ubuf__ float*)(input) + (offset)));
    }
}

template <typename T>
__simd_callee__ inline void LoadUnAlignOneTensor(__ubuf__ T*& input, RegTensor<float>& dst, UnalignRegForLoad& uSrc,
                                                 MaskReg& preg, uint32_t postUpdateStride)
{
    if constexpr (IsSameType<T, half>::value) {
        RegTensor<half> xFp16;
        RegTensor<half> xFp16UnPack;
        LoadUnAlign(xFp16, uSrc, input, postUpdateStride);
        UnPack((RegTensor<uint32_t>&)xFp16UnPack, (RegTensor<uint16_t>&)xFp16);
        Cast<float, half, castTraitB162B32>(dst, xFp16UnPack, preg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        RegTensor<bfloat16_t> xBf16;
        RegTensor<bfloat16_t> xBf16UnPack;
        LoadUnAlign(xBf16, uSrc, input, postUpdateStride);
        UnPack((RegTensor<uint32_t>&)xBf16UnPack, (RegTensor<uint16_t>&)xBf16);
        Cast<float, bfloat16_t, castTraitB162B32>(dst, xBf16UnPack, preg);
    } else {
        LoadUnAlign(dst, uSrc, input, postUpdateStride);
    }
}

template <typename T>
__simd_callee__ inline void StoreOneTensorForDtypeT(__ubuf__ T* output, RegTensor<float>& src, MaskReg& preg,
                                                    uint32_t offset)
{
    if constexpr (IsSameType<T, half>::value) {
        RegTensor<half> xFp16;
        Cast<half, float, castTraitB322B16>(xFp16, src, preg);
        StoreAlign<half, StoreDist::DIST_PACK_B32>(((__ubuf__ half*)(output) + offset), xFp16, preg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        RegTensor<bfloat16_t> xBf16;
        Cast<bfloat16_t, float, castTraitB322B16>(xBf16, src, preg);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(output + offset, xBf16, preg);
    } else {
        StoreAlign(output + offset, src, preg);
    }
}

template <typename T>
__simd_callee__ inline void StoreUnAlignOneTensor(__ubuf__ T*& output, RegTensor<float>& src,
                                                  UnalignRegForStore& uValue, MaskReg& preg, uint32_t postUpdateStride)
{
    if constexpr (IsSameType<T, half>::value) {
        RegTensor<half> xFp16;
        RegTensor<half> xFp16Pack;
        Cast<half, float, castTraitB322B16>(xFp16, src, preg);
        Pack((RegTensor<uint16_t>&)xFp16Pack, (RegTensor<uint32_t>&)xFp16);
        StoreUnAlign(output, xFp16Pack, uValue, postUpdateStride);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        RegTensor<bfloat16_t> xBf16;
        RegTensor<bfloat16_t> xBf16Pack;
        Cast<bfloat16_t, float, castTraitB322B16>(xBf16, src, preg);
        Pack((RegTensor<uint16_t>&)xBf16Pack, (RegTensor<uint32_t>&)xBf16);
        StoreUnAlign(output, xBf16Pack, uValue, postUpdateStride);
    } else {
        StoreUnAlign(output, src, uValue, postUpdateStride);
    }
}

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
