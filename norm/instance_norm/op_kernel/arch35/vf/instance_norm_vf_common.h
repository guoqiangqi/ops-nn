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
 * \file instance_norm_vf_common.h
 * \brief Shared SIMD VF callee helpers for instance_norm (Ascend 950, arch35).
 */

#ifndef INSTANCE_NORM_VF_COMMON_H_
#define INSTANCE_NORM_VF_COMMON_H_

#include "kernel_operator.h"
#include "../instance_norm_common.h"

namespace InstanceNormOps {
using namespace AscendC;
using AscendC::Reg::Cast;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::LoadDist;
using AscendC::Reg::MaskReg;
using AscendC::Reg::RegTensor;

/* !
 * \brief dtype 加载 + 转 float（UNPACK 整向量加载）。
 *
 * 由各 __simd_vf__ 体内调用的共享 __simd_callee__ 自由函数。
 */
template <typename T_SRC>
__simd_callee__ inline void LoadTensorForDtypeTCallee(__ubuf__ T_SRC* input, RegTensor<float>& dst, MaskReg& preg,
                                                      uint32_t offset)
{
    if constexpr (IsSameType<T_SRC, half>::value) {
        RegTensor<half> xFp16;
        LoadAlign<half, LoadDist::DIST_UNPACK_B16>(xFp16, ((__ubuf__ half*)(input) + (offset)));
        Cast<float, half, castTraitB162B32>(dst, xFp16, preg);
    } else if constexpr (IsSameType<T_SRC, bfloat16_t>::value) {
        RegTensor<bfloat16_t> xBf16;
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(xBf16, ((__ubuf__ bfloat16_t*)(input) + (offset)));
        Cast<float, bfloat16_t, castTraitB162B32>(dst, xBf16, preg);
    } else {
        LoadAlign(dst, ((__ubuf__ float*)(input) + (offset)));
    }
}

/* !
 * \brief dtype 向量加载 + 转 float（AddrReg 寻址版，offset 由 CreateAddrReg 生成）。
 */
template <typename T_SRC>
__simd_callee__ inline void LoadTensorForDtypeTAddrRegCallee(__ubuf__ T_SRC* input, RegTensor<float>& dst,
                                                             MaskReg& preg, AddrReg& addr)
{
    if constexpr (IsSameType<T_SRC, half>::value) {
        RegTensor<half> xFp16;
        LoadAlign<half, LoadDist::DIST_UNPACK_B16>(xFp16, input, addr);
        Cast<float, half, castTraitB162B32>(dst, xFp16, preg);
    } else if constexpr (IsSameType<T_SRC, bfloat16_t>::value) {
        RegTensor<bfloat16_t> xBf16;
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(xBf16, input, addr);
        Cast<float, bfloat16_t, castTraitB162B32>(dst, xBf16, preg);
    } else {
        LoadAlign(dst, input, addr);
    }
}

/* !
 * \brief dtype 标量广播加载 + 转 float（BRC 加载，原 InstanceNormARWelford::LoadOneNumberTensorForDtypeT）。
 */
template <typename T_SRC_GAMMA>
__simd_callee__ inline void LoadOneNumberTensorForDtypeTCallee(__ubuf__ T_SRC_GAMMA* input, RegTensor<float>& dst,
                                                               MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T_SRC_GAMMA, half>::value) {
        RegTensor<half> xFp16;
        LoadAlign<half, LoadDist::DIST_BRC_B16>(xFp16, ((__ubuf__ half*)(input) + (offset)));
        Cast<float, half, castTraitB162B32>(dst, xFp16, preg);
    } else if constexpr (IsSameType<T_SRC_GAMMA, bfloat16_t>::value) {
        RegTensor<bfloat16_t> xBf16;
        LoadAlign<bfloat16_t, LoadDist::DIST_BRC_B16>(xBf16, ((__ubuf__ bfloat16_t*)(input) + (offset)));
        Cast<float, bfloat16_t, castTraitB162B32>(dst, xBf16, preg);
    } else {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(dst, ((__ubuf__ float*)(input) + (offset)));
    }
}

/* !
 * \brief 双路 dtype 加载 + 转 float（原 InstanceNormARAFullReduce::LoadTwoTensorForDtypeT）。
 */
template <typename T_SRC>
__simd_callee__ inline void LoadTwoTensorForDtypeTCallee(__ubuf__ T_SRC* src1, __ubuf__ T_SRC* src2,
                                                         RegTensor<float>& dst1, RegTensor<float>& dst2,
                                                         MaskReg& dst1Preg, MaskReg& dst2Preg, uint32_t src1Offset,
                                                         uint32_t src2Offset)
{
    if constexpr (IsSameType<T_SRC, half>::value) {
        RegTensor<half> xFp16Q;
        RegTensor<half> xFp16R;
        LoadAlign<half, LoadDist::DIST_UNPACK_B16>(xFp16Q, ((__ubuf__ half*)(src1) + (src1Offset)));
        LoadAlign<half, LoadDist::DIST_UNPACK_B16>(xFp16R, ((__ubuf__ half*)(src2) + (src2Offset)));
        Cast<float, half, castTraitB162B32>(dst1, xFp16Q, dst1Preg);
        Cast<float, half, castTraitB162B32>(dst2, xFp16R, dst2Preg);
    } else if constexpr (IsSameType<T_SRC, bfloat16_t>::value) {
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

} // namespace InstanceNormOps
#endif // INSTANCE_NORM_VF_COMMON_H_
