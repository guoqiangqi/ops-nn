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
 * \file instance_norm_common.h
 * \brief
 */
#ifndef INSTANCE_NORM_AR_COMMON_H_
#define INSTANCE_NORM_AR_COMMON_H_

#include "instance_norm_tiling_data.h"
#include "kernel_operator.h"
#include "../inc/platform.h"

namespace InstanceNormOps {
using namespace AscendC;
using AscendC::Reg::CreateMask;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::LoadDist;
using AscendC::Reg::LocalMemBar;
using AscendC::Reg::MaskPattern;
using AscendC::Reg::MaskReg;
using AscendC::Reg::MemType;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreAlign;
using AscendC::Reg::StoreDist;
using AscendC::Reg::UpdateMask;

constexpr uint32_t VL_FP32 = platform::GetVRegSize() / sizeof(float);
constexpr uint32_t VL_F32 = VECTOR_REG_WIDTH / sizeof(float);
constexpr uint32_t BLOCK_SIZE = platform::GetUbBlockSize();
constexpr uint32_t BLK_B32 = BLOCK_SIZE / sizeof(float);
constexpr uint32_t DOUBLE_BUFFER_NUM = 2;

constexpr AscendC::Reg::CastTrait castTraitB162B32 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

constexpr AscendC::Reg::CastTrait castTraitB322B16 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

// 以下 4 个 helper 的调用点全部位于 __simd_vf__ 体内（ar_full_reduce 各 VF 函数），
// 故由 __aicore__ 改为 __simd_callee__（模式 B，签名与逻辑不变）。
template <typename T_IN>
__simd_callee__ inline void LoadTensorForDtypeTIn(__ubuf__ T_IN* src, RegTensor<float>& dst, MaskReg& preg,
                                                  uint32_t offset)
{
    if constexpr (IsSameType<T_IN, float>::value) {
        LoadAlign<float, LoadDist::DIST_NORM>(dst, src + offset);
    } else {
        RegTensor<T_IN> xIn;
        LoadAlign<T_IN, LoadDist::DIST_UNPACK_B16>(xIn, src + offset);
        Cast<float, T_IN, castTraitB162B32>(dst, xIn, preg);
    }
}

template <typename T_IN>
__simd_callee__ inline void LoadScalarForDtypeTIn(__ubuf__ T_IN* src, RegTensor<float>& dst, MaskReg& preg,
                                                  uint32_t offset)
{
    if constexpr (IsSameType<T_IN, float>::value) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(dst, src + offset);
    } else {
        RegTensor<T_IN> xIn;
        LoadAlign<T_IN, LoadDist::DIST_BRC_B16>(xIn, src + offset);
        Cast<float, T_IN, castTraitB162B32>(dst, xIn, preg);
    }
}

template <typename T_OUT>
__simd_callee__ inline void StoreTensorForDtypeTOut(__ubuf__ T_OUT* dst, RegTensor<float>& src, MaskReg& preg,
                                                    uint32_t offset)
{
    if constexpr (IsSameType<T_OUT, float>::value) {
        StoreAlign<T_OUT, StoreDist::DIST_NORM>(dst + offset, src, preg);
    } else {
        RegTensor<T_OUT> xOut;
        Cast<T_OUT, float, castTraitB322B16>(xOut, src, preg);
        StoreAlign<T_OUT, StoreDist::DIST_PACK_B32>(dst + offset, xOut, preg);
    }
}

template <typename T_OUT>
__simd_callee__ inline void StoreOneElementForDtypeTOut(__ubuf__ T_OUT* dst, RegTensor<float>& src, MaskReg& preg,
                                                        uint32_t offset)
{
    if constexpr (IsSameType<T_OUT, float>::value) {
        StoreAlign<T_OUT, StoreDist::DIST_FIRST_ELEMENT_B32>(dst + offset, src, preg);
    } else {
        RegTensor<T_OUT> xOut;
        Cast<T_OUT, float, castTraitB322B16>(xOut, src, preg);
        StoreAlign<T_OUT, StoreDist::DIST_FIRST_ELEMENT_B16>(dst + offset, xOut, preg);
    }
}
} // namespace InstanceNormOps

namespace InstanceNormOps {
using namespace AscendC;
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
 * \brief dtype 加载 + 转 float（UNPACK 整向量加载，AddrReg 寻址重载）。
 *
 * 与上方 uint32_t offset 版本逻辑一致（half/bf16/float 三路分支保留），
 * 第 4 参改为 AddrReg 地址寄存器（照抄 layer_norm_v3_vf.h
 * LoadTensorForDtypeTIn 的 AddrReg 形态），供 VF 体内地址寄存器步进寻址。
 */
template <typename T_SRC>
__simd_callee__ inline void LoadTensorForDtypeTCallee(__ubuf__ T_SRC* input, RegTensor<float>& dst, MaskReg& preg,
                                                      const AscendC::Reg::AddrReg& addrReg)
{
    if constexpr (IsSameType<T_SRC, half>::value) {
        RegTensor<half> xFp16;
        LoadAlign<half, LoadDist::DIST_UNPACK_B16>(xFp16, input, addrReg);
        Cast<float, half, castTraitB162B32>(dst, xFp16, preg);
    } else if constexpr (IsSameType<T_SRC, bfloat16_t>::value) {
        RegTensor<bfloat16_t> xBf16;
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(xBf16, input, addrReg);
        Cast<float, bfloat16_t, castTraitB162B32>(dst, xBf16, preg);
    } else {
        LoadAlign<float, LoadDist::DIST_NORM>(dst, input, addrReg);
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

#endif // INSTANCE_NORM_AR_COMMON_H_
