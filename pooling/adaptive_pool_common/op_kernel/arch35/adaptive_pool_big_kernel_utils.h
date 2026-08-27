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
 * \file adaptive_pool_big_kernel_utils.h
 * \brief Common utility functions for adaptive pooling big kernel templates.
 *        Extracted from adaptive_avg_pool2d_big_kernel.h, adaptive_avg_pool3d_big_kernel.h
 *        and pool_3d_common/op_kernel/arch35/pool_big_kernel_utils.h.
 *        All functions operate on __ubuf__ address space (avg pooling path).
 */

#ifndef ADAPTIVE_POOL_BIG_KERNEL_UTILS_H_
#define ADAPTIVE_POOL_BIG_KERNEL_UTILS_H_

#include <type_traits>
#include "kernel_operator.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "adaptive_pool_big_kernel_base.h"

namespace AdaptivePoolOp {
using namespace AscendC;

template <typename T, typename U>
__aicore__ inline void StoreOneValue(const __ubuf__ void* dstAddr, Reg::RegTensor<U>& srcReg, Reg::MaskReg& maskReg,
                                     uint32_t offset)
{
    auto addr = (__ubuf__ T*)dstAddr + offset;
    if constexpr (IsSameType<T, half>::value) {
        Reg::RegTensor<half> regfp16;
        Reg::Cast<half, float, CASTB4TOB2>(regfp16, srcReg, maskReg);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_FIRST_ELEMENT_B16>(addr, regfp16, maskReg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        Reg::RegTensor<bfloat16_t> regBf16;
        Reg::Cast<bfloat16_t, float, CASTB4TOB2>(regBf16, srcReg, maskReg);
        Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B16>(addr, regBf16, maskReg);
    } else if constexpr (sizeof(T) == DIGHT4) {
        Reg::StoreAlign<T, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(addr, (Reg::RegTensor<T>&)srcReg, maskReg);
    } else {
        Reg::UnalignRegForStore uReg;
        Reg::StoreUnAlign(addr, srcReg, uReg, 1);
        Reg::StoreUnAlignPost(addr, uReg, 0);
    }
}

template <typename U>
__aicore__ inline void LoadOneValue(const __ubuf__ void* srcAddr, Reg::RegTensor<U>& dstReg, Reg::MaskReg& preg,
                                    uint32_t offset)
{
    auto addr = (__ubuf__ U*)srcAddr + offset;
    if constexpr (sizeof(U) == DIGHT4) {
        Reg::LoadAlign<U, Reg::LoadDist::DIST_BRC_B32>(dstReg, addr);
    } else {
        Reg::UnalignRegForLoad ureg;
        Reg::LoadUnAlignPre(ureg, addr);
        Reg::LoadUnAlign(dstReg, ureg, addr, 1);
    }
}

template <typename T, typename U>
__aicore__ inline void LoadXLocalToReg(const __ubuf__ void* srcAddr, Reg::RegTensor<U>& dstReg, Reg::MaskReg& preg,
                                       Reg::AddrReg& offset)
{
    if constexpr (IsSameType<T, half>::value) {
        Reg::RegTensor<half> regfp16;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(regfp16, (__ubuf__ half*)srcAddr, offset);
        Reg::Cast<float, half, CASTB2TOB4>(dstReg, regfp16, preg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        Reg::RegTensor<bfloat16_t> regBf16;
        Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(regBf16, (__ubuf__ bfloat16_t*)srcAddr, offset);
        Reg::Cast<float, bfloat16_t, CASTB2TOB4>(dstReg, regBf16, preg);
    } else {
        Reg::LoadAlign(dstReg, (__ubuf__ float*)srcAddr, offset);
    }
}

template <typename T, uint64_t COPY_MODE>
__aicore__ inline void PadZeroToLocalMem(const __ubuf__ void* dstAddr, uint32_t padNum, uint32_t offset, T padValue)
{
    Reg::RegTensor<T> vReg;
    Reg::UnalignRegForStore uReg;
    Reg::Duplicate(vReg, padValue);
    auto addr = (__ubuf__ T*)dstAddr + offset;
    Reg::StoreUnAlign(addr, vReg, uReg, padNum);
    Reg::StoreUnAlignPost(addr, uReg, 0);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

template <typename U>
__aicore__ inline void UpdateSum(Reg::RegTensor<U>& res, const __ubuf__ U* storeLocalAddr, int32_t offset)
{
    // get data from local mem
    Reg::MaskReg pregOne = Reg::CreateMask<U, Reg::MaskPattern::VL1>();
    Reg::RegTensor<U> lastRes;

    // get last res from local mem
    LoadOneValue<U>(storeLocalAddr, lastRes, pregOne, offset);

    // calc sum
    Reg::Add(res, res, lastRes, pregOne);
    Reg::LocalMemBar<Reg::MemType::VEC_LOAD, Reg::MemType::VEC_STORE>();
}

} // namespace AdaptivePoolOp
#endif // ADAPTIVE_POOL_BIG_KERNEL_UTILS_H_
