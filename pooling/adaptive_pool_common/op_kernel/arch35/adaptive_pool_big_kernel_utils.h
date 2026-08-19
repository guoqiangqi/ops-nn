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
__aicore__ inline void StoreOneValue(const __ubuf__ void* dstAddr, MicroAPI::RegTensor<U>& srcReg,
                                     MicroAPI::MaskReg& maskReg, uint32_t offset)
{
    auto addr = (__ubuf__ T*)dstAddr + offset;
    if constexpr (IsSameType<T, half>::value) {
        MicroAPI::RegTensor<half> regfp16;
        MicroAPI::Cast<half, float, CASTB4TOB2>(regfp16, srcReg, maskReg);
        MicroAPI::StoreAlign<half, MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B16>(addr, regfp16, maskReg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        MicroAPI::RegTensor<bfloat16_t> regBf16;
        MicroAPI::Cast<bfloat16_t, float, CASTB4TOB2>(regBf16, srcReg, maskReg);
        MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B16>(addr, regBf16, maskReg);
    } else if constexpr (sizeof(T) == DIGHT4) {
        MicroAPI::StoreAlign<T, MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B32>(addr, (MicroAPI::RegTensor<T>&)srcReg,
                                                                             maskReg);
    } else {
        MicroAPI::UnalignRegForStore uReg;
        MicroAPI::StoreUnAlign(addr, srcReg, uReg, 1);
        MicroAPI::StoreUnAlignPost(addr, uReg, 0);
    }
}

template <typename U>
__aicore__ inline void LoadOneValue(const __ubuf__ void* srcAddr, MicroAPI::RegTensor<U>& dstReg,
                                    MicroAPI::MaskReg& preg, uint32_t offset)
{
    auto addr = (__ubuf__ U*)srcAddr + offset;
    if constexpr (sizeof(U) == DIGHT4) {
        MicroAPI::LoadAlign<U, MicroAPI::LoadDist::DIST_BRC_B32>(dstReg, addr);
    } else {
        MicroAPI::UnalignRegForLoad ureg;
        MicroAPI::LoadUnAlignPre(ureg, addr);
        MicroAPI::LoadUnAlign(dstReg, ureg, addr, 1);
    }
}

template <typename T, typename U>
__aicore__ inline void LoadXLocalToReg(const __ubuf__ void* srcAddr, MicroAPI::RegTensor<U>& dstReg,
                                       MicroAPI::MaskReg& preg, MicroAPI::AddrReg& offset)
{
    if constexpr (IsSameType<T, half>::value) {
        MicroAPI::RegTensor<half> regfp16;
        MicroAPI::LoadAlign<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(regfp16, (__ubuf__ half*)srcAddr, offset);
        MicroAPI::Cast<float, half, CASTB2TOB4>(dstReg, regfp16, preg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        MicroAPI::RegTensor<bfloat16_t> regBf16;
        MicroAPI::LoadAlign<bfloat16_t, MicroAPI::LoadDist::DIST_UNPACK_B16>(regBf16, (__ubuf__ bfloat16_t*)srcAddr,
                                                                             offset);
        MicroAPI::Cast<float, bfloat16_t, CASTB2TOB4>(dstReg, regBf16, preg);
    } else {
        MicroAPI::LoadAlign(dstReg, (__ubuf__ float*)srcAddr, offset);
    }
}

template <typename T, uint64_t COPY_MODE>
__aicore__ inline void PadZeroToLocalMem(const __ubuf__ void* dstAddr, uint32_t padNum, uint32_t offset, T padValue)
{
    MicroAPI::RegTensor<T> vReg;
    MicroAPI::UnalignRegForStore uReg;
    MicroAPI::Duplicate(vReg, padValue);
    auto addr = (__ubuf__ T*)dstAddr + offset;
    MicroAPI::StoreUnAlign(addr, vReg, uReg, padNum);
    MicroAPI::StoreUnAlignPost(addr, uReg, 0);
    MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE, MicroAPI::MemType::VEC_LOAD>();
}

template <typename U>
__aicore__ inline void UpdateSum(MicroAPI::RegTensor<U>& res, const __ubuf__ U* storeLocalAddr, int32_t offset)
{
    // get data from local mem
    MicroAPI::MaskReg pregOne = MicroAPI::CreateMask<U, MicroAPI::MaskPattern::VL1>();
    MicroAPI::RegTensor<U> lastRes;

    // get last res from local mem
    LoadOneValue<U>(storeLocalAddr, lastRes, pregOne, offset);

    // calc sum
    MicroAPI::Add(res, res, lastRes, pregOne);
    MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_LOAD, MicroAPI::MemType::VEC_STORE>();
}

} // namespace AdaptivePoolOp
#endif // ADAPTIVE_POOL_BIG_KERNEL_UTILS_H_
