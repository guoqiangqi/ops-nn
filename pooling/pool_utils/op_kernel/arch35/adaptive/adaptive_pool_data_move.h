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
 * \file adaptive_pool_data_move.h
 * \brief Low-level data movement helpers for adaptive pool big kernel
 */
#ifndef ADAPTIVE_POOL_DATA_MOVE_H_
#define ADAPTIVE_POOL_DATA_MOVE_H_

#include "kernel_operator.h"

namespace PoolCommon {

using namespace AscendC;

constexpr Reg::CastTrait CASTB4TOB2 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
                                            Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr Reg::CastTrait CASTB2TOB4 = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                            Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr int32_t DIGHT4 = 4;
constexpr uint32_t BUFFER_NUM = 2;

/*!
 * \brief Store a single value from register to UB, dispatching by element size
 * \tparam T Storage type (half, bfloat16_t, or 4-byte type)
 * \tparam U Register value type
 * \param dstAddr UB destination address
 * \param srcReg Source register
 * \param maskReg Mask register
 * \param offset Element offset into dstAddr
 */
template <typename T, typename U>
__aicore__ inline void StoreOneValue(const __ubuf__ void* dstAddr, Reg::RegTensor<U>& srcReg,
                                     Reg::MaskReg& maskReg, uint32_t offset)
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
        Reg::StoreAlign<T, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(addr, (Reg::RegTensor<T>&)srcReg,
                                                                             maskReg);
    } else {
        Reg::UnalignReg uReg;
        Reg::StoreUnAlign(addr, srcReg, uReg, 1);
        Reg::StoreUnAlignPost(addr, uReg, 0);
    }
}

/*!
 * \brief Load a single value from UB to register
 * \tparam U Register value type
 * \param srcAddr UB source address
 * \param dstReg Destination register
 * \param preg Mask register
 * \param offset Element offset into srcAddr
 */
template <typename U>
__aicore__ inline void LoadOneValue(const __ubuf__ void* srcAddr, Reg::RegTensor<U>& dstReg,
                                    Reg::MaskReg& preg, uint32_t offset)
{
    auto addr = (__ubuf__ U*)srcAddr + offset;
    if constexpr (sizeof(U) == DIGHT4) {
        Reg::LoadAlign<U, Reg::LoadDist::DIST_BRC_B32>(dstReg, addr);
    } else {
        Reg::UnalignReg ureg;
        Reg::LoadUnAlignPre(ureg, addr);
        Reg::LoadUnAlign(dstReg, ureg, addr, 1);
    }
}

/*!
 * \brief Load X-local data to register with optional half/bfloat16 cast to float
 * \tparam T Storage type (half, bfloat16_t, or float)
 * \tparam U Register value type
 * \param srcAddr UB source address
 * \param dstReg Destination register
 * \param preg Mask register
 * \param offset Address register with element stride
 */
template <typename T, typename U>
__aicore__ inline void LoadXLocalToReg(const __ubuf__ void* srcAddr, Reg::RegTensor<U>& dstReg,
                                       Reg::MaskReg& preg, Reg::AddrReg& offset)
{
    if constexpr (IsSameType<T, half>::value) {
        Reg::RegTensor<half> regfp16;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(regfp16, (__ubuf__ half*)srcAddr, offset);
        Reg::Cast<float, half, CASTB2TOB4>(dstReg, regfp16, preg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        Reg::RegTensor<bfloat16_t> regBf16;
        Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(regBf16, (__ubuf__ bfloat16_t*)srcAddr,
                                                                             offset);
        Reg::Cast<float, bfloat16_t, CASTB2TOB4>(dstReg, regBf16, preg);
    } else {
        Reg::LoadAlign(dstReg, (__ubuf__ float*)srcAddr, offset);
    }
}

} // namespace PoolCommon

#endif // ADAPTIVE_POOL_DATA_MOVE_H_
