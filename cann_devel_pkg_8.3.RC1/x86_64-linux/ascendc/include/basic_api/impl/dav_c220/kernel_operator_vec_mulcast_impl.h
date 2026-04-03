/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file kernel_operator_vec_mulcast_impl.h
 * \brief
 */
#ifndef ASCENDC_MODULE_OPERATOR_VEC_MULCAST_IMPL_H
#define ASCENDC_MODULE_OPERATOR_VEC_MULCAST_IMPL_H
#include "kernel_tensor.h"
#include "kernel_struct_binary.h"
#if ASCENDC_CPU_DEBUG
#include "kernel_check.h"
#endif

#pragma begin_pipe(V)
namespace AscendC {

template <typename T, typename U>
__aicore__ inline void MulCastIntrinsicsImpl(const LocalTensor<T> &dstLocal, const LocalTensor<U> &src0Local,
    const LocalTensor<U> &src1Local, const uint8_t repeatTime, const BinaryRepeatParams &repeatParams)
{
    if constexpr (IsSameType<PrimT<T>, int8_t>::value) {
        vmulconv_f162s8((__ubuf__ int8_t *)dstLocal.GetPhyAddr(), (__ubuf__ half *)src0Local.GetPhyAddr(),
            (__ubuf__ half *)src1Local.GetPhyAddr(), repeatTime, repeatParams.dstBlkStride, repeatParams.src0BlkStride,
            repeatParams.src1BlkStride, repeatParams.dstRepStride, repeatParams.src0RepStride,
            repeatParams.src1RepStride);
    } else {
        vmulconv_f162u8((__ubuf__ uint8_t *)dstLocal.GetPhyAddr(), (__ubuf__ half *)src0Local.GetPhyAddr(),
            (__ubuf__ half *)src1Local.GetPhyAddr(), repeatTime, repeatParams.dstBlkStride, repeatParams.src0BlkStride,
            repeatParams.src1BlkStride, repeatParams.dstRepStride, repeatParams.src0RepStride,
            repeatParams.src1RepStride);
    }
}

template <typename T, typename U>
__aicore__ inline void MulCastCalc(const LocalTensor<T> &dstLocal, const LocalTensor<U> &src0Local,
    const LocalTensor<U> &src1Local, uint64_t mask, const uint8_t repeatTime, const BinaryRepeatParams &repeatParams)
{
    if ASCEND_IS_AIV {
        AscendCUtils::SetMask<PrimT<U>>(mask);
        MulCastIntrinsicsImpl(dstLocal, src0Local, src1Local, repeatTime, repeatParams);
    }
}

template <typename T, typename U>
__aicore__ inline void MulCastCalc(const LocalTensor<T> &dstLocal, const LocalTensor<U> &src0Local,
    const LocalTensor<U> &src1Local, uint64_t mask[], const uint8_t repeatTime,
    const BinaryRepeatParams &repeatParams)
{
    if ASCEND_IS_AIV {
        AscendCUtils::SetMask<PrimT<T>>(mask[1], mask[0]);
        MulCastIntrinsicsImpl(dstLocal, src0Local, src1Local, repeatTime, repeatParams);
    }
}

template <typename T, typename U>
__aicore__ inline void MulCastCalc(const LocalTensor<T> &dstLocal, const LocalTensor<U> &src0Local,
    const LocalTensor<U> &src1Local, uint32_t calCount)
{
    ASCENDC_ASSERT((SupportType<PrimT<U>, half>() && SupportType<PrimT<T>, int8_t, uint8_t>()), {KERNEL_LOG(KERNEL_ERROR, "Failed "
        "to check dtype in MulCast, current api support dtype combination is src: half, dst: int8_t / uint8_t");});
    if ASCEND_IS_AIV {
        BinaryRepeatParams repeatParams;
        repeatParams.dstRepStride = HALF_DEFAULT_REPEAT_STRIDE;
        set_mask_count();
        set_vector_mask(0, calCount);
        MulCastIntrinsicsImpl(dstLocal, src0Local, src1Local, 1, repeatParams);
        set_mask_norm();
        ResetMask();
    }
}
} // namespace AscendC
#pragma end_pipe
#endif // ASCENDC_MODULE_OPERATOR_VEC_MULCAST_IMPL_H