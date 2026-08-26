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
 * \file adaptive_pool_reduce.h
 * \brief Sum reduction and transpose helpers for adaptive pool big kernel
 */
#ifndef ADAPTIVE_POOL_REDUCE_H_
#define ADAPTIVE_POOL_REDUCE_H_

#include "kernel_operator.h"
#include "pool_utils/arch35/adaptive/adaptive_pool_data_move.h"
#include "pool_utils/arch35/data_move/pool_sync.h"

namespace PoolCommon {

using namespace AscendC;

/*!
 * \brief Accumulate running sum: res += load(offset), with VEC load/store barrier
 * \tparam U Value type
 * \param res Accumulator register (modified in place)
 * \param storeLocalAddr UB address of stored partial sums
 * \param offset Element offset
 */
template <typename U>
__aicore__ inline void UpdateSum(MicroAPI::RegTensor<U>& res, const __ubuf__ U* storeLocalAddr, int32_t offset)
{
    MicroAPI::MaskReg pregOne = MicroAPI::CreateMask<U, MicroAPI::MaskPattern::VL1>();
    MicroAPI::RegTensor<U> lastRes;

    LoadOneValue<U>(storeLocalAddr, lastRes, pregOne, offset);

    MicroAPI::Add(res, res, lastRes, pregOne);
    MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_LOAD, MicroAPI::MemType::VEC_STORE>();
}

/*!
 * \brief Compute element-wise sum over xLocal and optionally accumulate across splits
 * \tparam SPLIT_MODE Non-zero to accumulate partial sums across splits
 * \tparam T Storage type in xLocal
 * \tparam U Compute/register type
 * \param xLocal Input LocalTensor
 * \param storeAddUB UB buffer for cross-split accumulation
 * \param dataCount Number of elements to sum
 */
template <int32_t SPLIT_MODE, typename T, typename U>
__aicore__ inline void ComputeSumCommon(LocalTensor<T> xLocal, TBuf<QuePosition::VECCALC>& storeAddUB,
                                        int64_t dataCount)
{
    LocalTensor<U> storeAddLocal = storeAddUB.template Get<U>();
    __ubuf__ T* xLocalAddr = (__ubuf__ T*)xLocal.GetPhyAddr();
    __ubuf__ U* storeLocalAddr = (__ubuf__ U*)storeAddLocal.GetPhyAddr();

    uint32_t repeatCount = platform::GetVRegSize() / sizeof(U);
    uint16_t repeatTimes = ops::CeilDiv(static_cast<uint32_t>(dataCount), repeatCount);
    uint32_t dataCount_ = dataCount;

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<U> vd0;
        MicroAPI::RegTensor<U> vd1;
        MicroAPI::RegTensor<U> res;
        MicroAPI::MaskReg sumMask = MicroAPI::CreateMask<U, MicroAPI::MaskPattern::VL1>();
        MicroAPI::Duplicate(res, static_cast<U>(0));
        for (uint16_t i = 0; i < repeatTimes; i++) {
            MicroAPI::MaskReg p0 = MicroAPI::UpdateMask<U>(dataCount_);
            MicroAPI::AddrReg offset = MicroAPI::CreateAddrReg<T>(i, repeatCount);
            LoadXLocalToReg<T, U>(xLocalAddr, vd0, p0, offset);
            MicroAPI::ReduceSum(vd1, vd0, p0);
            MicroAPI::Add(res, res, vd1, sumMask);
        }
        if constexpr (SPLIT_MODE != 0) {
            UpdateSum<U>(res, storeLocalAddr, 0);
        }
        StoreOneValue<U, U>(storeLocalAddr, res, sumMask, 0);
    }
}

/*!
 * \brief Transpose input from inputQue to transQue, dispatching by element size
 * \tparam KernelT Kernel type providing TransposeB32/TransposeB16
 * \tparam T Element type
 * \tparam INPUT_QUEUE_DEPTH Queue depth of inputQue, deduced from the caller's TQue type
 * \tparam TRANS_QUEUE_DEPTH Queue depth of transQue, deduced from the caller's TQue type
 * \param kernel Kernel instance
 * \param inputQue Input queue
 * \param transQue Output queue
 * \param rowNum Row count for transpose
 * \param colNum Column count for transpose
 */
template <typename KernelT, typename T, int32_t INPUT_QUEUE_DEPTH, int32_t TRANS_QUEUE_DEPTH>
__aicore__ inline void TransInputCommon(KernelT& kernel, TQue<QuePosition::VECIN, INPUT_QUEUE_DEPTH>& inputQue,
                                        TQue<QuePosition::VECOUT, TRANS_QUEUE_DEPTH>& transQue, uint32_t rowNum,
                                        uint32_t colNum)
{
    LocalTensor<T> srcLocal = inputQue.template DeQue<T>();
    LocalTensor<T> dstLocal = transQue.template AllocTensor<T>();

    if constexpr (IsSameType<T, float>::value) {
        kernel.template TransposeB32<T>(dstLocal, srcLocal, rowNum, colNum);
    } else {
        kernel.TransposeB16(dstLocal, srcLocal, rowNum, colNum);
    }

    SyncVectorToScalar();

    inputQue.FreeTensor(srcLocal);
    transQue.EnQue(dstLocal);
}

} // namespace PoolCommon

#endif // ADAPTIVE_POOL_REDUCE_H_
