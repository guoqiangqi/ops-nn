/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file group_norm_grad_common.h
 * \brief
 */
#ifndef GROUP_NORM_GRAD_COMMON_H
#define GROUP_NORM_GRAD_COMMON_H
#pragma once

#include "kernel_operator.h"
#include "op_kernel/platform_util.h"
#include "../../norm_common/reduce_common_regbase.h"
#include "vf/group_norm_grad_vf.h"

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
using namespace NormCommon;
using namespace NormCommon::NormCommonRegbase;

constexpr int DOUBLE_BUFFER = 2;
constexpr int TRIPLE_BUFFER = 3;

__aicore__ inline constexpr uint32_t GetVRegSize() { return Ops::Base::GetVRegSize(); }

__aicore__ inline constexpr uint32_t GetUbBlockSize() { return Ops::Base::GetUbBlockSize(); }

template <typename T>
__aicore__ inline void VFCastFloat2T(const __ubuf__ T* ubAddrOut, const __ubuf__ float* ubAddrIn, const uint32_t length,
                                     const uint32_t vecLen)
{
    uint16_t loopCnt = CeilDiv(length, vecLen);
    __ubuf__ T* dstAddr = (__ubuf__ T*)ubAddrOut;
    __ubuf__ float* srcAddr = (__ubuf__ float*)ubAddrIn;
    asc_vf_call<GroupNormGradCastFloat2TVF<T>>(dstAddr, srcAddr, length, vecLen, loopCnt);
}

/*
  dbeta = reduceSum(dy)
  dgamma = reduceSum(dy * x)
*/
template <typename T>
__aicore__ inline void VFComputeDbetaDs(const LocalTensor<T>& x, const LocalTensor<T>& dy,
                                        const LocalTensor<float>& dbeta, const LocalTensor<float>& dgamma,
                                        uint32_t eleNumPerC, uint32_t vecLen, uint32_t storeBaseOffset,
                                        uint16_t loopCount)
{
    __ubuf__ T* ubX = (__ubuf__ T*)x.GetPhyAddr();
    __ubuf__ T* ubDy = (__ubuf__ T*)dy.GetPhyAddr();
    __ubuf__ float* ubDbeta = (__ubuf__ float*)dbeta.GetPhyAddr();
    __ubuf__ float* ubDgamma = (__ubuf__ float*)dgamma.GetPhyAddr();
    uint16_t repeatTimes = CeilDiv(eleNumPerC, vecLen);
    asc_vf_call<GroupNormGradComputeDbetaDsVF<T>>(ubX, ubDy, ubDbeta, ubDgamma, eleNumPerC, vecLen, storeBaseOffset,
                                                  loopCount, repeatTimes);
}

/*
  ubAddrOut = cast(ubAddrIn)
*/
template <typename T>
__aicore__ inline void VFCastT2Float(const __ubuf__ float* ubAddrOut, const __ubuf__ T* ubAddrIn, const uint32_t length,
                                     const uint32_t vecLen)
{
    uint16_t loopCnt = CeilDiv(length, vecLen);
    __ubuf__ float* dstAddr = (__ubuf__ float*)ubAddrOut;
    __ubuf__ T* srcAddr = (__ubuf__ T*)ubAddrIn;
    asc_vf_call<GroupNormGradCastT2FloatVF<T>>(dstAddr, srcAddr, length, vecLen, loopCnt);
}

template <typename U>
__aicore__ inline void UpdateCacheStage2Mode2(const LocalTensor<U>& dstTensor, const LocalTensor<U>& srcTensor,
                                              const int64_t cacheId, const int64_t stride, const int64_t count)
{
    uint16_t outerLoopTimes = CeilDiv(static_cast<int64_t>(count * sizeof(U)), static_cast<int64_t>(GetVRegSize()));
    uint16_t innerLoopTimes = cacheId;
    uint32_t outerLoopStride = GetVRegSize() / sizeof(U);
    uint32_t innerLoopStride = stride;
    __ubuf__ U* dst = (__ubuf__ U*)dstTensor.GetPhyAddr();
    __ubuf__ U* cache = (__ubuf__ U*)dstTensor.GetPhyAddr() + cacheId * stride;
    __ubuf__ U* src = (__ubuf__ U*)srcTensor.GetPhyAddr();
    asc_vf_call<GroupNormGradUpdateCacheStage2Mode2VF<U>>(dst, cache, src, outerLoopTimes, innerLoopTimes,
                                                          outerLoopStride, innerLoopStride,
                                                          static_cast<uint32_t>(count));
}

__aicore__ inline int64_t GetCacheId(const int64_t idx) { return ScalarGetCountOfValue<1>(idx ^ (idx + 1)) - 1; }
} // namespace GroupNormGrad
#endif
