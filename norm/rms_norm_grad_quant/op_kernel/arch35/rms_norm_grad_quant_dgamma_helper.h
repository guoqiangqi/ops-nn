/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
 * FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
 * for the full text of the License.
 */

/*!
 * \file rms_norm_grad_quant_dgamma_helper.h
 * \brief RmsNormGrad regbase dgamma helper file
 */
#ifndef RMS_NORM_GRAD_DGAMMA_QUANT_HELPER_H
#define RMS_NORM_GRAD_DGAMMA_QUANT_HELPER_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "rms_norm_grad_quant_common.h"
namespace RmsNormGradQuant {
using namespace AscendC;
using AscendC::Reg::Add;
using AscendC::Reg::CreateMask;
using AscendC::Reg::LoadDist;
using AscendC::Reg::MaskPattern;
using AscendC::Reg::MaskReg;
using AscendC::Reg::MemType;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreDist;
using AscendC::Reg::UpdateMask;

// 二分累加档位常量 REDUCEBY8ELENUM / REDUCEBY4ELENUM / REDUCEBY2ELENUM /
// REDUCEBY1ELENUM / COMPRESSBY8ELENUM 与被 VF 体调用的 CalcMulRes /
// reduceSumCompressedBy1/2/4/8 / reduceSumCompressedBy8WithOutPad /
// reduceSumCompressedBy8WithPad 已分别迁至 rms_norm_grad_quant_common.h 与
// vf/rms_norm_grad_quant_vf.h（__simd_callee__）。

constexpr int32_t RESERVESIZE = 32;

__aicore__ inline int64_t CEIL_DIV(int64_t x, int64_t y) { return (y > 0) ? (x + y - 1) / y : 0; }

__aicore__ inline uint32_t BLOCK_ALIGN(uint32_t x, uint32_t blockSize)
{
    return (blockSize > 0) ? (x + blockSize - 1) / blockSize * blockSize : 0;
}

__simd_vf__ inline void RmsNormGradQuantUpdateCacheVF(__ubuf__ float* dstBase, __ubuf__ float* srcAddr, int64_t cacheID,
                                                      int64_t count, uint16_t innerLoopTimes, uint32_t innerLoopStride)
{
    __ubuf__ float* cah = dstBase + cacheID * count;
    uint32_t sreg = static_cast<uint32_t>(count);
    AscendC::Reg::RegTensor<float> aReg, bReg;
    AscendC::Reg::MaskReg pMask;
    pMask = AscendC::Reg::UpdateMask<float>(sreg);
    LoadAlign(aReg, srcAddr);
    for (uint16_t j = 0; j < innerLoopTimes; ++j) {
        AscendC::Reg::AddrReg arOff0 = AscendC::Reg::CreateAddrReg<float>(j, innerLoopStride);
        LoadAlign(bReg, dstBase, arOff0);
        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
    }
    StoreAlign((__ubuf__ float*)cah, aReg, pMask);
}

__aicore__ inline void UpdateCache(const AscendC::LocalTensor<float>& dstTensor, __ubuf__ float* srcAddr,
                                   const int64_t cacheID, const int64_t count)
{
    // UpdateCache
    uint16_t innerLoopTimes = cacheID;
    uint32_t innerLoopStride = count;
    __ubuf__ float* dstBase = (__ubuf__ float*)dstTensor.GetPhyAddr();
    asc_vf_call<RmsNormGradQuantUpdateCacheVF>(dstBase, srcAddr, cacheID, count, innerLoopTimes, innerLoopStride);
}

__aicore__ inline int64_t GetCacheID(const int64_t idx) { return ScalarGetCountOfValue<1>(idx ^ (idx + 1)) - 1; }
} // namespace RmsNormGradQuant
#endif // RMS_NORM_GRAD_REGBASE_DGAMMA_H
