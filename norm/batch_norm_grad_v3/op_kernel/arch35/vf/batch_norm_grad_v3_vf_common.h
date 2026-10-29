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
 * \file batch_norm_grad_v3_vf_common.h
 * \brief Shared SIMD VF callee helpers for batch_norm_grad_v3 (Ascend 950,
 * arch35).
 */

#ifndef BATCH_NORM_GRAD_V3_VF_COMMON_H_
#define BATCH_NORM_GRAD_V3_VF_COMMON_H_

#include "../batch_norm_grad_v3_common.h"
#include "kernel_operator.h"

namespace BatchNormGradV3 {
using namespace AscendC;

/* !
 * \brief UB 内二分累加：binaryAddAddr 上按 VL_FP32 分块的两两相加，最后归约出 1
 * 个元素。
 *
 * 由 recompute_split_r0 的 __simd_vf__ 体内调用的 __simd_callee__ 自由函数。
 */
__simd_callee__ inline void BinaryAdd(Reg::RegTensor<float>& rst, __ubuf__ float* binaryAddAddr, uint16_t binaryAddLoop,
                                      uint16_t binaryAddKLoop, uint32_t binaryAddLastNum)
{
    Reg::RegTensor<float> binaryAddQ1;
    Reg::RegTensor<float> binaryAddR1;
    Reg::RegTensor<float> sum;
    Reg::MaskReg pregMain = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    uint16_t curBinaryAddLoop = binaryAddLoop;
    for (uint16_t i = 0; i < binaryAddKLoop; i++) {
        curBinaryAddLoop = curBinaryAddLoop / BatchNormGradV3::TWO;
        for (uint16_t j = 0; j < curBinaryAddLoop; j++) {
            AscendC::Reg::AddrReg arOff0 = AscendC::Reg::CreateAddrReg<float>(j, VL_FP32);
            Reg::LoadAlign(binaryAddQ1, (__ubuf__ float*)binaryAddAddr, arOff0);
            Reg::LoadAlign(binaryAddR1,
                           ((__ubuf__ float*)binaryAddAddr + static_cast<uint32_t>((j + curBinaryAddLoop) * VL_FP32)));
            Reg::Add(binaryAddQ1, binaryAddQ1, binaryAddR1, pregMain);
            AscendC::Reg::AddrReg arOff1 = AscendC::Reg::CreateAddrReg<float>(j, VL_FP32);
            Reg::StoreAlign(((__ubuf__ float*)binaryAddAddr), binaryAddQ1, arOff1, pregMain);
        }
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }
    uint32_t sreg2 = binaryAddLastNum;
    Reg::MaskReg pregLast = Reg::UpdateMask<float>(sreg2);
    Reg::LoadAlign(sum, ((__ubuf__ float*)binaryAddAddr));
    Reg::Reduce<AscendC::Reg::ReduceType::SUM>(rst, sum, pregLast);
}

} // namespace BatchNormGradV3
#endif // BATCH_NORM_GRAD_V3_VF_COMMON_H_
