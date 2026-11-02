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
 * \file batch_norm_welford_vf.h
 * \brief SIMD VF functions for BatchNormWelford (Ascend 950, arch35).
 */

#ifndef BATCH_NORM_WELFORD_VF_H_
#define BATCH_NORM_WELFORD_VF_H_

#include "batch_norm_vf_common.h"
#include "kernel_operator.h"

namespace BatchNormOps {
using namespace AscendC;

using AscendC::Reg::Cast;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::LoadDist;
using AscendC::Reg::MaskMergeMode;
using AscendC::Reg::MaskReg;
using AscendC::Reg::Reduce;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreAlign;
using AscendC::Reg::StoreDist;

/* !
 * \brief VF body of BatchNormWelford::CalculateRunningMeanAndVar：
 *        running mean/var 动量更新。
 */

/* !
 * \brief VF body of BatchNormWelford::VFWelfordParallelUpdateWithInit：
 *        首轮 Welford 更新（mean/var 清零后累加）。
 */

/* !
 * \brief VF body of BatchNormWelford::VFWelfordParallelUpdate：Welford
 * 并行更新。
 */

/* !
 * \brief VF body of
 * BatchNormWelford::VFWelfordParallelFinalizeAlign（对齐场景）： finalize_mean
 * = sum(mean) / parallel_N；M2 修正后二分累加求 var 与 rstd。
 */

/* !
 * \brief VF body of
 * BatchNormWelford::VFWelfordParallelFinalizeNonAlignSituation1 （非对齐场景
 * 1：welford 整块 >= 二分累加整块）。
 */

/* !
 * \brief VF body of
 * BatchNormWelford::VFWelfordParallelFinalizeNonAlignSituation2 （非对齐场景
 * 2：welford 整块 < 二分累加整块，且 <= 二分累加尾块向上对齐）。
 */

/* !
 * \brief VF body of
 * BatchNormWelford::VFWelfordParallelFinalizeNonAlignSituation3 （非对齐场景
 * 3：welford 整块 < 二分累加整块，且 > 二分累加尾块向上对齐）。
 */

/* !
 * \brief VF body of BatchNormWelford::VFNormalize：
 *        y = (x - mean) * rstd * gamma + beta（mean/rstd/gamma/beta 按 i
 * 广播）。
 */
template <typename T1, typename T2>
__simd_vf__ inline void WelfordNormalizeVF(__ubuf__ T1* xLocal, __ubuf__ T2* gammaLocal, __ubuf__ T2* betaLocal,
                                           __ubuf__ float* meanLocal, __ubuf__ float* rstdLocal, __ubuf__ T1* yLocal,
                                           int64_t i, uint16_t loopCount, int32_t reduceCount)
{
    RegTensor<float> x;
    RegTensor<float> gamma;
    RegTensor<float> beta;
    RegTensor<float> mean;
    RegTensor<float> rstd;
    RegTensor<float> y;

    MaskReg pregLoop;
    LoadAlign<float, LoadDist::DIST_BRC_B32>(rstd, rstdLocal + i);
    LoadAlign<float, LoadDist::DIST_BRC_B32>(mean, meanLocal + i);
    MaskReg pregMain = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    LoadTwoTensorForDtypeTBrc<T2>(gamma, beta, gammaLocal, betaLocal, pregMain, pregMain, i, i);
    uint32_t sreg0 = reduceCount;
    for (uint16_t j = 0; j < loopCount; j++) {
        pregLoop = AscendC::Reg::UpdateMask<float>(sreg0);
        // norm
        LoadTensorForDtypeT<T1>(x, xLocal, pregLoop, static_cast<uint32_t>(j * VL_FP32));
        Sub(x, x, mean, pregLoop);
        Mul(x, x, rstd, pregLoop);
        Mul(x, x, gamma, pregLoop);
        Add(y, x, beta, pregLoop);

        if constexpr (IsSameType<T1, half>::value) {
            RegTensor<half> yFp16;
            Cast<half, float, castTraitB322B16>(yFp16, y, pregLoop);
            AscendC::Reg::AddrReg arOff0 = AscendC::Reg::CreateAddrReg<half>(j, VL_FP32);
            StoreAlign<half, StoreDist::DIST_PACK_B32>(((__ubuf__ half*)yLocal), yFp16, arOff0, pregLoop);

        } else if constexpr (IsSameType<T1, bfloat16_t>::value) {
            RegTensor<bfloat16_t> xBf16;
            Cast<bfloat16_t, float, castTraitB322B16>(xBf16, y, pregLoop);
            AscendC::Reg::AddrReg arOff1 = AscendC::Reg::CreateAddrReg<bfloat16_t>(j, VL_FP32);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(((__ubuf__ bfloat16_t*)yLocal), xBf16, arOff1, pregLoop);

        } else {
            AscendC::Reg::AddrReg arOff2 = AscendC::Reg::CreateAddrReg<float>(j, VL_FP32);
            StoreAlign(((__ubuf__ float*)yLocal), y, arOff2, pregLoop);
        }
    }
}

} // namespace BatchNormOps
#endif // BATCH_NORM_WELFORD_VF_H_
