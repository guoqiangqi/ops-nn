/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef BATCH_NORM_GRAD_V3_RC_PACKED_REGBASE_H
#define BATCH_NORM_GRAD_V3_RC_PACKED_REGBASE_H

#include "batch_norm_grad_v3_common.h"

namespace BatchNormGradV3 {
// Process one packed group. Padding lanes are zero before the full-vector reduction.
template <typename DY_TYPE, bool FOLD>
__simd_callee__ inline void ProcessPackedInputGroup(__ubuf__ DY_TYPE* dy, __ubuf__ DY_TYPE* x, __ubuf__ float* beta,
                                                    __ubuf__ float* gamma, Reg::RegTensor<float>& meanReg,
                                                    Reg::RegTensor<float>& rstdReg, Reg::MaskReg& valid,
                                                    Reg::MaskReg& all)
{
    Reg::RegTensor<float> dyReg;
    Reg::RegTensor<float> xReg;
    Reg::RegTensor<float> prior;
    if constexpr (IsSameType<DY_TYPE, half>::value || IsSameType<DY_TYPE, bfloat16_t>::value) {
        Reg::RegTensor<DY_TYPE> dyB16Reg;
        Reg::RegTensor<DY_TYPE> xB16Reg;
        Reg::LoadAlign<DY_TYPE, Reg::LoadDist::DIST_UNPACK_B16>(dyB16Reg, dy);
        Reg::LoadAlign<DY_TYPE, Reg::LoadDist::DIST_UNPACK_B16>(xB16Reg, x);
        Reg::Cast<float, DY_TYPE, castTraitB162B32>(dyReg, dyB16Reg, valid);
        Reg::Cast<float, DY_TYPE, castTraitB162B32>(xReg, xB16Reg, valid);
    } else {
        Reg::LoadAlign(dyReg, dy);
        Reg::LoadAlign(xReg, x);
    }
    Reg::Sub<float, Reg::MaskMergeMode::ZEROING>(xReg, xReg, meanReg, valid);
    Reg::Mul<float, Reg::MaskMergeMode::ZEROING>(xReg, xReg, dyReg, valid);
    Reg::Mul<float, Reg::MaskMergeMode::ZEROING>(xReg, xReg, rstdReg, valid);
    Reg::Muls<float, float, Reg::MaskMergeMode::ZEROING>(dyReg, dyReg, 1.0f, valid);
    if constexpr (FOLD) {
        Reg::LoadAlign(prior, beta);
        Reg::Add(dyReg, dyReg, prior, all);
        Reg::LoadAlign(prior, gamma);
        Reg::Add(xReg, xReg, prior, all);
    }
    Reg::StoreAlign(beta, dyReg, all);
    Reg::StoreAlign(gamma, xReg, all);
}

// Keep the full groups and the optional tail in the same VF without runtime branches.
template <typename DY_TYPE, bool FOLD>
__simd_vf__ inline void PackedInputsVF(__ubuf__ DY_TYPE* dy, __ubuf__ DY_TYPE* x, __ubuf__ float* mean,
                                       __ubuf__ float* rstd, __ubuf__ float* beta, __ubuf__ float* gamma,
                                       uint32_t inputStride, uint32_t lanes, uint16_t fullGroups, uint16_t tailGroups,
                                       uint32_t tailElements)
{
    Reg::RegTensor<float> meanReg;
    Reg::RegTensor<float> rstdReg;
    Reg::MaskReg all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::LoadAlign(meanReg, mean);
    Reg::LoadAlign(rstdReg, rstd);
    uint32_t fullCount = lanes;
    Reg::MaskReg full = Reg::UpdateMask<float>(fullCount);
    for (uint16_t group = 0; group < fullGroups; ++group) {
        ProcessPackedInputGroup<DY_TYPE, FOLD>(dy + group * inputStride, x + group * inputStride,
                                               beta + group * VL_FP32, gamma + group * VL_FP32, meanReg, rstdReg, full,
                                               all);
    }
    uint32_t tailCount = tailElements;
    Reg::MaskReg tail = Reg::UpdateMask<float>(tailCount);
    for (uint16_t tailGroup = 0; tailGroup < tailGroups; ++tailGroup) {
        ProcessPackedInputGroup<DY_TYPE, FOLD>(dy + fullGroups * inputStride, x + fullGroups * inputStride,
                                               beta + fullGroups * VL_FP32, gamma + fullGroups * VL_FP32, meanReg,
                                               rstdReg, tail, all);
    }
}

// Fold the rows within each vector in the same binary order as the packed layout.
__simd_vf__ inline void PackedFinalizeVF(__ubuf__ float* output, __ubuf__ float* input, uint32_t channels,
                                         uint16_t rowsPerGroup)
{
    Reg::RegTensor<float> sumReg;
    Reg::RegTensor<int32_t> sequence;
    Reg::RegTensor<uint32_t> index;
    Reg::RegTensor<float> right;
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    Reg::LoadAlign(sumReg, input);
    Reg::Arange(sequence, 0);
    for (uint16_t halfRows = rowsPerGroup / 2; halfRows != 0; halfRows /= 2) {
        uint32_t count = halfRows * channels;
        Reg::MaskReg valid = Reg::UpdateMask<float>(count);
        Reg::Adds<uint32_t, uint32_t, Reg::MaskMergeMode::ZEROING>(
            index, reinterpret_cast<Reg::RegTensor<uint32_t>&>(sequence), halfRows * channels, valid);
        Reg::Gather(right, sumReg, index);
        Reg::Add<float, Reg::MaskMergeMode::ZEROING>(sumReg, sumReg, right, valid);
    }
    uint32_t count = channels;
    Reg::MaskReg valid = Reg::UpdateMask<float>(count);
    Reg::StoreAlign(output, sumReg, valid);
}
} // namespace BatchNormGradV3
#endif // BATCH_NORM_GRAD_V3_RC_PACKED_REGBASE_H
