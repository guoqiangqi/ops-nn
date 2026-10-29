/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file layer_norm_grad_v3_vf.h
 * \brief Register-level SIMD VF functions (__simd_vf__) for LayerNormGradV3 on Ascend 950.
 *
 * VF bodies for layer_norm_grad_v3_base.h / layer_norm_grad_v3_transpose_backward_impl.h /
 * layer_norm_grad_v3_transpose_gamma_beta_impl.h. The __aicore__ entry functions keep their
 * names and signatures and launch these VF bodies via asc_vf_call.
 */

#ifndef LAYER_NORM_GRAD_V3_VF_H
#define LAYER_NORM_GRAD_V3_VF_H

#include "kernel_operator.h"

namespace LayerNormGradV3 {
using namespace AscendC;
using AscendC::Reg::Cast;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::LoadDist;
using AscendC::Reg::MaskReg;
using AscendC::Reg::Move;
using AscendC::Reg::MulAddDst;
using AscendC::Reg::Neg;
using AscendC::Reg::Reduce;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreAlign;
using AscendC::Reg::StoreDist;
using AscendC::Reg::UpdateMask;

// cast traits for LayerNormGradV3 VF functions (equivalent to castTraitB162B32 / castTraitB322B16 in
// layer_norm_grad_v3_base.h; renamed to avoid redefinition when both headers are included in one TU)
constexpr static AscendC::Reg::CastTrait castTraitLngv3B162B32 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

constexpr static AscendC::Reg::CastTrait castTraitLngv3B322B16 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

// Only called inside __simd_vf__ VF bodies; free-function variant of
// LayerNormGradV3Base::StoreTensorForDtypeT (the __aicore__ class member is kept untouched).
template <typename T>
__simd_callee__ inline void StoreTensorForDtypeTVf(__ubuf__ T* dst, AscendC::Reg::RegTensor<float>& src,
                                                   AscendC::Reg::MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T, float>::value) {
        StoreAlign<T, AscendC::Reg::StoreDist::DIST_NORM>(dst + offset, src, preg);
    } else {
        AscendC::Reg::RegTensor<T> xFp16;
        Cast<T, float, castTraitLngv3B322B16>(xFp16, src, preg);
        StoreAlign<T, AscendC::Reg::StoreDist::DIST_PACK_B32>(dst + offset, xFp16, preg);
    }
}

// Only called inside __simd_vf__ VF bodies; free-function variant of
// LayerNormGradV3Base::LoadTensorForDtypeT (the __aicore__ class member is kept untouched).
template <typename T>
__simd_callee__ inline void LoadTensorForDtypeTVf(const __ubuf__ T* src, AscendC::Reg::RegTensor<float>& dst,
                                                  AscendC::Reg::MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T, float>::value) {
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(dst, (__ubuf__ float*)src + offset);
    } else {
        AscendC::Reg::RegTensor<T> tmpReg;
        LoadAlign<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(tmpReg, (__ubuf__ T*)src + offset);
        Cast<float, T, castTraitLngv3B162B32>(dst, tmpReg, preg);
    }
}

// ======================= layer_norm_grad_v3_base.h =======================

// ======================= layer_norm_grad_v3_transpose_backward_impl.h =======================

// ======================= layer_norm_grad_v3_transpose_gamma_beta_impl.h =======================

} // namespace LayerNormGradV3

#endif // LAYER_NORM_GRAD_V3_VF_H
