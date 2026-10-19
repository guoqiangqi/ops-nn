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

#include "batch_norm_grad_v3_ra_split_r_regbase.h"
#include "batch_norm_grad_v3_rc_packed_common.h"

namespace BatchNormGradV3 {
// Only the channel parameters are broadcast. Input and output retain dense RC order.
template <typename DY_TYPE, typename WEIGHT_TYPE, uint32_t MODE, bool BYPASS_DX_L2, bool RECENT_READ>
template <typename T>
__aicore__ inline void BatchNormGradV3RASplitR<DY_TYPE, WEIGHT_TYPE, MODE, BYPASS_DX_L2, RECENT_READ>::CopyChannel(
    const LocalTensor<T>& dst, const GlobalTensor<T>& src, const DataCopyExtParams& copy,
    const DataCopyPadExtParams<T>& pad)
{
    if constexpr (MODE == MODE_PACKED) {
        PackedCopyChannel(dst, src, tilingData_->aDim, packedK_);
    } else {
        DataCopyPad(dst, src, copy, pad);
    }
}

template <typename DY_TYPE, typename WEIGHT_TYPE, uint32_t MODE, bool BYPASS_DX_L2, bool RECENT_READ>
__aicore__ inline void BatchNormGradV3RASplitR<DY_TYPE, WEIGHT_TYPE, MODE, BYPASS_DX_L2, RECENT_READ>::PackedLoadInputs(
    int64_t offset, uint32_t rows)
{
    LocalTensor<DY_TYPE> dy = dyInQue_.template AllocTensor<DY_TYPE>();
    LocalTensor<DY_TYPE> x = xInQue_.template AllocTensor<DY_TYPE>();
    bool dense = PackedInputStride(tilingData_->aDim) == PackedLanes(tilingData_->aDim);
    PackedCopyInput(dy, dyGm_[offset], rows, tilingData_->aDim, packedK_, dense);
    PackedCopyInput(x, xGm_[offset], rows, tilingData_->aDim, packedK_, dense);
    dyInQue_.EnQue(dy);
    xInQue_.EnQue(x);
}

template <typename DY_TYPE, typename WEIGHT_TYPE, uint32_t MODE, bool BYPASS_DX_L2, bool RECENT_READ>
__aicore__ inline void BatchNormGradV3RASplitR<DY_TYPE, WEIGHT_TYPE, MODE, BYPASS_DX_L2, RECENT_READ>::PackedStoreDx(
    int64_t offset, uint32_t rows)
{
    LocalTensor<DY_TYPE> dx = dxOutQue_.template DeQue<DY_TYPE>();
    if ((outputMask_ & OUTPUT_MASK_DX) != OUTPUT_MASK_NONE) {
        PackedCopyOutput(dxGm_[offset], dx, rows, tilingData_->aDim, packedK_);
    }
    dxOutQue_.FreeTensor(dx);
}

template <typename DY_TYPE, typename WEIGHT_TYPE, uint32_t MODE, bool BYPASS_DX_L2, bool RECENT_READ>
template <bool FOLD>
__aicore__ inline void BatchNormGradV3RASplitR<DY_TYPE, WEIGHT_TYPE, MODE, BYPASS_DX_L2, RECENT_READ>::PackedInputs(
    int64_t rows, const LocalTensor<DY_TYPE>& dy, const LocalTensor<DY_TYPE>& x)
{
    uint32_t lanes = packedK_ * tilingData_->aDim;
    uint32_t inputStride = PackedInputStride(tilingData_->aDim);
    uint16_t groups = PackedRows(rows);
    uint32_t elements = rows * tilingData_->aDim;
    __ubuf__ DY_TYPE* dyAddr = (__ubuf__ DY_TYPE*)dy.GetPhyAddr();
    __ubuf__ DY_TYPE* xAddr = (__ubuf__ DY_TYPE*)x.GetPhyAddr();
    __ubuf__ float* mean = (__ubuf__ float*)meanTensor_.GetPhyAddr();
    __ubuf__ float* rstd = (__ubuf__ float*)rstdTensor_.GetPhyAddr();
    __ubuf__ float* beta = (__ubuf__ float*)dyMainTensor_.GetPhyAddr();
    __ubuf__ float* gamma = (__ubuf__ float*)xMainTensor_.GetPhyAddr();
    __VEC_SCOPE__
    {
        Reg::RegTensor<float> dyReg, xReg, meanReg, rstdReg, prior;
        Reg::MaskReg all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::LoadAlign(meanReg, mean);
        Reg::LoadAlign(rstdReg, rstd);
        for (uint16_t g = 0; g < groups; ++g) {
            uint32_t remaining = elements - g * lanes;
            uint32_t count = remaining < lanes ? remaining : lanes;
            Reg::MaskReg valid = Reg::UpdateMask<float>(count);
            uint32_t offset = g * VL_FP32;
            LoadOneTensor<DY_TYPE>(dyAddr, dyReg, valid, g * inputStride);
            LoadOneTensor<DY_TYPE>(xAddr, xReg, valid, g * inputStride);
            Reg::Sub<float, Reg::MaskMergeMode::ZEROING>(xReg, xReg, meanReg, valid);
            Reg::Mul<float, Reg::MaskMergeMode::ZEROING>(xReg, xReg, dyReg, valid);
            Reg::Mul<float, Reg::MaskMergeMode::ZEROING>(xReg, xReg, rstdReg, valid);
            // Explicitly zero padding before full-vector stores and the lane-wise block reduction.
            Reg::Muls<float, float, Reg::MaskMergeMode::ZEROING>(dyReg, dyReg, 1.0f, valid);
            if constexpr (FOLD) {
                Reg::LoadAlign(prior, beta + offset);
                Reg::Add(dyReg, dyReg, prior, all);
                Reg::LoadAlign(prior, gamma + offset);
                Reg::Add(xReg, xReg, prior, all);
            }
            Reg::StoreAlign(beta + offset, dyReg, all);
            Reg::StoreAlign(gamma + offset, xReg, all);
        }
    }
}

template <typename DY_TYPE, typename WEIGHT_TYPE, uint32_t MODE, bool BYPASS_DX_L2, bool RECENT_READ>
__aicore__ inline void BatchNormGradV3RASplitR<DY_TYPE, WEIGHT_TYPE, MODE, BYPASS_DX_L2, RECENT_READ>::PackedFinalize(
    const LocalTensor<float>& dst, const LocalTensor<float>& src)
{
    uint16_t k = packedK_;
    uint32_t channels = tilingData_->aDim;
    __ubuf__ float* input = (__ubuf__ float*)src.GetPhyAddr();
    __ubuf__ float* output = (__ubuf__ float*)dst.GetPhyAddr();
    __VEC_SCOPE__
    {
        Reg::RegTensor<float> left;
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        Reg::LoadAlign(left, input);
        PackedFoldChannels(left, channels, k);
        uint32_t count = channels;
        Reg::MaskReg valid = Reg::UpdateMask<float>(count);
        Reg::StoreAlign(output, left, valid);
    }
}
} // namespace BatchNormGradV3
#endif
