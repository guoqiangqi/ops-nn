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

namespace BatchNormGradV3 {
// Only the channel parameters are broadcast. Input and output retain dense RC order.
template <typename DY_TYPE, typename WEIGHT_TYPE, uint32_t MODE>
template <typename T>
__aicore__ inline void BatchNormGradV3RASplitR<DY_TYPE, WEIGHT_TYPE, MODE>::CopyChannel(
    const LocalTensor<T>& dst, const GlobalTensor<T>& src, const DataCopyExtParams& copy,
    const DataCopyPadExtParams<T>& pad)
{
    if constexpr (MODE == MODE_PACKED) {
        NdDmaLoopInfo<2> loop;
        loop.loopSize[0] = tilingData_->aDim;
        loop.loopSrcStride[0] = 1;
        loop.loopDstStride[0] = 1;
        loop.loopSize[1] = packedK_;
        loop.loopSrcStride[1] = 0;
        loop.loopDstStride[1] = tilingData_->aDim;
        static constexpr NdDmaConfig config = {false};
        NdDmaParams<T, 2> params = {loop, static_cast<T>(0)};
        DataCopy<T, 2, config>(dst, src, params);
    } else {
        DataCopyPad(dst, src, copy, pad);
    }
}

template <typename DY_TYPE, typename WEIGHT_TYPE, uint32_t MODE>
__aicore__ inline void BatchNormGradV3RASplitR<DY_TYPE, WEIGHT_TYPE, MODE>::PackedLoadInputs(
    int64_t offset, uint32_t rows)
{
    uint32_t lanes = packedK_ * tilingData_->aDim;
    uint32_t groups = rows / packedK_;
    uint32_t tail = rows % packedK_ * tilingData_->aDim;
    LocalTensor<DY_TYPE> dy = dyInQue_.template AllocTensor<DY_TYPE>();
    LocalTensor<DY_TYPE> x = xInQue_.template AllocTensor<DY_TYPE>();
    DataCopyPadExtParams<DY_TYPE> pad{false, 0, 0, 0};
    DataCopyExtParams copy{};
    copy.blockCount = groups;
    copy.blockLen = lanes * sizeof(DY_TYPE);
    copy.dstStride = (VL_FP32 - lanes) * sizeof(DY_TYPE) / BLOCK_SIZE;
    if (groups != 0) {
        DataCopyPad(dy, dyGm_[offset], copy, pad);
        DataCopyPad(x, xGm_[offset], copy, pad);
    }
    if (tail != 0) {
        copy.blockCount = 1;
        copy.blockLen = tail * sizeof(DY_TYPE);
        copy.dstStride = 0;
        DataCopyPad(dy[groups * VL_FP32], dyGm_[offset + groups * lanes], copy, pad);
        DataCopyPad(x[groups * VL_FP32], xGm_[offset + groups * lanes], copy, pad);
    }
    dyInQue_.EnQue(dy);
    xInQue_.EnQue(x);
}

template <typename DY_TYPE, typename WEIGHT_TYPE, uint32_t MODE>
__aicore__ inline void BatchNormGradV3RASplitR<DY_TYPE, WEIGHT_TYPE, MODE>::PackedStoreDx(
    int64_t offset, uint32_t rows)
{
    uint32_t lanes = packedK_ * tilingData_->aDim;
    uint32_t groups = rows / packedK_;
    uint32_t tail = rows % packedK_ * tilingData_->aDim;
    LocalTensor<DY_TYPE> dx = dxOutQue_.template DeQue<DY_TYPE>();
    DataCopyExtParams copy{};
    copy.blockCount = groups;
    copy.blockLen = lanes * sizeof(DY_TYPE);
    copy.srcStride = (VL_FP32 - lanes) * sizeof(DY_TYPE) / BLOCK_SIZE;
    if (groups != 0) {
        DataCopyPad<DY_TYPE, PaddingMode::Normal>(dxGm_[offset], dx, copy);
    }
    if (tail != 0) {
        copy.blockCount = 1;
        copy.blockLen = tail * sizeof(DY_TYPE);
        copy.srcStride = 0;
        DataCopyPad<DY_TYPE, PaddingMode::Normal>(dxGm_[offset + groups * lanes], dx[groups * VL_FP32], copy);
    }
    dxOutQue_.FreeTensor(dx);
}

template <typename DY_TYPE, typename WEIGHT_TYPE, uint32_t MODE>
template <bool FOLD>
__aicore__ inline void BatchNormGradV3RASplitR<DY_TYPE, WEIGHT_TYPE, MODE>::PackedInputs(
    int64_t rows, const LocalTensor<DY_TYPE>& dy, const LocalTensor<DY_TYPE>& x)
{
    uint32_t lanes = packedK_ * tilingData_->aDim;
    uint16_t groups = PackedRows(rows);
    uint32_t elements = rows * tilingData_->aDim;
    __ubuf__ DY_TYPE* dyAddr = (__ubuf__ DY_TYPE*)dy.GetPhyAddr();
    __ubuf__ DY_TYPE* xAddr = (__ubuf__ DY_TYPE*)x.GetPhyAddr();
    __ubuf__ float* mean = (__ubuf__ float*)meanTensor_.GetPhyAddr();
    __ubuf__ float* rstd = (__ubuf__ float*)rstdTensor_.GetPhyAddr();
    __ubuf__ float* beta = (__ubuf__ float*)dyMainTensor_.GetPhyAddr();
    __ubuf__ float* gamma = (__ubuf__ float*)xMainTensor_.GetPhyAddr();
    __VEC_SCOPE__ {
        Reg::RegTensor<float> dyReg, xReg, meanReg, rstdReg, prior;
        Reg::MaskReg all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::LoadAlign(meanReg, mean);
        Reg::LoadAlign(rstdReg, rstd);
        for (uint16_t g = 0; g < groups; ++g) {
            uint32_t remaining = elements - g * lanes;
            uint32_t count = remaining < lanes ? remaining : lanes;
            Reg::MaskReg valid = Reg::UpdateMask<float>(count);
            uint32_t offset = g * VL_FP32;
            LoadOneTensor<DY_TYPE>(dyAddr, dyReg, valid, offset);
            LoadOneTensor<DY_TYPE>(xAddr, xReg, valid, offset);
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

template <typename DY_TYPE, typename WEIGHT_TYPE, uint32_t MODE>
__aicore__ inline void BatchNormGradV3RASplitR<DY_TYPE, WEIGHT_TYPE, MODE>::PackedFinalize(
    const LocalTensor<float>& dst, const LocalTensor<float>& src)
{
    uint16_t k = packedK_;
    uint32_t channels = tilingData_->aDim;
    __ubuf__ float* input = (__ubuf__ float*)src.GetPhyAddr();
    __ubuf__ float* output = (__ubuf__ float*)dst.GetPhyAddr();
    __VEC_SCOPE__ {
        Reg::RegTensor<int32_t> seq;
        Reg::RegTensor<uint32_t> index;
        Reg::RegTensor<float> left, right;
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        Reg::Arange(seq, 0);
        Reg::LoadAlign(left, input);
        for (uint16_t half = k / 2; half != 0; half /= 2) {
            uint32_t count = half * channels;
            Reg::MaskReg valid = Reg::UpdateMask<float>(count);
            // Inactive indices are zero, so every register gather index is within [0,63].
            Reg::Adds<uint32_t, uint32_t, Reg::MaskMergeMode::ZEROING>(
                index, (Reg::RegTensor<uint32_t>&)seq, half * channels, valid);
            Reg::Gather(right, left, index);
            Reg::Add<float, Reg::MaskMergeMode::ZEROING>(left, left, right, valid);
        }
        uint32_t count = channels;
        Reg::MaskReg valid = Reg::UpdateMask<float>(count);
        Reg::StoreAlign(output, left, valid);
    }
}
} // namespace BatchNormGradV3
#endif
