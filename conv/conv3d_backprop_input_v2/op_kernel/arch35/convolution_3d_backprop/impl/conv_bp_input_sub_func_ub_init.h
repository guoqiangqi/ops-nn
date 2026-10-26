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
 * \file conv_bp_input_sub_func_ub_init.h
 * \brief UB buffer initialization for conv3d backprop input
 */

#ifndef CONV3D_BP_INPUT_SUB_FUNC_UB_INIT_H
#define CONV3D_BP_INPUT_SUB_FUNC_UB_INIT_H

#include "conv_bp_input_sub_func_utils.h"

namespace Convolution3DBackpropFunc {

template <class Intf>
__aicore__ inline void InitUbByteSize(Intf* self)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202) || __DAV_35_FAMILY__
    // 切K场景非fp32需要初始化AIV
    if (self->ctx.useUbAccumForSplitK_) {
        if (GetSubBlockIdx() != 0) {
            return;
        }
        if ASCEND_IS_AIV_SCALAR {
            self->ctx.pipe_.InitBuffer(self->ctx.vecBuf_, UB_SIZE);
        }
        return;
    }

    if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_HW) {
        if (GetSubBlockIdx() != 0) {
            return;
        }
        if (self->ctx.kSUseWorkSpace_) {
            if ASCEND_IS_AIV_SCALAR {
                self->ctx.pipe_.InitBuffer(self->ctx.vecBuf_, UB_SIZE);
            }
        } else {
            self->ctx.pipe_.InitBuffer(self->ctx.vecBuf_, UB_SIZE);
        }
    } else if (EnableVecGroupEnlarge(self)) {
        if ASCEND_IS_AIV_SCALAR {
            uint32_t GROUP_UB_BUF_SIZE = (UB_SIZE - AscendC::VECTOR_REG_WIDTH) / HALF_FACTOR;
#if (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202))
            if constexpr (std::is_same<typename Intf::SrcT, bfloat16_t>::value ||
                          std::is_same<typename Intf::SrcT, half>::value) {
                GROUP_UB_BUF_SIZE = BIT16_GATHER_MAX_BUF_SIZE;
            }
#endif
            // 16-bit types: allocate both vselr and vgather index buffers for runtime dispatch.
            // vselr is used when 4 < hkWk < 16 (index buffer fits 8*(1+hkWk) <= 128 uint16
            // entries) and the padded NZ staging fits nzVecBuf_; vgather is used otherwise.
            // The staging buffers are sized by the actual window [cout1G, hkWk, cin1G,
            // BLOCK_CUBE, c0] instead of the fixed uint16-index cap: nd holds the plain
            // window (vgather-sized), nz additionally holds the VSELR_SCATTER_PAD_ELEMS
            // padding per (cout1, hkWk) row when vselr is statically reachable and the
            // padded window fits the remaining UB; otherwise the pad degrades to 0 (see
            // the tier ladder below). The allocated nz size is
            // stored for the runtime vselr guard in UseVselr4GroupTransdata, which falls
            // back to vgather when the runtime window does not fit (unpadded vgather
            // staging always fits, per the host-side enlarge UB check).
            // Non-16-bit types: fixed-size buffers, only vgather idxVecBuf_.
            if constexpr (std::is_same<typename Intf::SrcT, bfloat16_t>::value ||
                          std::is_same<typename Intf::SrcT, half>::value) {
                uint32_t winElems = self->ctx.tiling_->cout1G * static_cast<uint32_t>(self->ctx.tiling_->hkWk) *
                                    self->ctx.tiling_->cin1G * BLOCK_CUBE * self->ctx.tiling_->c0;
                uint32_t winBytes = winElems * sizeof(typename Intf::SrcT);
                // Reserve the vselr scatter padding only when vselr is statically reachable
                // (NCDHW + 4 < hkWk < 16 + multi-channel per group), mirroring the static
                // part of the useVselr check in UseVselr4GroupTransdata; vgather-only
                // cases allocate the plain window. The runtime guard there falls back to
                // vgather if these two checks ever drift apart.
                constexpr bool vselrFormatOk =
                    Intf::Config::xType::format == Convolution3DBackprop::CubeFormat::NCDHW;
                bool padNz = vselrFormatOk && (self->ctx.tiling_->hkWk > 4) &&
                             (self->ctx.tiling_->hkWk < 16) &&
                             ((self->ctx.tiling_->cin / self->ctx.tiling_->oriGroup) > 1);
                uint32_t padBytes = 0;
                if (padNz) {
                    padBytes = self->ctx.tiling_->cout1G * static_cast<uint32_t>(self->ctx.tiling_->hkWk) *
                               VSELR_SCATTER_PAD_ELEMS * sizeof(typename Intf::SrcT);
                }
                uint32_t ndBytes = winBytes < GROUP_UB_BUF_SIZE ? winBytes : GROUP_UB_BUF_SIZE;
                uint32_t nzBudget = UB_SIZE - 3 * AscendC::VECTOR_REG_WIDTH - ndBytes;
                // pad-degradation: prefer the padded vselr staging (bank-conflict avoidance);
                // when it does not fit, degrade to the unpadded staging (scatter pad 0, rows
                // contiguous, element layout unchanged); when even the plain window does not
                // fit, clip and let the runtime guard in UseVselr4GroupTransdata fall back to
                // vgather. Runtime copy/index strides follow vselrScatterPadElems_.
                uint32_t nzPaddedBytes = winBytes + padBytes;
                uint32_t nzBytes = nzBudget;
                uint32_t padElems = 0;
                if (padNz && nzPaddedBytes <= nzBudget) {
                    nzBytes = nzPaddedBytes;
                    padElems = VSELR_SCATTER_PAD_ELEMS;
                } else if (winBytes <= nzBudget) {
                    nzBytes = winBytes;
                }
                self->ctx.pipe_.InitBuffer(self->ctx.ndVecBuf_, ndBytes);
                self->ctx.pipe_.InitBuffer(self->ctx.nzVecBuf_, nzBytes);
                self->ctx.groupNzUbBytes_ = nzBytes;
                self->ctx.vselrScatterPadElems_ = padElems;
                self->ctx.pipe_.InitBuffer(self->ctx.idxVselrBuf_, AscendC::VECTOR_REG_WIDTH);
                self->ctx.pipe_.InitBuffer(self->ctx.idxVscatterBuf_, AscendC::VECTOR_REG_WIDTH);
                self->ctx.pipe_.InitBuffer(self->ctx.idxVecBuf_, AscendC::VECTOR_REG_WIDTH);
            } else {
                self->ctx.pipe_.InitBuffer(self->ctx.ndVecBuf_, GROUP_UB_BUF_SIZE);
                self->ctx.pipe_.InitBuffer(self->ctx.nzVecBuf_, GROUP_UB_BUF_SIZE);
                self->ctx.pipe_.InitBuffer(self->ctx.idxVecBuf_, AscendC::VECTOR_REG_WIDTH);
            }
        }
    } else if constexpr (Intf::conv3dConfig.enableC04Flag) {
        if ASCEND_IS_AIV_SCALAR {
            uint32_t C04_UB_BUF_SIZE = (UB_SIZE - AscendC::VECTOR_REG_WIDTH - MASK_REG_WIDTH -
                                        AscendC::ONE_BLOCK_SIZE) >>
                                       1;
#if (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202))
            if constexpr (std::is_same<typename Intf::SrcT, bfloat16_t>::value ||
                          std::is_same<typename Intf::SrcT, half>::value) {
                C04_UB_BUF_SIZE = BIT16_GATHER_MAX_BUF_SIZE;
            }
#endif
            self->ctx.pipe_.InitBuffer(self->ctx.ndVecBuf_, C04_UB_BUF_SIZE);
            self->ctx.pipe_.InitBuffer(self->ctx.nzVecBuf_, C04_UB_BUF_SIZE);
            self->ctx.pipe_.InitBuffer(self->ctx.idxVecBuf_, AscendC::VECTOR_REG_WIDTH);
            self->ctx.pipe_.InitBuffer(self->ctx.maskVecBuf_, MASK_REG_WIDTH);
        }
    } else {
        if ASCEND_IS_AIV_SCALAR {
            self->ctx.pipe_.InitBuffer(self->ctx.vecBuf_, UB_SIZE);
        }
    }
#endif
}

} // namespace Convolution3DBackpropFunc

#endif
