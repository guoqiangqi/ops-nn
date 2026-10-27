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
 * \file conv3d_bp_store_arch5162.h
 * \brief 5162（CONV_TO_L1）结果搬出：StoreL1ResultV5162 经 FixPipe 从 L1 结果区搬到 GM。
 * 由 arch35/convolution_3d_backprop/impl/conv_bp_input_sub_func_store_l0c.h 在原
 * #if 5162 守卫位置 include，依赖由包含方提供（纯搬移）。
 */

#ifndef CONV3D_BP_STORE_ARCH5162_H
#define CONV3D_BP_STORE_ARCH5162_H

namespace Convolution3DBackpropFunc {

template <class Intf>
// 5162 结果搬出（L1→GM）
static __aicore__ inline void StoreL1ResultV5162(Intf* self, const GlobalTensor<typename Intf::DstT>& output)
{
    const uint8_t flag = self->ctx.l1ResPingPongFlag_ & 1;
    constexpr uint32_t halfResBytes = V516_L1_RES_HALF_BYTES;
    uint32_t tempOffset = flag * halfResBytes / sizeof(typename Intf::DstT);

    const uint64_t blockMStart = static_cast<uint64_t>(self->ctx.curMStartIdx_) +
                                 static_cast<uint64_t>(self->ctx.curMIdx_) * self->ctx.tiling_->baseM;
    const uint64_t gridFlatStart = blockMStart / self->ctx.tiling_->wi * self->ctx.tiling_->wi;
    const uint32_t hiCal = DivCeil(self->ctx.baseUseM_ + blockMStart % self->ctx.tiling_->wi, self->ctx.tiling_->wi);
    const uint32_t gridM = hiCal * self->ctx.tiling_->wi; // CONV 实际产出的 m 数
    const uint64_t mRemain = self->ctx.hiWi_ > gridFlatStart ? self->ctx.hiWi_ - gridFlatStart : 0;
    FixpipeParamsV516 instriParams;
    instriParams.mSize = static_cast<uint16_t>(gridM < mRemain ? gridM : mRemain); // CONV 网格整行（末块截断）
    instriParams.nSize = self->ctx.baseUseN_;                                      // currentNL0_（N: cin）
    instriParams.srcStride = static_cast<uint16_t>((gridM + BLOCK_CUBE - 1) / BLOCK_CUBE * BLOCK_CUBE);
    instriParams.dstStride = self->ctx.diHiWi_;
    instriParams.ndNum = 1;
    instriParams.srcNdStride = 0;
    instriParams.dstNdStride = 0;

    uint64_t dstOffset = static_cast<uint64_t>(self->ctx.curNIdx_) * self->ctx.tiling_->baseN * self->ctx.diHiWi_ +
                         static_cast<uint64_t>(self->ctx.curDinIdx_) * self->ctx.hiWi_ + gridFlatStart;

    LocalTensor<typename Intf::DstT> src = self->ctx.wholeL1ResTensor_[tempOffset];
    LocalTensor<typename Intf::DstT>& srcOut = src;

    WaitFlag<HardEvent::M_FIX>(flag);
    Fixpipe<typename Intf::DstT, typename Intf::DstT, CFG_COLUMN_MAJOR>(output[dstOffset], srcOut, instriParams);
    SetFlag<HardEvent::FIX_M>(flag);
    self->ctx.fixmEventSeen_[flag] = true;
}

} // namespace Convolution3DBackpropFunc

#endif // CONV3D_BP_STORE_ARCH5162_H
