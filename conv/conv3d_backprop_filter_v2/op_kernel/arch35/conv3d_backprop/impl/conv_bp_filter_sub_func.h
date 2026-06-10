/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv_bp_filter_sub_func.h
 * \brief
 */

#ifndef CONV3D_BP_FILTER_SUB_FUNC_H
#define CONV3D_BP_FILTER_SUB_FUNC_H
#include "conv_bp_filter_sub_func_load_gm_to_l1.h"
#include "conv_bp_sub_func_deterministic_common.h"
#include "conv_bp_filter_sub_func_load_l1_to_l0.h"
#include "conv_bp_filter_sub_func_store_l0c.h"
#include "conv_bp_filter_sub_func_store_l0c_dispatch.h"

namespace ConvolutionBackpropFunc {
constexpr uint16_t MMAD_THRESHOLD = 2560;

template <class Intf>
__aicore__ inline void CheckTiling(Intf *self)
{
#ifdef __CCE_KT_TEST__
    ascendc_assert((self->ctx.tiling_->batch > 0),
        "orignal batch is %d , which should be larger than 0", self->ctx.tiling_->batch);
    ascendc_assert((self->ctx.tiling_->cin > 0),
        "orignal cin is %d , which should be larger than 0", self->ctx.tiling_->cin);
    ascendc_assert((self->ctx.tiling_->cout > 0),
        "orignal cout is %d , which should be larger than 0", self->ctx.tiling_->cout);
    ascendc_assert((self->ctx.tiling_->cin1G > 0),
        "orignal cin1G is %d , which should be larger than 0", self->ctx.tiling_->cin1G);
    ascendc_assert((self->ctx.tiling_->cout1G > 0),
        "orignal cout1G is %d , which should be larger than 0", self->ctx.tiling_->cout1G);
    ascendc_assert((self->ctx.tiling_->dout > 0),
        "orignal dout is %d , which should be larger than 0", self->ctx.tiling_->dout);
    ascendc_assert((self->ctx.tiling_->ho > 0),
        "orignal ho is %d , which should be larger than 0", self->ctx.tiling_->ho);
    ascendc_assert((self->ctx.tiling_->wo > 0),
        "orignal wo is %d , which should be larger than 0", self->ctx.tiling_->wo);
    ascendc_assert((self->ctx.tiling_->di > 0),
        "orignal di is %d , which should be larger than 0", self->ctx.tiling_->di);
    ascendc_assert((self->ctx.tiling_->hi > 0),
        "orignal hi is %d , which should be larger than 0", self->ctx.tiling_->hi);
    ascendc_assert((self->ctx.tiling_->wi > 0),
        "orignal wi is %d , which should be larger than 0", self->ctx.tiling_->wi);
    ascendc_assert((self->ctx.tiling_->dk > 0),
        "orignal dk is %d , which should be larger than 0", self->ctx.tiling_->dk);
    ascendc_assert((self->ctx.tiling_->hk > 0),
        "orignal hk is %d , which should be larger than 0", self->ctx.tiling_->hk);
    ascendc_assert((self->ctx.tiling_->wk > 0),
        "orignal wk is %d , which should be larger than 0", self->ctx.tiling_->wk);
    ascendc_assert((self->ctx.tiling_->singleCoreBatch > 0),
        "singleCoreBatch is %d , which should be larger than 0", self->ctx.tiling_->singleCoreBatch);
    ascendc_assert((self->ctx.tiling_->singleCoreCout > 0),
        "singleCoreCout is %d , which should be larger than 0", self->ctx.tiling_->singleCoreCout);
    ascendc_assert((self->ctx.tiling_->singleCoreHo > 0),
        "singleCoreHo is %d , which should be larger than 0", self->ctx.tiling_->singleCoreHo);
    ascendc_assert((self->ctx.tiling_->singleCoreCin > 0),
        "singleCoreCin is %d , which should be larger than 0", self->ctx.tiling_->singleCoreCin);
    ascendc_assert((self->ctx.tiling_->baseM > 0),
        "baseM is %d , which should be larger than 0", self->ctx.tiling_->baseM);
    ascendc_assert((self->ctx.tiling_->baseK > 0),
        "baseK is %d , which should be larger than 0", self->ctx.tiling_->baseK);
    ascendc_assert((self->ctx.tiling_->baseN > 0),
        "baseN is %d , which should be larger than 0", self->ctx.tiling_->baseN);
    ascendc_assert((self->ctx.tiling_->stepKa > 0),
        "stepKa is %d , which should be larger than 0", self->ctx.tiling_->stepKa);
    ascendc_assert((self->ctx.tiling_->stepKb > 0),
        "stepKb is %d , which should be larger than 0", self->ctx.tiling_->stepKb);
#endif
}

template <class Intf>
__aicore__ inline void InitParamsPart2(Intf *self)
{
    self->ctx.stepKaRound = 0;
    self->ctx.stepKbRound = 0;
    self->ctx.tailN_ = 0;
    self->ctx.tailK_ = 0;
    self->ctx.tailM_ = 0;
    self->ctx.baseUseM_ = 0;
    self->ctx.baseUseN_ = 0;
    self->ctx.baseUseK_ = 0;
    self->ctx.curMIdx_ = 0;
    self->ctx.curNIdx_ = 0;
    self->ctx.mIter_ = 0;
    self->ctx.nIter_ = 0;
    self->ctx.kIter_ = 0;

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
=======
    self->ctx.isSplitWo_ = false;
>>>>>>> 40d6b2d74 (scalar)
    return true;
}

template <class Intf>
static __aicore__ inline void MmadLocal(
    Intf* self, const LocalTensor<typename Intf::SrcT>& l0a, const LocalTensor<typename Intf::SrcT>& l0b,
    LocalTensor<typename Intf::L0cT>& l0c)
{
    Mmad(l0c[self->ctx.dstL0cOffset_], l0a[self->ctx.srcL0aOffset_], l0b[self->ctx.srcL0bOffset_], self->ctx.mmad_);

    // MMAD计算量baseM*baseN小于一定阈值时需要添加PIPE_M同步,当前平台阈值为10*256
    if (self->ctx.mmad_.m * self->ctx.mmad_.n < MMAD_THRESHOLD) {
        AscendC::PipeBarrier<PIPE_M>();
    }
}

} // namespace ConvolutionBackpropFunc

#endif
