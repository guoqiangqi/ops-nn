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
 * \file conv_bp_filter_sub_func_load_gm_to_l1.h
 * \brief
 */

#ifndef CONV3D_BP_FILTER_SUB_FUNC_LOAD_GM_TO_L1_H
#define CONV3D_BP_FILTER_SUB_FUNC_LOAD_GM_TO_L1_H
#include "conv_bp_filter_sub_func_load_a1.h"
#include "conv_bp_filter_sub_func_load_b1.h"

namespace ConvolutionBackpropFunc {
using AscendC::Dn2NzParams;
using AscendC::Nd2NzParams;

struct Out2L1ScalarParams {
    // to L1A
    bool isLoad2L1A{false};
    bool isLastMAL1{false};
    bool isFreeAL1{false};
    uint64_t out2A1SrcAddr{0};

    // to L1B
    bool isLoad2L1B{false};
    bool isFreeBL1{false};
    uint64_t out2B1SrcAddr{0};
    uint32_t singleShapeHi{0};
    uint32_t singleShapeWi{0};
};

__aicore__ inline uint64_t Ceil(uint64_t a, uint32_t b)
{
    if (b == 0) {
        // 处理除数为0的情况，直接返回a
        return a;
    }

    return (a + b - 1) / b;
}

template <class Intf>
__aicore__ inline void InitZeroValue(Intf *self, const LocalTensor<typename Intf::SrcT> &buf)
{
    uint32_t len = buf.GetSize() * sizeof(typename Intf::SrcT);
    constexpr int32_t SHIFT_BITS_5 = 5;
    if constexpr(std::is_same<typename Intf::SrcT, hifloat8_t>::value ||
        std::is_same<typename Intf::SrcT, fp8_e4m3fn_t>::value) {
        InitConstValue(buf.template ReinterpretCast<uint16_t>(), {1, static_cast<uint16_t>(len >> SHIFT_BITS_5), 0, 0});
    } else {
        AscendC::InitConstValueParams<typename Intf::SrcT> initConstValueParams;
        initConstValueParams.repeatTimes = 1;
        initConstValueParams.blockNum = len >> SHIFT_BITS_5;  // 除以blockSize
        initConstValueParams.dstGap = 0;
        initConstValueParams.initValue = (typename Intf::SrcT)(0);
        InitConstValue(buf, initConstValueParams);
    }
    PipeBarrier<PIPE_MTE2>();
}

template <class Intf>
static __aicore__ inline void CalOut2B1ParamsBaseNUndivided(Intf *self, Out2L1ScalarParams& params)
{
    // 计算L1上cin起始idx, 去掉cin1HkWkCin里的HkWk
    uint64_t b1SrCin = (self->ctx.curNL1Idx_ % self->ctx.cinHkWkLoop_) * self->ctx.tiling_->baseN /
        (self->ctx.hwK_ * self->ctx.curSingleCoreDk_ * self->ctx.tiling_->n0);
    if constexpr (Intf::Config::xType::format == ConvolutionBackprop::CubeFormat::NCDHW) {
        params.out2B1SrcAddr = static_cast<uint64_t>(b1SrCin) * self->ctx.tiling_->n0 * self->ctx.dhwI_ +
            (self->ctx.curNL1Idx_ / self->ctx.cinHkWkLoop_) * self->ctx.hwI_;
    } else {
        params.out2B1SrcAddr = static_cast<uint64_t>(b1SrCin) * self->ctx.tiling_->n0 +
            (self->ctx.curNL1Idx_ / self->ctx.cinHkWkLoop_) * self->ctx.hwI_ * self->ctx.tiling_->cin;
    }

    uint64_t bL1N = ShiftCeilM0(self->ctx.curStepN_ * self->ctx.baseUseN_ / self->ctx.curSingleCoreDk_,
        self->ctx.tiling_->n0);
    uint32_t bL1cin1CopyLen = Ceil(bL1N, self->ctx.hwK_);
    if (self->ctx.singleShapeCin_ > 16) {
        // 当singleShapeCin_小于16时，搬运的bL1cin1CopyLen最大为1，无需多搬
        if (self->ctx.hwK_ > bL1N) {
            // 需判断过hwK_对bL1N取余不等于0了
            if (self->ctx.hwK_ % bL1N != 0) {
                ++bL1cin1CopyLen; // bL1cin1CopyLen本身就向上取整，也就是说会多搬一行，再多搬一行也就是说覆盖了跨三行的情况
            }
        } else if (2 * bL1N % self->ctx.hwK_ != 0) {
            // 如果2 * bL1N % self->ctx.hwK_ == 0，仅需搬两行，不会出现跨三行的情况
            ++bL1cin1CopyLen;
        }
    }
    uint32_t cin1RemainLen = ShiftCeilM0(self->ctx.singleShapeCin_, self->ctx.tiling_->n0) - b1SrCin;
    // L1上不能多载入数据，否则会导致underflow或者overflow问题
    self->ctx.bL1cin1CopyLen = cin1RemainLen > bL1cin1CopyLen ? (bL1cin1CopyLen * self->ctx.tiling_->n0) :
        (self->ctx.singleShapeCin_ - b1SrCin * self->ctx.tiling_->n0);
}

template <class Intf>
static __aicore__ inline void CalOut2B1Params(Intf *self, Out2L1ScalarParams& params)
{
    // 计算L1上cin起始idx, 去掉cin1HkWkCin里的HkWk
    uint64_t b1SrCin = (self->ctx.curNL1Idx_ % self->ctx.cinHkWkLoop_) * self->ctx.tiling_->baseN /
        (self->ctx.hwK_ * self->ctx.curSingleCoreDk_);
    if constexpr (Intf::Config::xType::format == ConvolutionBackprop::CubeFormat::NCDHW) {
        params.out2B1SrcAddr = static_cast<uint64_t>(b1SrCin) * self->ctx.dhwI_ +
            (self->ctx.curNL1Idx_ / self->ctx.cinHkWkLoop_) * self->ctx.curSingleCoreDk_ * self->ctx.hwI_;
    } else {
        params.out2B1SrcAddr = static_cast<uint64_t>(b1SrCin) + (self->ctx.curNL1Idx_ / self->ctx.cinHkWkLoop_) *
            self->ctx.curSingleCoreDk_ * self->ctx.hwI_ * self->ctx.tiling_->cin;
    }

    uint64_t bL1N = self->ctx.curStepN_ * self->ctx.baseUseN_ / self->ctx.curSingleCoreDk_;
    uint32_t bL1cin1CopyLen = Ceil(bL1N, self->ctx.hwK_);
    uint32_t cin1RemainLen = self->ctx.singleShapeCin_ - b1SrCin;
    self->ctx.bL1cin1CopyLen = cin1RemainLen > bL1cin1CopyLen ? bL1cin1CopyLen: cin1RemainLen;
}

template <class Intf>
static __aicore__ inline void CalOut2L1ScalarParams(Intf *self, Out2L1ScalarParams& params)
{
    // to L1A
    if (params.isLoad2L1A) {
        if constexpr (Intf::Config::cType::format == ConvolutionBackprop::CubeFormat::NCDHW) {
            params.out2A1SrcAddr = static_cast<uint64_t>(self->ctx.curML1Idx_) * self->ctx.tiling_->baseM *
                self->ctx.tiling_->dout * self->ctx.hwO_;
        } else {
            params.out2A1SrcAddr = static_cast<uint64_t>(self->ctx.curML1Idx_) * self->ctx.tiling_->baseM;
        }
        params.isLastMAL1 = DivStepM((self->ctx.mIter_ - 1), self->ctx.tiling_->stepM) ==
            DivStepM(self->ctx.curML0Idx_, self->ctx.tiling_->stepM);
    }

    // to L1B
    if (params.isLoad2L1B) {
        if ((self->ctx.tiling_->baseN >> 4) % self->ctx.hwK_ != 0) { // 4 用来替换除法运算
            CalOut2B1ParamsBaseNUndivided(self, params);
        } else {
            CalOut2B1Params(self, params);
        }
        uint64_t singleShapeHi = self->ctx.singleShapeHo_* self->ctx.tiling_->strideH + self->ctx.strideKernelDilationH;
        params.singleShapeHi = self->ctx.tiling_->hi > singleShapeHi ? singleShapeHi : self->ctx.tiling_->hi;
    }
}

template <class Intf>
__aicore__ inline void UpdateSrcAddrBaseOnBatchDoutIdx(Intf *self, uint64_t curLoopBatchDoutIdx,
    Out2L1ScalarParams& params, bool &skipCurrentDinCompute)
{
    int32_t curBatchIdx = curLoopBatchDoutIdx / self->ctx.tiling_->dout;
    int32_t curDoutIdx = curLoopBatchDoutIdx - curBatchIdx * self->ctx.tiling_->dout;
    uint64_t curDinIdx = static_cast<uint64_t>(curDoutIdx) *
        self->ctx.tiling_->strideD + self->ctx.dkStartIdx_ * self->ctx.tiling_->dilationD;
    // 在拆分dk的情况下，如果涉及到的dinIdx在padding部分，则跳过Compute计算
    if (curDinIdx < self->ctx.tiling_->padFront || curDinIdx >= (self->ctx.tiling_->di + self->ctx.tiling_->padFront)) {
        // dinIdx当前在padding部分，因此跳过本轮mmad的计算。
        // 由于每次A, B矩阵的偏移计算依赖于前一次BatchDoutIdx迭代中的偏移，因此不能直接return跳过接下来偏移的计算
        skipCurrentDinCompute = true;
    }
    // 当batchLoopBatchDoutIdx为起始Idx时，无需更新地址
    if (curLoopBatchDoutIdx == self->ctx.batchDoutStartIdx_) {
        return;
    }
    // 更新batchIdx和doutIdx，重新计算offsetA和offsetB的值，优先循环dout方向；offsetC不需要更新
    int32_t preBatchIdx = curBatchIdx;
    int32_t preDoutIdx = curDoutIdx - 1;
    if (curDoutIdx == 0) {
        preBatchIdx--;
        preDoutIdx = (curLoopBatchDoutIdx - 1) - preBatchIdx * self->ctx.tiling_->dout;
    }

    int64_t batchOffsetAIncre = static_cast<int64_t>(curBatchIdx - preBatchIdx) *
        self->ctx.tiling_->cout * self->ctx.tiling_->dout * self->ctx.tiling_->ho * self->ctx.tiling_->wo;
    int64_t doutOffsetAIncre = static_cast<int64_t>(curDoutIdx - preDoutIdx) *
        self->ctx.tiling_->ho * self->ctx.tiling_->wo;
    if constexpr (Intf::Config::xType::format == ConvolutionBackprop::CubeFormat::NDHWC) {
        doutOffsetAIncre = doutOffsetAIncre * self->ctx.tiling_->cout;
    }
    params.out2A1SrcAddr = params.out2A1SrcAddr + (batchOffsetAIncre + doutOffsetAIncre);

    int64_t batchOffsetBIncre = static_cast<int64_t>(curBatchIdx - preBatchIdx) *
        self->ctx.tiling_->cin * self->ctx.tiling_->di * self->ctx.tiling_->hi * self->ctx.tiling_->wi;
    int64_t doutOffsetBIncre = static_cast<int64_t>(curDoutIdx - preDoutIdx) *
        self->ctx.tiling_->strideD * self->ctx.tiling_->hi * self->ctx.tiling_->wi;
    if constexpr (Intf::Config::cType::format == ConvolutionBackprop::CubeFormat::NDHWC) {
        doutOffsetBIncre = doutOffsetBIncre * self->ctx.tiling_->cin;
    }
    params.out2B1SrcAddr = params.out2B1SrcAddr + (batchOffsetBIncre + doutOffsetBIncre);
}
}  // namespace ConvolutionBackpropFunc

#endif