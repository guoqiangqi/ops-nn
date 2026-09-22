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
 * \file conv_bp_sub_func_deterministic_scatter.h
 * \brief
 */

#ifndef CONV3D_BP_FILTER_SUB_FUNC_DETERMINISTIC_SCATTER_H
#define CONV3D_BP_FILTER_SUB_FUNC_DETERMINISTIC_SCATTER_H

namespace ConvolutionBackpropFunc {

template <class Intf>
static __aicore__ inline void CreateIndexBuf4BaseNUndivided(Intf* self, const uint32_t srcStride,
                                                            const uint64_t baseCin)
{
    auto indexBuf = self->ctx.vecBuf_.template GetWithOffset<int32_t>(
        AscendC::VECTOR_REG_WIDTH >> FLOAT_SHIFT_SIZE, AscendC::TOTAL_UB_SIZE - AscendC::VECTOR_REG_WIDTH);
    uint64_t C0_PER_REG = AscendC::VECTOR_REG_WIDTH / (sizeof(typename Intf::DstT) * self->ctx.tiling_->n0);
    uint64_t dstAddr = 0;
    for (uint64_t i = 0; i < C0_PER_REG; i++) {
        CreateVecIndex(indexBuf[dstAddr], (int32_t)0, BLOCK_CUBE); // 从0依次递增
        PipeBarrier<PIPE_V>();
        Adds(indexBuf[dstAddr], indexBuf[dstAddr], (int32_t)(srcStride * baseCin * i), BLOCK_CUBE); // srcStride * 16
        PipeBarrier<PIPE_V>();
        dstAddr += BLOCK_CUBE;
    }
}

template <class Intf>
static __aicore__ inline void Rearrange2GmScatterBaseNUndivided(Intf* self, const uint32_t srcStride,
                                                                const GlobalTensor<typename Intf::DstT>& output,
                                                                const CutDeterMinisticMNSize& cutMNSize)
{
    uint64_t coutNum = cutMNSize.curMSize;
    auto indexBuf = self->ctx.vecBuf_.template GetWithOffset<int32_t>(
        AscendC::VECTOR_REG_WIDTH >> FLOAT_SHIFT_SIZE, AscendC::TOTAL_UB_SIZE - AscendC::VECTOR_REG_WIDTH);
    auto srcPtr = (__ubuf__ typename Intf::DstT*)self->ctx.vecOutBuf_[0].GetPhyAddr();
    auto indexPtr = (__ubuf__ uint32_t*)indexBuf[0].GetPhyAddr();
    uint64_t srcSize = cutMNSize.curNSize * coutNum;
    auto dstPtr = (__ubuf__ typename Intf::DstT*)self->ctx.vecOutBuf_[srcSize].GetPhyAddr();
    uint32_t C0_PER_REG = AscendC::VECTOR_REG_WIDTH / (sizeof(typename Intf::DstT) * self->ctx.tiling_->n0);
    uint32_t sreg = 64; // 64: reg处理的数目
    uint32_t tailNum = coutNum % C0_PER_REG;
    uint32_t tailSreg = (tailNum == 0) ? SREG_PROC_NUM : tailNum * BLOCK_CUBE;

    CreateIndexBuf4BaseNUndivided(self, srcStride, BLOCK_CUBE);
    uint16_t iterWk = ShiftCeilM0(cutMNSize.curNSize, BLOCK_CUBE);
    uint16_t iterCout = Ceil(coutNum, C0_PER_REG);
    uint16_t wkSrcStride = coutNum * BLOCK_CUBE;
    uint16_t coutDstStride = C0_PER_REG * cutMNSize.curNSize;

    Rearrange2GmScatterBaseNUndividedSimdVf<typename Intf::DstT>(srcPtr, dstPtr, indexPtr, sreg, tailSreg, iterWk,
                                                                 iterCout, wkSrcStride, coutDstStride);

    event_t eventIdVecToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventIdVecToMte3);
    WaitFlag<HardEvent::V_MTE3>(eventIdVecToMte3);
    if constexpr (Intf::Config::dType::format == ConvolutionBackprop::CubeFormat::NCDHW) {
        DataCopyPadBaseNUndivided(self, output, srcStride, cutMNSize);
    } else {
        DataCopyPadBaseNUndividedForNDHWC(self, output, srcStride, cutMNSize);
    }
}

template <class Intf>
static __aicore__ inline void CreateIndexBuf4BaseNDivided(Intf* self, const uint32_t mulStride,
                                                          const uint64_t addStride)
{
    auto indexBuf = self->ctx.vecBuf_.template GetWithOffset<int32_t>(
        AscendC::VECTOR_REG_WIDTH >> FLOAT_SHIFT_SIZE, AscendC::TOTAL_UB_SIZE - AscendC::VECTOR_REG_WIDTH);
    uint64_t C0_PER_REG = AscendC::VECTOR_REG_WIDTH / (sizeof(typename Intf::DstT) * self->ctx.tiling_->n0);
    uint64_t dstAddr = 0;
    for (uint64_t i = 0; i < C0_PER_REG; i++) {
        CreateVecIndex(indexBuf[dstAddr], (int32_t)0, BLOCK_CUBE); // 从0依次递增
        PipeBarrier<PIPE_V>();
        Muls(indexBuf[dstAddr], indexBuf[dstAddr], (int32_t)(mulStride), BLOCK_CUBE);
        PipeBarrier<PIPE_V>();
        Adds(indexBuf[dstAddr], indexBuf[dstAddr], (int32_t)(addStride * i), BLOCK_CUBE); // srcStride * 16
        PipeBarrier<PIPE_V>();
        dstAddr += BLOCK_CUBE;
    }
}

template <class Intf>
static __aicore__ inline ScatterDeterCtx<typename Intf::DstT> InitScatterDeterCtx(
    Intf* self, const CutDeterMinisticMNSize& cutMNSize, uint32_t hkDivisor)
{
    ScatterDeterCtx<typename Intf::DstT> ctx;
    ctx.baseCin = CeilHkWk(cutMNSize.curNSize, hkDivisor); // Cin1*Cin0
    ctx.coutNum = cutMNSize.curMSize;
    auto indexBuf = self->ctx.vecBuf_.template GetWithOffset<int32_t>(
        AscendC::VECTOR_REG_WIDTH >> FLOAT_SHIFT_SIZE, AscendC::TOTAL_UB_SIZE - AscendC::VECTOR_REG_WIDTH);
    ctx.indexPtr = (__ubuf__ uint32_t*)indexBuf[0].GetPhyAddr();
    ctx.srcPtr = (__ubuf__ typename Intf::DstT*)self->ctx.vecOutBuf_[0].GetPhyAddr();
    uint64_t srcSize = cutMNSize.curNSize * ctx.coutNum;
    ctx.dstPtr = (__ubuf__ typename Intf::DstT*)self->ctx.vecOutBuf_[srcSize].GetPhyAddr();
    ctx.c0PerReg = AscendC::VECTOR_REG_WIDTH / (sizeof(typename Intf::DstT) * self->ctx.tiling_->n0);
    ctx.sreg = 64; // 64: reg处理的数目
    uint32_t tailNum = ctx.coutNum % ctx.c0PerReg;
    ctx.tailSreg = (tailNum == 0) ? SREG_PROC_NUM : tailNum * BLOCK_CUBE;
    return ctx;
}

template <class Intf>
static __aicore__ inline void Rearrange2GmScatterDeterForNDHWC(Intf* self, const uint32_t srcStride,
                                                               const GlobalTensor<typename Intf::DstT>& output,
                                                               const CutDeterMinisticMNSize& cutMNSize)
{
    auto ctx = InitScatterDeterCtx<Intf>(self, cutMNSize, self->ctx.hwK_);

    CreateIndexBuf4BaseNUndivided(self, self->ctx.hwK_, ctx.baseCin);
    uint16_t iterCin = ShiftDivM0(ctx.baseCin, BLOCK_CUBE);
    uint16_t iterCout = Ceil(ctx.coutNum, ctx.c0PerReg);
    uint16_t iterHkWk = static_cast<uint16_t>(self->ctx.hwK_);
    uint16_t hkWkSrcStride = ctx.coutNum * BLOCK_CUBE;
    uint16_t cinSrcStride = hkWkSrcStride * self->ctx.hwK_;
    uint16_t coutDstStride = ctx.c0PerReg * cutMNSize.curNSize;
    uint16_t hkWkDstStride = ctx.baseCin;

    Rearrange2GmScatterDeterForNDHWCSimdVf<typename Intf::DstT>(
        ctx.srcPtr, ctx.dstPtr, ctx.indexPtr, ctx.sreg, ctx.tailSreg, iterCin, iterCout, iterHkWk, hkWkSrcStride,
        cinSrcStride, coutDstStride, hkWkDstStride);

    event_t eventIdVecToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventIdVecToMte3);
    WaitFlag<HardEvent::V_MTE3>(eventIdVecToMte3);
    DataCopyPadDkEqOneForNDHWC(self, output, cutMNSize, ctx.baseCin);
}

template <class Intf>
static __aicore__ inline void Rearrange2GmScatterDeterForDHWCN(Intf* self, const uint32_t srcStride,
                                                               const GlobalTensor<typename Intf::DstT>& output,
                                                               const CutDeterMinisticMNSize& cutMNSize)
{
    auto ctx = InitScatterDeterCtx<Intf>(self, cutMNSize, srcStride);

    CreateIndexBuf4BaseNDivided(self, ctx.coutNum, 1);
    uint16_t iterCin = ShiftDivM0(ctx.baseCin, BLOCK_CUBE);
    uint16_t iterCout = Ceil(ctx.coutNum, ctx.c0PerReg);
    uint16_t hkWkSrcStride = ctx.coutNum * BLOCK_CUBE;
    uint16_t cinSrcStride = hkWkSrcStride * srcStride;

    Rearrange2GmScatterDeterForDHWCNSimdVf<typename Intf::DstT>(
        ctx.srcPtr, ctx.dstPtr, ctx.indexPtr, ctx.sreg, ctx.tailSreg, iterCin, iterCout, hkWkSrcStride, cinSrcStride,
        srcStride, ctx.baseCin, ctx.coutNum, ctx.c0PerReg);

    event_t eventIdVecToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventIdVecToMte3);
    WaitFlag<HardEvent::V_MTE3>(eventIdVecToMte3);
    DataCopyPadDkEqOneForDHWCN(self, output, cutMNSize, srcStride);
}

template <class Intf>
static __aicore__ inline void Rearrange2GmScatterDeter(Intf* self, const uint32_t srcStride,
                                                       const GlobalTensor<typename Intf::DstT>& output,
                                                       const CutDeterMinisticMNSize& cutMNSize)
{
    auto ctx = InitScatterDeterCtx<Intf>(self, cutMNSize, self->ctx.hwK_);

    CreateIndexBuf4BaseNDivided(self, srcStride, ctx.baseCin * srcStride);
    // BaseN整除hwk场景，其值较小，均在uint16_t范围内
    uint16_t iterCin = ShiftDivM0(ctx.baseCin, BLOCK_CUBE);
    uint16_t iterCout = Ceil(ctx.coutNum, ctx.c0PerReg);
    uint16_t hkWkSrcStride = ctx.coutNum * BLOCK_CUBE;
    uint16_t cinSrcStride = hkWkSrcStride * self->ctx.hwK_;
    uint16_t cinDstStride = BLOCK_CUBE * srcStride;
    uint16_t coutDstStride = ctx.c0PerReg * cutMNSize.curNSize;

    Rearrange2GmScatterDeterSimdVf<typename Intf::DstT>(ctx.srcPtr, ctx.dstPtr, ctx.indexPtr, ctx.sreg, ctx.tailSreg,
                                                        iterCin, iterCout, hkWkSrcStride, cinSrcStride, cinDstStride,
                                                        coutDstStride, self->ctx.hwK_);

    event_t eventIdVecToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventIdVecToMte3);
    WaitFlag<HardEvent::V_MTE3>(eventIdVecToMte3);
    DataCopyPadDkEqOne(self, output, cutMNSize, ctx.baseCin);
}

template <class Intf>
static __aicore__ inline void UBRearrange2Gm(Intf* self, const GlobalTensor<typename Intf::DstT>& output,
                                             const DeterMinisticShape& deterShape)
{
    SetAtomicNone();
    CutDeterMinisticMNSize cutMNSize;
    cutMNSize.curMSize = deterShape.mSize[self->ctx.subCoreInx_];
    cutMNSize.curNSize = deterShape.nSize[self->ctx.subCoreInx_];
    if (cutMNSize.curMSize == 0 || cutMNSize.curNSize == 0) {
        return;
    }
    cutMNSize.usedMSize = deterShape.usedMSize[self->ctx.subCoreInx_];
    cutMNSize.usedNSize = deterShape.usedNSize[self->ctx.subCoreInx_];
    cutMNSize.isNTail = deterShape.isNTail[self->ctx.subCoreInx_];

    uint32_t hwNum = ShiftCeilM0(cutMNSize.curNSize, BLOCK_CUBE);
    if constexpr (Intf::conv3ddwConfig.groupEnlarge) {
        Rearrange2Gm(self, output, 1, 0);
    } else if ((self->ctx.tiling_->dk == 1 && hwNum < self->ctx.hwK_) || (self->ctx.tiling_->dk != 1)) {
        uint32_t srcStride = hwNum;
        if constexpr (Intf::Config::dType::format == ConvolutionBackprop::CubeFormat::DHWCN) {
            Rearrange2GmScatterDeterForDHWCN(self, srcStride, output, cutMNSize);
        } else { // NCDHW or NDHWC
            Rearrange2GmScatterBaseNUndivided(self, srcStride, output, cutMNSize);
        }
    } else {
        uint32_t srcStride = self->ctx.hwK_;
        if constexpr (Intf::Config::dType::format == ConvolutionBackprop::CubeFormat::NCDHW) {
            Rearrange2GmScatterDeter(self, srcStride, output, cutMNSize);
        } else if constexpr (Intf::Config::dType::format == ConvolutionBackprop::CubeFormat::NDHWC) {
            Rearrange2GmScatterDeterForNDHWC(self, srcStride, output, cutMNSize);
        } else { // DHWCN
            Rearrange2GmScatterDeterForDHWCN(self, srcStride, output, cutMNSize);
        }
    }
    event_t eventIdMte3ToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
    SetFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
    WaitFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
}

static __aicore__ inline void BarrierVector()
{
#ifndef __CCE_KT_TEST__
    static constexpr uint16_t SYNC_AIV_BAR_FLAG = 0;
    CrossCoreSetFlag<SYNC_MODE0, PIPE_MTE3>(SYNC_AIV_BAR_FLAG);
    CrossCoreWaitFlag(SYNC_AIV_BAR_FLAG);
#endif
}

} // namespace ConvolutionBackpropFunc

#endif
