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
 * \file conv_bp_sub_func_deterministic_common.h
 * \brief
 */

#ifndef CONV3D_BP_FILTER_SUB_FUNC_DETERMINISTIC_COMMON_H
#define CONV3D_BP_FILTER_SUB_FUNC_DETERMINISTIC_COMMON_H

constexpr uint8_t SREG_PROC_NUM = 64;

namespace ConvolutionBackpropFunc {
constexpr uint8_t SYNC_MODE0 = 0;
constexpr uint8_t SYNC_MODE2 = 2;
constexpr uint8_t SYNC_MODE4 = 4;
constexpr uint8_t DST_DTYPE_BYTES = 4;
constexpr uint8_t ONE_BLK_SHIFT_SIZE = 5;
constexpr uint32_t VECTOR_UB_SIZE_HALF = AscendC::TOTAL_UB_SIZE >> 1; // UB大小的一半
constexpr uint32_t FLOAT_SHIFT_SIZE = 2;
constexpr uint32_t CUT_FOUR = 4;
constexpr uint32_t RELATED_CORE_NUM = 2;
constexpr uint32_t DOUBLE = 2;
constexpr uint32_t PINGPONG_NUM = 2;
constexpr uint64_t CUBE_WORKSPACE = AscendC::TOTAL_L0C_SIZE >> 2; // 2: sizeof(float)
constexpr uint64_t HALF_CUBE_WORKSPACE = CUBE_WORKSPACE >> 1;
constexpr uint64_t QUARTER_CUBE_WORKSPACE = CUBE_WORKSPACE >> 2;
constexpr FixpipeConfig CFG_NZ = {CO2Layout::NZ, true};
static constexpr uint16_t SYNC_AIV_AIC_DET_FLAG = 6;

struct DeterMinisticShape {
    uint32_t mSize[CUT_FOUR] = {0, 0, 0, 0};
    uint32_t nSize[CUT_FOUR] = {0, 0, 0, 0};
    uint64_t mnSize[CUT_FOUR] = {0, 0, 0, 0};
    uint64_t addrOffset[CUT_FOUR] = {0, 0, 0, 0};
    uint32_t usedMSize[CUT_FOUR] = {0, 0, 0, 0};
    uint32_t usedNSize[CUT_FOUR] = {0, 0, 0, 0};
    bool isNTail[CUT_FOUR] = {false, false, false, false};
};

struct CutDeterMinisticMNSize {
    uint32_t curMSize = 0;
    uint32_t curNSize = 0;
    uint32_t usedMSize = 0;
    uint32_t usedNSize = 0;
    bool isNTail = false;
};

template <typename DstT>
struct ScatterDeterCtx {
    uint64_t baseCin;
    uint64_t coutNum;
    __ubuf__ uint32_t* indexPtr;
    __ubuf__ DstT* srcPtr;
    __ubuf__ DstT* dstPtr;
    uint32_t c0PerReg;
    uint32_t sreg;
    uint32_t tailSreg;
};

template <typename DstT>
__simd_vf__ inline void GatherDepthwiseSimdVf(__ubuf__ DstT* srcPtr, __ubuf__ DstT* dstPtr, __ubuf__ uint32_t* indexPtr,
                                              uint32_t sreg, uint32_t sregTail, uint16_t indexLength, uint16_t loopSize,
                                              uint32_t hwkSrcStride, uint32_t strideHwk, uint32_t baseUseM)
{
    Reg::RegTensor<DstT> srcReg;
    Reg::RegTensor<uint32_t> vIndexReg;
    Reg::MaskReg preg = Reg::UpdateMask<DstT>(sreg);
    Reg::MaskReg pregTail = Reg::UpdateMask<DstT>(sregTail);
    Reg::LoadAlign(vIndexReg, indexPtr);

    Reg::UnalignRegForStore u0;
    for (uint16_t i = 0; i < static_cast<uint16_t>(baseUseM); i++) {
        uint32_t iBlockOffset = i * BLOCK_CUBE + i;
        uint32_t iDstOffset = i * strideHwk;
        uint16_t j = 0;
        for (j = 0; j < (uint16_t)(loopSize - 1); j++) {
            uint32_t srcoffset = iBlockOffset + j * hwkSrcStride;
            uint32_t dstoffset = iDstOffset + j * indexLength;
            Reg::Gather(srcReg, srcPtr + srcoffset, vIndexReg, preg);
            auto tmp = dstPtr + dstoffset;
            Reg::StoreUnAlign(tmp, srcReg, u0, indexLength);
            Reg::StoreUnAlignPost(tmp, u0, 0);
        }
        uint32_t srcoffset = iBlockOffset + j * hwkSrcStride;
        uint32_t dstoffset = iDstOffset + j * indexLength;
        Reg::Gather(srcReg, srcPtr + srcoffset, vIndexReg, pregTail);
        auto tmp = dstPtr + dstoffset;
        Reg::StoreUnAlign(tmp, srcReg, u0, indexLength);
        Reg::StoreUnAlignPost(tmp, u0, 0);
    }
}

template <typename DstT>
__simd_vf__ inline void Rearrange2GmScatterSimdVf(__ubuf__ DstT* srcPtr, __ubuf__ DstT* dstPtr,
                                                  __ubuf__ uint32_t* indexPtr, uint32_t sreg, uint32_t tailSreg,
                                                  uint16_t iterCin, uint16_t iterCout, uint8_t sregU8,
                                                  uint32_t coutDstStride, uint32_t hwkSrcStride, uint32_t cinSrcStride,
                                                  uint32_t cinDstStride, uint16_t indexLength,
                                                  bool enableVecRegWidthMin, uint32_t hwK)
{
    Reg::RegTensor<DstT> srcReg;
    Reg::RegTensor<uint32_t> vIndexReg;
    Reg::MaskReg preg = Reg::UpdateMask<DstT>(sreg);
    Reg::MaskReg pregTail = Reg::UpdateMask<DstT>(tailSreg);
    Reg::LoadAlign(vIndexReg, indexPtr);

    for (uint16_t cinIndex = 0; cinIndex < iterCin; cinIndex++) {
        uint32_t srcOffsetCin = enableVecRegWidthMin ?
                                    ((cinIndex / DOUBLE) * cinSrcStride + (cinIndex % DOUBLE) * indexLength) :
                                    (cinIndex * cinSrcStride);
        uint32_t dstOffsetCin = cinIndex * cinDstStride;
        for (uint16_t hwkIndex = 0; hwkIndex < static_cast<uint16_t>(hwK); hwkIndex++) {
            uint32_t hwkSrcOffset = hwkIndex * hwkSrcStride;
            uint32_t hwkDstOffset = hwkIndex;
            uint16_t coutIndex = 0;
            for (coutIndex = 0; coutIndex < static_cast<uint16_t>(iterCout - 1); coutIndex++) {
                uint32_t srcOffset = srcOffsetCin + hwkSrcOffset + coutIndex * sregU8;
                uint32_t dstOffset = dstOffsetCin + hwkDstOffset + coutIndex * coutDstStride;
                Reg::LoadAlign(srcReg, srcPtr + srcOffset);
                Reg::Scatter(dstPtr + dstOffset, srcReg, vIndexReg, preg);
            }
            uint32_t srcOffset = srcOffsetCin + hwkSrcOffset + coutIndex * sregU8;
            uint32_t dstOffset = dstOffsetCin + hwkDstOffset + coutIndex * coutDstStride;

            Reg::LoadAlign(srcReg, srcPtr + srcOffset);
            Reg::Scatter(dstPtr + dstOffset, srcReg, vIndexReg, pregTail);
        }
    }
}

template <typename DstT>
__simd_vf__ inline void Rearrange2GmScatterBaseNUndividedSimdVf(__ubuf__ DstT* srcPtr, __ubuf__ DstT* dstPtr,
                                                                __ubuf__ uint32_t* indexPtr, uint32_t sreg,
                                                                uint32_t tailSreg, uint16_t iterWk, uint16_t iterCout,
                                                                uint16_t wkSrcStride, uint16_t coutDstStride)
{
    Reg::RegTensor<DstT> srcReg;
    Reg::RegTensor<uint32_t> vIndexReg;
    Reg::MaskReg preg = Reg::UpdateMask<DstT>(sreg);
    Reg::MaskReg pregTail = Reg::UpdateMask<DstT>(tailSreg);
    Reg::LoadAlign(vIndexReg, indexPtr);

    for (uint16_t wkIndex = 0; wkIndex < iterWk; wkIndex++) {
        uint32_t wkSrcOffset = wkIndex * wkSrcStride;
        uint32_t wkDstOffset = wkIndex * BLOCK_CUBE;
        uint16_t coutIndex = 0;
        for (coutIndex = 0; coutIndex < static_cast<uint16_t>(iterCout - 1); coutIndex++) {
            uint32_t srcOffset = coutIndex * SREG_PROC_NUM + wkSrcOffset;
            uint32_t dstOffset = coutIndex * coutDstStride + wkDstOffset;
            Reg::LoadAlign(srcReg, srcPtr + srcOffset);
            Reg::Scatter(dstPtr + dstOffset, srcReg, vIndexReg, preg);
        }
        uint32_t srcOffsetTail = coutIndex * SREG_PROC_NUM + wkSrcOffset;
        uint32_t dstOffsetTail = coutIndex * coutDstStride + wkDstOffset;
        Reg::LoadAlign(srcReg, srcPtr + srcOffsetTail);
        Reg::Scatter(dstPtr + dstOffsetTail, srcReg, vIndexReg, pregTail);
    }
}

template <typename DstT>
__simd_vf__ inline void Rearrange2GmScatterDeterForNDHWCSimdVf(__ubuf__ DstT* srcPtr, __ubuf__ DstT* dstPtr,
                                                               __ubuf__ uint32_t* indexPtr, uint32_t sreg,
                                                               uint32_t tailSreg, uint16_t iterCin, uint16_t iterCout,
                                                               uint16_t iterHkWk, uint16_t hkWkSrcStride,
                                                               uint16_t cinSrcStride, uint16_t coutDstStride,
                                                               uint16_t hkWkDstStride)
{
    Reg::RegTensor<DstT> srcReg;
    Reg::RegTensor<uint32_t> vIndexReg;
    Reg::MaskReg preg = Reg::UpdateMask<DstT>(sreg);
    Reg::MaskReg pregTail = Reg::UpdateMask<DstT>(tailSreg);
    Reg::LoadAlign(vIndexReg, indexPtr);

    for (uint16_t cinIndex = 0; cinIndex < iterCin; cinIndex++) {
        uint32_t cinSrcOffset = cinIndex * cinSrcStride;
        uint32_t cinDstOffset = cinIndex * BLOCK_CUBE;
        for (uint16_t hkWkIndex = 0; hkWkIndex < iterHkWk; hkWkIndex++) {
            uint32_t hkWkSrcOffset = hkWkIndex * hkWkSrcStride;
            uint32_t hkWkDstOffset = hkWkIndex * hkWkDstStride;
            uint16_t coutIndex = 0;
            for (coutIndex = 0; coutIndex < static_cast<uint16_t>(iterCout - 1); coutIndex++) {
                uint32_t srcOffset = coutIndex * SREG_PROC_NUM + hkWkSrcOffset + cinSrcOffset;
                uint32_t dstOffset = coutIndex * coutDstStride + cinDstOffset + hkWkDstOffset;
                Reg::LoadAlign(srcReg, srcPtr + srcOffset);
                Reg::Scatter(dstPtr + dstOffset, srcReg, vIndexReg, preg);
            }
            uint32_t srcOffsetTail = coutIndex * SREG_PROC_NUM + hkWkSrcOffset + cinSrcOffset;
            uint32_t dstOffsetTail = coutIndex * coutDstStride + cinDstOffset + hkWkDstOffset;
            Reg::LoadAlign(srcReg, srcPtr + srcOffsetTail);
            Reg::Scatter(dstPtr + dstOffsetTail, srcReg, vIndexReg, pregTail);
        }
    }
}

template <typename DstT>
__simd_vf__ inline void Rearrange2GmScatterDeterForDHWCNSimdVf(__ubuf__ DstT* srcPtr, __ubuf__ DstT* dstPtr,
                                                               __ubuf__ uint32_t* indexPtr, uint32_t sreg,
                                                               uint32_t tailSreg, uint16_t iterCin, uint16_t iterCout,
                                                               uint16_t hkWkSrcStride, uint16_t cinSrcStride,
                                                               uint32_t srcStride, uint64_t baseCin, uint64_t coutNum,
                                                               uint32_t c0PerReg)
{
    Reg::RegTensor<DstT> srcReg;
    Reg::RegTensor<uint32_t> vIndexReg;
    Reg::MaskReg preg = Reg::UpdateMask<DstT>(sreg);
    Reg::MaskReg pregTail = Reg::UpdateMask<DstT>(tailSreg);
    Reg::LoadAlign(vIndexReg, indexPtr);

    for (uint32_t cinIndex = 0; cinIndex < iterCin; cinIndex++) {
        uint32_t cinSrcOffset = cinIndex * cinSrcStride;
        uint64_t cinDstOffset = cinIndex * BLOCK_CUBE * coutNum;
        for (uint32_t hkWkIndex = 0; hkWkIndex < srcStride; hkWkIndex++) {
            uint32_t hkWkSrcOffset = hkWkIndex * hkWkSrcStride;
            uint64_t hkWkDstOffset = hkWkIndex * baseCin * coutNum;
            uint16_t coutIndex = 0;
            for (coutIndex = 0; coutIndex < static_cast<uint16_t>(iterCout - 1); coutIndex++) {
                uint32_t srcOffset = coutIndex * SREG_PROC_NUM + hkWkSrcOffset + cinSrcOffset;
                uint32_t dstOffset = hkWkDstOffset + cinDstOffset + coutIndex * c0PerReg;
                Reg::LoadAlign(srcReg, srcPtr + srcOffset);
                Reg::Scatter(dstPtr + dstOffset, srcReg, vIndexReg, preg);
            }
            uint32_t srcOffsetTail = coutIndex * SREG_PROC_NUM + hkWkSrcOffset + cinSrcOffset;
            uint32_t dstOffsetTail = hkWkDstOffset + cinDstOffset + coutIndex * c0PerReg;
            Reg::LoadAlign(srcReg, srcPtr + srcOffsetTail);
            Reg::Scatter(dstPtr + dstOffsetTail, srcReg, vIndexReg, pregTail);
        }
    }
}

template <typename DstT>
__simd_vf__ inline void Rearrange2GmScatterDeterSimdVf(__ubuf__ DstT* srcPtr, __ubuf__ DstT* dstPtr,
                                                       __ubuf__ uint32_t* indexPtr, uint32_t sreg, uint32_t tailSreg,
                                                       uint16_t iterCin, uint16_t iterCout, uint16_t hkWkSrcStride,
                                                       uint16_t cinSrcStride, uint16_t cinDstStride,
                                                       uint16_t coutDstStride, uint32_t hwK)
{
    Reg::RegTensor<DstT> srcReg;
    Reg::RegTensor<uint32_t> vIndexReg;
    Reg::MaskReg preg = Reg::UpdateMask<DstT>(sreg);
    Reg::MaskReg pregTail = Reg::UpdateMask<DstT>(tailSreg);
    Reg::LoadAlign(vIndexReg, indexPtr);

    for (uint16_t cinIndex = 0; cinIndex < iterCin; cinIndex++) {
        uint32_t cinSrcOffset = cinIndex * cinSrcStride;
        uint32_t cinDstOffset = cinIndex * cinDstStride;
        for (uint16_t hkWkIndex = 0; hkWkIndex < static_cast<uint16_t>(hwK); hkWkIndex++) {
            uint32_t hkWkSrcOffset = hkWkIndex * hkWkSrcStride;
            uint32_t hkWkDstOffset = hkWkIndex;
            uint16_t coutIndex = 0;
            for (coutIndex = 0; coutIndex < static_cast<uint16_t>(iterCout - 1); coutIndex++) {
                uint32_t srcOffset = coutIndex * SREG_PROC_NUM + hkWkSrcOffset + cinSrcOffset;
                uint32_t dstOffset = coutIndex * coutDstStride + hkWkDstOffset + cinDstOffset;
                Reg::LoadAlign(srcReg, srcPtr + srcOffset);
                Reg::Scatter(dstPtr + dstOffset, srcReg, vIndexReg, preg);
            }
            uint32_t srcOffsetTail = coutIndex * SREG_PROC_NUM + hkWkSrcOffset + cinSrcOffset;
            uint32_t dstOffsetTail = coutIndex * coutDstStride + hkWkDstOffset + cinDstOffset;
            Reg::LoadAlign(srcReg, srcPtr + srcOffsetTail);
            Reg::Scatter(dstPtr + dstOffsetTail, srcReg, vIndexReg, pregTail);
        }
    }
}

static __aicore__ inline bool IsDivisible2(const uint64_t a) { return a == ((a >> 1) << 1); }

static __aicore__ inline void DivTwoNumersInHalf(uint64_t& a, uint64_t& b)
{
    // 能对半切就切，不能就切大的数
    if (IsDivisible2(b)) {
        b = b >> 1;
    } else if (IsDivisible2(a)) {
        a = a >> 1;
    } else if (b > a) {
        b = (b + 1) >> 1;
    } else {
        a = (a + 1) >> 1;
    }
    // 最小要为1， 不能是0
    a = a < 1 ? 1 : a;
    b = b < 1 ? 1 : b;
}

template <class Intf>
static __aicore__ inline void CalcL0cParams(Intf* self, bool tailCinExist)
{
    bool isNLoop = (self->ctx.lastNIdx_ != self->ctx.curNIdx_);
    // 若cin有尾块，在cin循环开始时对其进行赋值初始化
    if (tailCinExist && isNLoop && (self->ctx.curNIdx_ % self->ctx.cinHkWkLoop_ == 0)) {
        self->ctx.cinRemainLen_ = self->ctx.singleShapeCin_;
    }

    // LOC的搬运次数是nIter*mIter，当mIter循环时，head不应该发生变化
    if (isNLoop) {
        // 当N循环时，更新head和cinRemainLen的值，否则还按照上次循环的值作为head和cinRemainLen的值
        self->ctx.nLoopHead_ = self->ctx.head_;
        self->ctx.nLoopCinRemainLen_ = self->ctx.cinRemainLen_;
    }
    self->ctx.head_ = self->ctx.nLoopHead_;
    self->ctx.cinRemainLen_ = self->ctx.nLoopCinRemainLen_;
    return;
}

template <class Intf>
static __aicore__ inline void GatherDepthwise(Intf* self, uint32_t hwkLength, uint32_t srcSize, uint32_t strideHwk)
{
    uint16_t vLoop = AscendC::VECTOR_REG_WIDTH / sizeof(typename Intf::DstT);
    uint16_t loopSize = CeilDivision(hwkLength, vLoop);
    uint16_t indexLength = vLoop > hwkLength ? hwkLength : vLoop;

    uint32_t coutCin0 = self->ctx.baseUseM_ * BLOCK_CUBE;
    auto indexBuf = self->ctx.vecBuf_.template GetWithOffset<int32_t>(
        AscendC::VECTOR_REG_WIDTH >> FLOAT_SHIFT_SIZE, AscendC::TOTAL_UB_SIZE - AscendC::VECTOR_REG_WIDTH);
    auto indexPtr = (__ubuf__ uint32_t*)indexBuf[0].GetPhyAddr();
    auto srcPtr = (__ubuf__ typename Intf::DstT*)self->ctx.vecOutBuf_[0].GetPhyAddr();
    auto dstPtr = (__ubuf__ typename Intf::DstT*)self->ctx.vecOutBuf_[srcSize].GetPhyAddr();

    CreateVecIndex(indexBuf[0], (int32_t)0, indexLength); // 从0依次递增到indexLength
    PipeBarrier<PIPE_V>();
    Muls(indexBuf[0], indexBuf[0], (int32_t)coutCin0, indexLength); // 每个元素相乘coutCin0
    PipeBarrier<PIPE_V>();

    uint32_t sreg = indexLength;
    uint32_t sregTail = (hwkLength % vLoop == 0) ? indexLength : (hwkLength % vLoop);
    uint32_t hwkSrcStride = indexLength * coutCin0;
    GatherDepthwiseSimdVf<typename Intf::DstT>(srcPtr, dstPtr, indexPtr, sreg, sregTail, indexLength, loopSize,
                                               hwkSrcStride, strideHwk, self->ctx.baseUseM_);
    event_t eventIdVecToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventIdVecToMte3);
    WaitFlag<HardEvent::V_MTE3>(eventIdVecToMte3);
}

} // namespace ConvolutionBackpropFunc

#endif
