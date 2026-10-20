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
 * \file conv_bp_input_sub_func_group_transdata.h
 * \brief Group mode weight transdata for conv3d backprop input
 */

#ifndef CONV3D_BP_INPUT_SUB_FUNC_GROUP_TRANSDATA_H
#define CONV3D_BP_INPUT_SUB_FUNC_GROUP_TRANSDATA_H

#include "conv_bp_input_sub_func_utils.h"
#include "conv_bp_input_sub_func_sync.h"
#include "conv_bp_input_sub_func_index_calc.h"
#include "conv_bp_input_sub_func_vector_intrinsics.h"

using AscendC::LocalTensor;
using AscendC::NdDmaConfig;

namespace Convolution3DBackpropFunc {

template <class Intf>
static __aicore__ inline void InitUbZero4Group(Intf* self)
{
    // Set ndVecBuf to zero.
    // size is cout1G * hk * wk * cinG * BLOCK_CUBE * c0
    self->ctx.ndVecTensor_ = self->ctx.ndVecBuf_.template Get<typename Intf::SrcBT>();
    uint32_t groupHalfUbSize = self->ctx.tiling_->cout1G * self->ctx.tiling_->hkWk * self->ctx.tiling_->cin1G *
                                   BLOCK_CUBE * sizeof(typename Intf::SrcBT)
                               << self->ctx.tiling_->c0BitsB;
    Duplicate<typename Intf::SrcBT>(self->ctx.ndVecTensor_, 0, groupHalfUbSize / sizeof(typename Intf::SrcBT));
}

/*
 * B matrix format: [enlarge*coutPerGroup, cinPerGroup, 1, hk, wk] -> [enlarge*coutPerGroup, enlarge*cinPerGroup, hk,
 * wk]
 */
template <class Intf>
static __aicore__ inline void LoadUbDiag4GroupNCDHW(Intf* self, uint64_t srcGmOffset)
{
    if (unlikely(self->ctx.groupIterIdx_ == GetSubBlockIdx())) {
        uint32_t cinPerGroup = self->ctx.tiling_->cinG / self->ctx.tiling_->enlarge;
        uint32_t coutPerGroup = self->ctx.tiling_->coutG / self->ctx.tiling_->enlarge;
        // 因为扩维，所以是cinG
        uint64_t dstCoutGStride = (self->ctx.curEnlargeCin1_ * self->ctx.tiling_->hkWk) << SHIFT_BIT_4;
        // 因为对角化，所以dstEnlargeStride加上了cinPerGroup * hk * wk
        uint64_t dstEnlargeStride = coutPerGroup * dstCoutGStride + cinPerGroup * self->ctx.tiling_->hkWk;
        // NDDMA Loop0 params
        self->ctx.groupCopyParams_.loopInfo.loopSize[INDEX_0] = self->ctx.tiling_->hkWk;
        self->ctx.groupCopyParams_.loopInfo.loopSrcStride[INDEX_0] = 1;
        self->ctx.groupCopyParams_.loopInfo.loopDstStride[INDEX_0] = 1;
        // NDDMA Loop1 params
        self->ctx.groupCopyParams_.loopInfo.loopSize[INDEX_1] = cinPerGroup;
        self->ctx.groupCopyParams_.loopInfo.loopSrcStride[INDEX_1] = self->ctx.tiling_->dkHkWk;
        self->ctx.groupCopyParams_.loopInfo.loopDstStride[INDEX_1] = self->ctx.tiling_->hkWk;
        // NDDMA Loop2 params
        self->ctx.groupCopyParams_.loopInfo.loopSize[INDEX_2] = coutPerGroup;
        self->ctx.groupCopyParams_.loopInfo.loopSrcStride[INDEX_2] = cinPerGroup * self->ctx.tiling_->dkHkWk;
        self->ctx.groupCopyParams_.loopInfo.loopDstStride[INDEX_2] = dstCoutGStride;
        // NDDMA Loop3 params
        self->ctx.groupCopyParams_.loopInfo.loopSrcStride[INDEX_3] = coutPerGroup * cinPerGroup *
                                                                     self->ctx.tiling_->dkHkWk;
        self->ctx.groupCopyParams_.loopInfo.loopDstStride[INDEX_3] = dstEnlargeStride;
    }
    self->ctx.groupCopyParams_.loopInfo.loopSize[INDEX_3] = self->ctx.curEnlarge;
    DataCopy<typename Intf::SrcBT, GROUP_NDDMA_DIM_NUM, nddmaConfig>(
        self->ctx.ndVecTensor_, self->ctx.weightGlobal_[srcGmOffset], self->ctx.groupCopyParams_);
}

// vselr path: reversed NDDMA layout for Dn2Nz4GroupWithVselr
// UB layout: [cinPerGroup, coutPerGroup, hkWk] (reversed from baseline [coutPerGroup, cinPerGroup, hkWk])
// This matches the gather pattern of vselr: gather by cin0 across hkWk spatial positions
template <class Intf>
static __aicore__ inline void LoadUbDiag4GroupNCDHWVselr(Intf* self, uint64_t srcGmOffset)
{
    if (unlikely(self->ctx.groupIterIdx_ == GetSubBlockIdx())) {
        uint32_t cinPerGroup = self->ctx.tiling_->cinG / self->ctx.tiling_->enlarge;
        uint32_t coutPerGroup = self->ctx.tiling_->coutG / self->ctx.tiling_->enlarge;
        // dstCinGStride: stride between cin groups in UB (in elements)
        // = curEnlargeCout1_ * c0 * hkWk (reversed: cout is innermost after hkWk)
        uint64_t dstCinGStride = (DivCeilC0<Intf>(self, self->ctx.singleShapeCout_) <<
                                  self->ctx.tiling_->c0BitsB) * self->ctx.tiling_->hkWk;
        // dstEnlargeStride: diagonal stride for enlarge dimension
        uint64_t dstEnlargeStride = cinPerGroup * dstCinGStride + coutPerGroup * self->ctx.tiling_->hkWk;
        // NDDMA Loop0 params: hkWk contiguous
        self->ctx.groupCopyParams_.loopInfo.loopSize[INDEX_0] = self->ctx.tiling_->hkWk;
        self->ctx.groupCopyParams_.loopInfo.loopSrcStride[INDEX_0] = 1;
        self->ctx.groupCopyParams_.loopInfo.loopDstStride[INDEX_0] = 1;
        // NDDMA Loop1 params: coutPerGroup (reversed from baseline cinPerGroup)
        self->ctx.groupCopyParams_.loopInfo.loopSize[INDEX_1] = coutPerGroup;
        self->ctx.groupCopyParams_.loopInfo.loopSrcStride[INDEX_1] = cinPerGroup * self->ctx.tiling_->dkHkWk;
        self->ctx.groupCopyParams_.loopInfo.loopDstStride[INDEX_1] = self->ctx.tiling_->hkWk;
        // NDDMA Loop2 params: cinPerGroup (reversed from baseline coutPerGroup)
        self->ctx.groupCopyParams_.loopInfo.loopSize[INDEX_2] = cinPerGroup;
        self->ctx.groupCopyParams_.loopInfo.loopSrcStride[INDEX_2] = self->ctx.tiling_->dkHkWk;
        self->ctx.groupCopyParams_.loopInfo.loopDstStride[INDEX_2] = dstCinGStride;
        // NDDMA Loop3 params
        self->ctx.groupCopyParams_.loopInfo.loopSrcStride[INDEX_3] = coutPerGroup * cinPerGroup *
                                                                     self->ctx.tiling_->dkHkWk;
        self->ctx.groupCopyParams_.loopInfo.loopDstStride[INDEX_3] = dstEnlargeStride;
    }
    self->ctx.groupCopyParams_.loopInfo.loopSize[INDEX_3] = self->ctx.curEnlarge;
    DataCopy<typename Intf::SrcBT, GROUP_NDDMA_DIM_NUM, nddmaConfig>(
        self->ctx.ndVecTensor_, self->ctx.weightGlobal_[srcGmOffset], self->ctx.groupCopyParams_);
}

template <class Intf>
static __aicore__ inline void LoadUbDiag4GroupNDHWC(Intf* self, uint64_t srcGmOffset)
{
    if (unlikely(self->ctx.groupIterIdx_ == GetSubBlockIdx())) {
        uint32_t cinPerGroup = self->ctx.tiling_->cinG / self->ctx.tiling_->enlarge;
        uint32_t coutPerGroup = self->ctx.tiling_->coutG / self->ctx.tiling_->enlarge;
        uint64_t dstCoutGStride = (self->ctx.curEnlargeCin1_ * self->ctx.tiling_->hkWk) << SHIFT_BIT_4;
        // NDDMA Loop0 params
        self->ctx.groupCopyParams_.loopInfo.loopSize[INDEX_0] = cinPerGroup;
        self->ctx.groupCopyParams_.loopInfo.loopSrcStride[INDEX_0] = 1;
        self->ctx.groupCopyParams_.loopInfo.loopDstStride[INDEX_0] = self->ctx.tiling_->hkWk;
        // NDDMA Loop1 params
        self->ctx.groupCopyParams_.loopInfo.loopSize[INDEX_1] = self->ctx.tiling_->hkWk;
        self->ctx.groupCopyParams_.loopInfo.loopSrcStride[INDEX_1] = cinPerGroup;
        self->ctx.groupCopyParams_.loopInfo.loopDstStride[INDEX_1] = 1;
        // NDDMA Loop2 params
        self->ctx.groupCopyParams_.loopInfo.loopSize[INDEX_2] = coutPerGroup;
        self->ctx.groupCopyParams_.loopInfo.loopSrcStride[INDEX_2] = cinPerGroup * self->ctx.tiling_->dkHkWk;
        self->ctx.groupCopyParams_.loopInfo.loopDstStride[INDEX_2] = dstCoutGStride;
        // NDDMA Loop3 params
        self->ctx.groupCopyParams_.loopInfo.loopSrcStride[INDEX_3] = coutPerGroup * cinPerGroup *
                                                                     self->ctx.tiling_->dkHkWk;
        self->ctx.groupCopyParams_.loopInfo.loopDstStride[INDEX_3] = coutPerGroup * dstCoutGStride +
                                                                     cinPerGroup * self->ctx.tiling_->hkWk;
    }
    self->ctx.groupCopyParams_.loopInfo.loopSize[INDEX_3] = self->ctx.curEnlarge;
    DataCopy<typename Intf::SrcBT, GROUP_NDDMA_DIM_NUM, nddmaConfig>(
        self->ctx.ndVecTensor_, self->ctx.weightGlobal_[srcGmOffset], self->ctx.groupCopyParams_);
}

template <class Intf>
static __aicore__ inline void LoadUbDiag4GroupDHWCN(Intf* self, uint64_t srcGmOffset)
{
    if (unlikely(self->ctx.groupIterIdx_ == GetSubBlockIdx())) {
        uint32_t cinPerGroup = self->ctx.tiling_->cinG / self->ctx.tiling_->enlarge;
        uint32_t coutPerGroup = self->ctx.tiling_->coutG / self->ctx.tiling_->enlarge;
        uint64_t dstCoutGStride = (self->ctx.curEnlargeCin1_ * self->ctx.tiling_->hkWk) << SHIFT_BIT_4;
        // NDDMA Loop0 params
        self->ctx.groupCopyParams_.loopInfo.loopSize[INDEX_0] = coutPerGroup;
        self->ctx.groupCopyParams_.loopInfo.loopSrcStride[INDEX_0] = 1;
        self->ctx.groupCopyParams_.loopInfo.loopDstStride[INDEX_0] = dstCoutGStride;
        // NDDMA Loop1 params
        self->ctx.groupCopyParams_.loopInfo.loopSize[INDEX_1] = cinPerGroup;
        self->ctx.groupCopyParams_.loopInfo.loopSrcStride[INDEX_1] = self->ctx.tiling_->cout;
        self->ctx.groupCopyParams_.loopInfo.loopDstStride[INDEX_1] = self->ctx.tiling_->hkWk;
        // NDDMA Loop2 params
        self->ctx.groupCopyParams_.loopInfo.loopSize[INDEX_2] = self->ctx.tiling_->hkWk;
        self->ctx.groupCopyParams_.loopInfo.loopSrcStride[INDEX_2] = cinPerGroup * self->ctx.tiling_->cout;
        self->ctx.groupCopyParams_.loopInfo.loopDstStride[INDEX_2] = 1;
        // NDDMA Loop3 params
        self->ctx.groupCopyParams_.loopInfo.loopSrcStride[INDEX_3] = coutPerGroup;
        self->ctx.groupCopyParams_.loopInfo.loopDstStride[INDEX_3] = coutPerGroup * dstCoutGStride +
                                                                     cinPerGroup * self->ctx.tiling_->hkWk;
    }
    self->ctx.groupCopyParams_.loopInfo.loopSize[INDEX_3] = self->ctx.curEnlarge;
    DataCopy<typename Intf::SrcBT, GROUP_NDDMA_DIM_NUM, nddmaConfig>(
        self->ctx.ndVecTensor_, self->ctx.weightGlobal_[srcGmOffset], self->ctx.groupCopyParams_);
}

// vselr granularity: cout0 elements per gather/scatter pass (c0PerReg), decided by the
// register budget shared by the index tables and the gather data register:
//   c0PerReg * (1 + hkWk) uint16 entries <= VECTOR_REG_WIDTH / sizeof(IndexT) (= 128),
// where (1 + hkWk) is the index table row count (seed row + hkWk Adds rows, see
// SetIdx4Dn2NzWithVselr) and c0PerReg * hkWk is the gather data lane count (implied by
// the table budget). Start from c0 and binary-reduce, mirroring the forward conv
// InitVselrParams (conv_instr_opt_group_impl.h). The runtime dispatch in
// UseVselr4GroupTransdata only enables vselr for hkWk < 16, so this yields:
//   hkWk <= 7  -> c0PerReg = 16 (single pass per co1, 48 vs 96 instr per (cin1, cout1) block)
//   hkWk in [8, 15] -> c0PerReg = 8 (two passes per co1, current behavior)
template <class Intf>
static __aicore__ inline uint8_t CalcC0PerReg4Vselr(Intf* self)
{
    constexpr uint32_t idxRegCap = AscendC::VECTOR_REG_WIDTH / sizeof(typename Intf::IndexT);
    uint32_t c0PerReg = self->ctx.tiling_->c0;
    while (c0PerReg > 1 && c0PerReg * (self->ctx.tiling_->hkWk + 1) > idxRegCap) {
        c0PerReg >>= 1;
    }
    return static_cast<uint8_t>(c0PerReg);
}

// vselr index setup: generates gather (vselr) and scatter indices for Dn2Nz4GroupWithVselr.
//
// c0PerReg (from CalcC0PerReg4Vselr): each vselr/vscatter processes c0PerReg cout0
//   elements per register; Dn2Nz4GroupWithVselr runs c0 / c0PerReg passes per co1Index.
//   The resulting index tables hold c0PerReg * (1 + hkWk) uint16 entries and must fit
//   the 256B index buffer; this is guaranteed by CalcC0PerReg4Vselr together with the
//   hkWk < 16 eligibility check in UseVselr4GroupTransdata.
//
// scatterOffset = 272 (17 * 32B): bank-conflict avoidance padding in UB scatter stride.
//   The scatter stride = curEnlargeCin1_ * 16 * c0Bytes + 272, which rotates bank
//   access patterns to avoid 32B bank conflicts during DataCopyScatter.
//
// idxVselr[k][c] = k + c * hkWk: gathers element at position [c * hkWk + k] from source UB
// idxVscatter[k][c] = k * scatterStride + c: scatters to position [k * scatterStride + c] in dest UB
template <class Intf>
static __aicore__ inline void SetIdx4Dn2NzWithVselr(Intf* self, uint8_t c0PerReg)
{
    self->ctx.idxVselrTensor_ = self->ctx.idxVselrBuf_.template Get<typename Intf::IndexT>();
    self->ctx.idxVscatterTensor_ = self->ctx.idxVscatterBuf_.template Get<typename Intf::IndexT>();
    typename Intf::IndexT idxVselr = 0;
    typename Intf::IndexT idxVscatter = 0;
    for (uint8_t idx = 0; idx < c0PerReg; ++idx) {
        self->ctx.idxVselrTensor_.SetValue(idx, idxVselr);
        self->ctx.idxVscatterTensor_.SetValue(idx, idxVscatter);
        idxVselr += self->ctx.tiling_->hkWk;
        idxVscatter += 1;
    }

    event_t eventId = static_cast<event_t>(self->ctx.pipe_.FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(eventId);
    WaitFlag<HardEvent::S_V>(eventId);

    auto idxVselrAddr = (__ubuf__ typename Intf::IndexT*)self->ctx.idxVselrTensor_.GetPhyAddr();
    auto idxVscatterAddr = (__ubuf__ typename Intf::IndexT*)self->ctx.idxVscatterTensor_.GetPhyAddr();
    uint16_t repeatTimes = static_cast<uint16_t>(self->ctx.tiling_->hkWk);
    uint16_t numPerRepeat = c0PerReg;
    uint16_t dstOffset = c0PerReg;
    uint32_t mask = c0PerReg;
    typename Intf::IndexT idxVselrKStride = 1;
    uint32_t scatterOffset = VSELR_SCATTER_PAD_ELEMS;
    typename Intf::IndexT idxVscatterKStride = static_cast<typename Intf::IndexT>(
        ((self->ctx.curEnlargeCin1_ << SHIFT_BIT_4) << self->ctx.tiling_->c0BitsB) + scatterOffset);
    ExpandVselrIdxByStride<typename Intf::IndexT>(idxVselrAddr, idxVscatterAddr, repeatTimes, numPerRepeat, dstOffset,
                                                  mask, idxVselrKStride, idxVscatterKStride);
}

// vselr-based Dn2Nz transdata: uses Gather + Scatter instead of DataCopyGather.
//
// Algorithm:
//   For each nIndex (cin0 iteration, 0..nLoopTimes-1 where nLoopTimes = curEnlargeCin1_ * 16):
//     For each co1Index (cout1, 0..curEnlargeCout1_-1):
//       For each of c0/c0PerReg passes: gather c0PerReg elements via vselr index,
//         scatter to dst, dst += c0PerReg
//       (total c0=16 cout0 elements per co1Index)
//
// c0PerReg comes from CalcC0PerReg4Vselr; with c0 = 16 the pass count is 1 (hkWk <= 7)
// or 2 (hkWk in [8, 15]).
// mask = c0PerReg * hkWk: number of elements per gather/scatter
// dstNStride = c0 (=16): stride between cin0 iterations in dest
// srcCo0Stride = c0PerReg * hkWk: source stride between consecutive passes
// dstCo0Stride = c0PerReg: dest stride between passes within same co1Index
// scatterOffset = 272: bank-conflict avoidance (see SetIdx4Dn2NzWithVselr)
// dstCo1Stride = hkWk * (nLoopTimes * c0Bytes + scatterOffset) - c0: net dst advance per
//   co1Index is hkWk * kStride (the pass loop already advanced c0)
template <class Intf>
static __aicore__ inline void Dn2Nz4GroupWithVselr(Intf* self)
{
    uint8_t c0PerReg = CalcC0PerReg4Vselr<Intf>(self);
    uint8_t passCnt = static_cast<uint8_t>(self->ctx.tiling_->c0 / c0PerReg);
    if (unlikely(self->ctx.groupIterIdx_ == GetSubBlockIdx())) {
        SetIdx4Dn2NzWithVselr<Intf>(self, c0PerReg);
        PipeBarrier<PIPE_V>();
    }

    self->ctx.nzVecTensor_ = self->ctx.nzVecBuf_.template Get<typename Intf::SrcT>();
    auto dstAddr = (__ubuf__ typename Intf::SrcT*)self->ctx.nzVecTensor_.GetPhyAddr();
    auto srcAddr = (__ubuf__ typename Intf::SrcT*)self->ctx.ndVecTensor_.GetPhyAddr();
    auto vselrIndexAddr = (__ubuf__ typename Intf::IndexT*)self->ctx.idxVselrTensor_.GetPhyAddr();
    auto vscatterIndexAddr = (__ubuf__ typename Intf::IndexT*)self->ctx.idxVscatterTensor_.GetPhyAddr();

    uint32_t mask = c0PerReg * self->ctx.tiling_->hkWk;
    uint16_t nLoopTimes = self->ctx.curEnlargeCin1_ << SHIFT_BIT_4;
    uint16_t co1LoopTimes = static_cast<uint16_t>(DivCeilC0<Intf>(self, self->ctx.singleShapeCout_));
    uint32_t dstNStride = self->ctx.tiling_->c0;
    uint32_t srcCo0Stride = c0PerReg * self->ctx.tiling_->hkWk;
    uint32_t dstCo0Stride = c0PerReg;
    uint32_t scatterOffset = VSELR_SCATTER_PAD_ELEMS;
    uint32_t dstCo1Stride = self->ctx.tiling_->hkWk * ((nLoopTimes << self->ctx.tiling_->c0BitsB) + scatterOffset) -
        self->ctx.tiling_->c0;
    GatherScatterDn2Nz4Group<typename Intf::SrcT, typename Intf::IndexT>(vselrIndexAddr, vscatterIndexAddr, srcAddr,
                                                                         dstAddr, nLoopTimes, co1LoopTimes, passCnt,
                                                                         mask, dstNStride, srcCo0Stride, dstCo0Stride,
                                                                         dstCo1Stride);
}

template <class Intf>
static __aicore__ inline void SetGatherIdxDn2Nz(Intf* self)
{
    // cinG * hk * wk * 16 should be in uint16 range(ubSize constrain satisfy this)
    /* gen gather index for: [coutG, cinG, hk, wk] -> [coutG1, hk, wk, cinG1, cin0, cout0]
       [cinG * hk * wk * [0, 1, ..., c0 - 1] + 0 * hk * wk,
        cinG * hk * wk * [0, 1, ..., c0 - 1] + 1 * hk * wk,
        ...
        cinG * hk * wk * [0, 1, ..., c0 - 1] + (repeatTimes - 1) * hk * wk]
     */
    self->ctx.idxVecTensor_ = self->ctx.idxVecBuf_.template Get<typename Intf::IndexT>();
    typename Intf::IndexT idxVal = 0;
    // cinG * hk * wk * [0, 1, ..., c0 - 1]
    for (uint8_t idx = 0; idx < self->ctx.tiling_->c0; ++idx) {
        self->ctx.idxVecTensor_.SetValue(idx, idxVal);
        idxVal += static_cast<typename Intf::IndexT>((self->ctx.curEnlargeCin1_ * self->ctx.tiling_->hkWk)
                                                     << SHIFT_BIT_4);
    }

    event_t eventId = static_cast<event_t>(self->ctx.pipe_.FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(eventId);
    WaitFlag<HardEvent::S_V>(eventId);

    auto idxAddr = (__ubuf__ typename Intf::IndexT*)self->ctx.idxVecTensor_.GetPhyAddr();
    uint16_t repeatTimes = static_cast<uint16_t>(
        AscendC::VECTOR_REG_WIDTH / (sizeof(typename Intf::IndexT) << self->ctx.tiling_->c0BitsB) - 1);
    uint16_t numPerRepeat = self->ctx.tiling_->c0;
    uint16_t dstOffset = self->ctx.tiling_->c0;
    uint32_t mask = self->ctx.tiling_->c0;
    auto cinStride = static_cast<typename Intf::IndexT>(self->ctx.tiling_->hkWk);

    ExpandGatherIdxByStride<typename Intf::IndexT>(idxAddr, repeatTimes, numPerRepeat, dstOffset, mask, cinStride);
}

// baseline vgather Dn2Nz transdata, restricted to the current cout1 tile
// [cout1Start, cout1Start + cout1Count):
//   [coutG, cinG, hk, wk] -> [cinG1, hk, wk, coutG1, cout0, cin0]
//   其中coutG = enlarge * coutPerGroup, cinG = enlarge * cinPerGroup
//   gather index only need set once
//   src offsets stay absolute (the ND staging holds the full enlarged weight block),
//   dst offsets are tile-relative, so the NZ staging only holds this tile's cout1
//   blocks and CopyUb2L1 reads it from a tile-relative srcUbOffset. Partial cout
//   tiles (B1 sliding window, e.g. stepKk < kIter) no longer transpose the whole
//   window per tile.
template <class Intf>
static __aicore__ inline void Dn2Nz4Group(Intf* self, uint32_t cout1Start, uint32_t cout1Count)
{
    if (unlikely(self->ctx.groupIterIdx_ == GetSubBlockIdx())) {
        SetGatherIdxDn2Nz<Intf>(self);
        PipeBarrier<PIPE_V>();
    }

    uint32_t C0PerReg = AscendC::VECTOR_REG_WIDTH / (sizeof(typename Intf::IndexT) << self->ctx.tiling_->c0BitsB);
    uint16_t C0LoopTimes = BLOCK_CUBE / C0PerReg;
    uint32_t srcCout1GStride = (BLOCK_CUBE * self->ctx.curEnlargeCin1_ * self->ctx.tiling_->hkWk)
                               << self->ctx.tiling_->c0BitsB;
    uint32_t srcCin1GStride = C0PerReg * self->ctx.tiling_->hkWk;
    uint32_t dstCout1GStride = (self->ctx.tiling_->hkWk * self->ctx.curEnlargeCin1_ << self->ctx.tiling_->c0BitsB)
                               << SHIFT_BIT_4;
    uint32_t dstKStride = (self->ctx.curEnlargeCin1_ << self->ctx.tiling_->c0BitsB) << SHIFT_BIT_4;
    uint32_t dstCin1GStride = C0PerReg << self->ctx.tiling_->c0BitsB;

    self->ctx.nzVecTensor_ = self->ctx.nzVecBuf_.template Get<typename Intf::SrcBT>();

    auto idxAddr = (__ubuf__ typename Intf::IndexT*)self->ctx.idxVecTensor_.GetPhyAddr();
    auto srcAddr = (__ubuf__ typename Intf::SrcBT*)self->ctx.ndVecTensor_.GetPhyAddr();
    auto dstAddr = (__ubuf__ typename Intf::SrcBT*)self->ctx.nzVecTensor_.GetPhyAddr();

    // ub size is 253952, half is 126976, bfloat16 data num max is 63488, which is smaller than uint16_max.
    // that is full-window cout1G * hk * wk * cinG * BLOCK_CUBE * c0 < 63488; the tile-restricted
    // staging below is always <= the full-window size it is allocated for.
    uint16_t cout1GStart = static_cast<uint16_t>(cout1Start);
    uint16_t cout1GEnd = static_cast<uint16_t>(cout1Start + cout1Count);
    uint16_t hkWk = static_cast<uint16_t>(self->ctx.tiling_->hkWk);
    uint16_t cin1G = static_cast<uint16_t>(self->ctx.curEnlargeCin1_);
    uint16_t cin1GIterMax = cin1G * C0LoopTimes;

    GatherDn2Nz4Group<typename Intf::SrcBT, typename Intf::IndexT>(idxAddr, srcAddr, dstAddr, cout1GStart, cout1GEnd,
                                                                   hkWk, cin1GIterMax, srcCout1GStride, srcCin1GStride,
                                                                   dstCout1GStride, dstKStride, dstCin1GStride);
}

template <class Intf>
static __aicore__ inline void CopyUb2L14Group(Intf* self, uint32_t curCout1Size, uint32_t curCin1Cin0Size,
                                              uint32_t srcUbOffset, LocalTensor<typename Intf::SrcBT>& useB1Buf)
{
    // from [coutG1, hk, wk, cinG1, cin0, cout0] extract [curCout1Size, hk, wk, curCin1Cin0Size, cout0],
    // copy data from ub to L1
    DataCopyParams copyParams;
    copyParams.blockCount = curCout1Size * self->ctx.tiling_->hkWk;
    copyParams.blockLen = curCin1Cin0Size;
    copyParams.srcStride = (self->ctx.curEnlargeCin1_ << SHIFT_BIT_4) - curCin1Cin0Size;
    copyParams.dstStride = 0;
    DataCopy(useB1Buf, self->ctx.nzVecTensor_[srcUbOffset], copyParams);
}

// vselr path: UB to L1 copy with bank-conflict avoidance padding.
// scatterOffset = 17 (in unit of 32B): matches the 272-element scatterOffset used in
// Dn2Nz4GroupWithVselr (272 elements * 2 bytes = 544 bytes = 17 * 32B).
// The vselr scatter pattern leaves 17-block gaps between cout1 groups in UB,
// so srcStride must account for this when copying to L1.
template <class Intf>
static __aicore__ inline void CopyUb2L14GroupVselr(Intf* self, uint32_t curCout1Size, uint32_t curCin1Cin0Size,
                                                   uint32_t srcUbOffset, LocalTensor<typename Intf::SrcBT>& useB1Buf)
{
    DataCopyParams copyParams;
    copyParams.blockCount = curCout1Size * self->ctx.tiling_->hkWk;
    copyParams.blockLen = curCin1Cin0Size;
    uint32_t scatterOffset = VSELR_SCATTER_PAD_BLOCKS; // in unit of 32B
    copyParams.srcStride = (self->ctx.curEnlargeCin1_ << SHIFT_BIT_4) - curCin1Cin0Size + scatterOffset;
    copyParams.dstStride = 0;
    DataCopy(useB1Buf, self->ctx.nzVecTensor_[srcUbOffset], copyParams);
}

// vselr eligibility for the group weight transdata; decided once per B1 load in
// GroupTransdataWeight because the L1 read offset (srcUbOffset) depends on it.
// - 16-bit types (half/bfloat16) with NCDHW format only; others always use vgather
//   (DataCopyGather).
// - hkWk == 1: no perf benefit and vselr shows precision issue, use vgather.
// - hkWk >= 16: the vselr index buffer (c0PerReg*(1+hkWk) uint16 entries, see
//   CalcC0PerReg4Vselr) would overflow VECTOR_REG_WIDTH (128 entries), use vgather.
// - cin/oriGroup == 1 (depthwise-style single channel per group): weight block per
//   group is tiny, vselr instruction-issue overhead (UnAlign+Gather+Scatter per
//   c0PerReg cout x hkWk chunk) exceeds vgather, measured ~9-10% kernel regression; use
//   vgather. Multi-channel per group (e.g. 33) gains 8-16% from vselr.
// - NZ capacity guard: the vselr NZ staging is the full window with
//   VSELR_SCATTER_PAD_ELEMS padding per (cout1, hkWk) row; InitUbByteSize sizes
//   nzVecBuf_ accordingly, clipped to the remaining UB. When the runtime window does
//   not fit the allocated nzVecBuf_ (groupNzUbBytes_), fall back to vgather (its
//   unpadded staging always fits).
// The tile position does not gate vselr: the vselr staging always holds the full
// window (full-window NDDMA load and transdata, co1LoopTimes = DivCeilC0(singleShapeCout_))
// and CopyUb2L14GroupVselr reads the tile's blocks from the (cout1, cin1) offset computed
// in GroupTransdataWeight, so partial cout tiles (B1 sliding window) are handled by the
// offset read; they only pay the full-window transdata per B1 load step.
template <class Intf>
static __aicore__ inline bool UseVselr4GroupTransdata(Intf* self)
{
    constexpr bool canUseVselr = (Intf::Config::xType::format == Convolution3DBackprop::CubeFormat::NCDHW) &&
        (std::is_same<typename Intf::SrcT, half>::value ||
         std::is_same<typename Intf::SrcT, bfloat16_t>::value);
    bool useVselr = false;
    if constexpr (canUseVselr) {
        uint64_t rowElems = ((self->ctx.curEnlargeCin1_ << SHIFT_BIT_4) << self->ctx.tiling_->c0BitsB) +
                            VSELR_SCATTER_PAD_ELEMS;
        uint64_t nzNeedBytes = DivCeilC0<Intf>(self, self->ctx.singleShapeCout_) *
                               static_cast<uint64_t>(self->ctx.tiling_->hkWk) * rowElems *
                               sizeof(typename Intf::SrcT);
        useVselr = (self->ctx.tiling_->hkWk > 1 && self->ctx.tiling_->hkWk < 16) &&
            ((self->ctx.tiling_->cin / self->ctx.tiling_->oriGroup) > 1) &&
            (nzNeedBytes <= self->ctx.groupNzUbBytes_);
    }
    return useVselr;
}

template <class Intf>
static __aicore__ inline void GroupTransdataWeightCore(Intf* self, uint32_t curCinSize, uint32_t curCoutSize,
                                                       bool useVselr, uint32_t cout1Start, uint64_t srcGmOffset,
                                                       uint32_t srcUbOffset,
                                                       LocalTensor<typename Intf::SrcBT>& useB1Buf)
{
    uint32_t curCin1Cin0Size = AlignUp16(curCinSize);
    uint32_t curCout1Size = DivCeilC0<Intf>(self, curCoutSize);
    uint32_t curCin1Size = DivCeil16(curCinSize);

    // useVselr comes from UseVselr4GroupTransdata (called by GroupTransdataWeight), which
    // also derives srcUbOffset from the chosen NZ layout:
    // - vgather: tile-relative compacted staging, srcUbOffset keeps the cin1 term only.
    // - vselr: full-window padded staging, srcUbOffset additionally carries the tile's
    //   cout1 term (curCout1Idx * hkWk * rowElems).

#ifndef __CCE_KT_TEST__
    CvCrossCoreWait<Intf, PIPE_MTE1, PIPE_V>(self, FLAG_MTE1_ID_2);
#endif
    // vdup wait vgather
    if (self->ctx.groupIterIdx_ > GetSubBlockIdx()) {
        PipeBarrier<PIPE_V>();
    }
    InitUbZero4Group<Intf>(self); // vDup (pipe_v)

    // nddma wait vdup
    event_t eventId = static_cast<event_t>(self->ctx.pipe_.FetchEventID(HardEvent::V_MTE2));
    SetFlag<HardEvent::V_MTE2>(eventId);
    WaitFlag<HardEvent::V_MTE2>(eventId);
    if constexpr (Intf::Config::xType::format == Convolution3DBackprop::CubeFormat::NCDHW) {
        if (useVselr) {
            LoadUbDiag4GroupNCDHWVselr<Intf>(self, srcGmOffset); // NDDMA reversed layout (MTE2)
        } else {
            LoadUbDiag4GroupNCDHW<Intf>(self, srcGmOffset); // NDDMA (MTE2)
        }
    } else if constexpr (Intf::Config::xType::format == Convolution3DBackprop::CubeFormat::NDHWC) {
        LoadUbDiag4GroupNDHWC<Intf>(self, srcGmOffset);
    } else { // DHWCN
        LoadUbDiag4GroupDHWCN<Intf>(self, srcGmOffset);
    }

    // vgather wait nddma
    eventId = static_cast<event_t>(self->ctx.pipe_.FetchEventID(HardEvent::MTE2_V));
    SetFlag<HardEvent::MTE2_V>(eventId);
    WaitFlag<HardEvent::MTE2_V>(eventId);
    if (useVselr) {
        Dn2Nz4GroupWithVselr<Intf>(self); // vselr (pipe_v)
    } else {
        Dn2Nz4Group<Intf>(self, cout1Start, curCout1Size); // vGather (pipe_v), tile-restricted
    }

    // next loop SetValue wait current loop vGather
    eventId = static_cast<event_t>(self->ctx.pipe_.FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventId);
    WaitFlag<HardEvent::V_S>(eventId);

    // ub2l1 wait vgather
    eventId = static_cast<event_t>(self->ctx.pipe_.FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventId);
    WaitFlag<HardEvent::V_MTE3>(eventId);
    if (useVselr) {
        CopyUb2L14GroupVselr<Intf>(self, curCout1Size, curCin1Cin0Size, srcUbOffset, useB1Buf); // MOV_UB_TO_L1 (MTE3)
    } else {
        CopyUb2L14Group<Intf>(self, curCout1Size, curCin1Cin0Size, srcUbOffset, useB1Buf); // MOV_UB_TO_L1 (MTE3)
    }
#ifndef __CCE_KT_TEST__
    CvCrossCoreSet<Intf, PIPE_MTE3, PIPE_MTE1>(self, FLAG_MTE1_ID_1);
#endif
}

template <class Intf>
__aicore__ inline void GroupTransdataWeight(Intf* self, uint32_t kIdx, uint32_t curDkIdx)
{
    if (GetSubBlockIdx() != 0) {
        return;
    }

    LocalTensor<typename Intf::SrcBT> useB1Tbuf = GetB1Tbuf<Intf>(self, kIdx);

    uint32_t curCinIdx = self->ctx.curNIdx_ * self->ctx.tiling_->baseN;
    uint32_t curCinSize = CalcCurCinSizeB1(self, curCinIdx);
    uint32_t curCoutIdx = 0;
    uint32_t curCoutSize = 0;
    CalcCoutIndexAndSizeB1<Intf, false>(self, kIdx, curCoutIdx, curCoutSize);

    uint32_t curCin1Idx = (self->ctx.curCinStartIdx_ + curCinIdx) >> SHIFT_BIT_4;
    uint32_t curCout1Idx = (self->ctx.curCoutStartIdx_ + curCoutIdx) >> self->ctx.tiling_->c0BitsB;

    uint64_t srcGmOffset = 0;
    if constexpr (Intf::Config::xType::format == Convolution3DBackprop::CubeFormat::NCDHW) {
        srcGmOffset = static_cast<uint64_t>(curDkIdx) * self->ctx.tiling_->hkWk;
    } else if (Intf::Config::xType::format == Convolution3DBackprop::CubeFormat::NDHWC) {
        srcGmOffset = static_cast<uint64_t>(curDkIdx) * self->ctx.tiling_->hkWk * self->ctx.tiling_->cinG /
                      self->ctx.tiling_->enlarge;
    } else { // DHWCN
        srcGmOffset = static_cast<uint64_t>(curDkIdx) * self->ctx.tiling_->hkWk * self->ctx.tiling_->cinG /
                      self->ctx.tiling_->enlarge * self->ctx.tiling_->cout;
    }
    // L1 read offset into the NZ staging:
    // - vgather: staging is tile-relative (Dn2Nz4Group only transposes [cout1Start,
    //   cout1Start + cout1Count) and compacts it at the buffer front), so only the
    //   cin1 term is needed.
    // - vselr: staging holds the full window with VSELR_SCATTER_PAD_ELEMS padding per
    //   (cout1, hkWk) row (cout1 block g starts at g * hkWk * rowElems), so the tile's
    //   blocks are additionally read at its cout1 position. This mirrors the cout term
    //   of the pre-vselr baseline offset, adjusted for the scatter padding.
    uint32_t srcUbOffset = curCin1Idx << self->ctx.tiling_->c0BitsB << SHIFT_BIT_4;
    bool useVselr = UseVselr4GroupTransdata<Intf>(self);
    if (useVselr) {
        uint64_t rowElems = ((self->ctx.curEnlargeCin1_ << SHIFT_BIT_4) << self->ctx.tiling_->c0BitsB) +
                            VSELR_SCATTER_PAD_ELEMS;
        srcUbOffset += static_cast<uint32_t>(static_cast<uint64_t>(curCout1Idx) * self->ctx.tiling_->hkWk * rowElems);
    }
    // 调用指令不支持hif8，暂时隔离开，否则编译不通过
    if constexpr (!std::is_same<typename Intf::SrcBT, hifloat8_t>::value &&
                  !std::is_same<typename Intf::SrcBT, fp8_e4m3fn_t>::value &&
                  !std::is_same<typename Intf::SrcBT, int8_t>::value) {
        GroupTransdataWeightCore<Intf>(self, curCinSize, curCoutSize, useVselr, curCout1Idx, srcGmOffset, srcUbOffset,
                                       useB1Tbuf);
    }
}

} // namespace Convolution3DBackpropFunc

#endif
