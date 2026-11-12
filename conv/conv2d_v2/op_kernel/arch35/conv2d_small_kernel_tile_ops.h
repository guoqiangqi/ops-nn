/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * Stateless tile-layer operations shared by all conv2d small-kernel pipelines.
 * Each struct is an independent functor exposed via operator(); no state is
 * retained between calls.
 *
 * Ported from ops-nn conv2d_small_kernel{,_parallelism,_fm_partload}.h, keeping
 * the FULL feature set: NCHW/NHWC in/out, FRACTAL_Z/NCHW weight, groups>1,
 * dual-output, inner-batch, per-channel scale and vector relu.
 */
#ifndef CONV2D_SMALL_KERNEL_TILE_OPS_H
#define CONV2D_SMALL_KERNEL_TILE_OPS_H

#include "conv2d_small_kernel_common.h"
#include "conv2d_small_kernel_block_ctx.h"

namespace small_conv {

// fmap load window for a block (M-mode: full-width; HW-mode: H/W window)
struct FmapRange {
    uint32_t curHi;
    int32_t padTop;
    int32_t padBottom;
    uint32_t hiStart;
    uint32_t curWi;
    int32_t padLeft;
    int32_t padRight;
    uint32_t wiStart;
    uint32_t orgWin;
};

struct Load3DCtx {
    uint64_t xtBase;
    uint64_t xmTmp;
};

// ---------------------------------------------------------------- fmap range
template <typename BlockCtx, typename TilingData>
struct ResolveFmapRangeTool {
    __aicore__ inline FmapRange operator()(const BlockCtx& bc, const TilingData& tiling) const
    {
        FmapRange r;
        if constexpr (BlockCtx::isHw) {
            uint32_t hiStart = bc.hoIdxStart * tiling.strideH;
            uint32_t hiEnd = hiStart + (bc.actualHo - 1) * tiling.strideH + tiling.dilationH * (tiling.kh - 1);
            bool topPad = (hiStart < tiling.padTop);
            bool botPad = (hiEnd >= static_cast<uint32_t>(tiling.hin) + tiling.padTop);
            r.padTop = topPad ? static_cast<int32_t>(tiling.padTop - hiStart) : 0;
            r.padBottom = botPad ?
                              static_cast<int32_t>(hiEnd - (static_cast<uint32_t>(tiling.hin) + tiling.padTop) + 1) :
                              0;
            r.hiStart = topPad ? 0 : (hiStart - tiling.padTop);
            r.curHi = hiEnd - hiStart + 1 - static_cast<uint32_t>(r.padTop) - static_cast<uint32_t>(r.padBottom);

            uint32_t wiStart = bc.woIdxStart * tiling.strideW;
            uint32_t wiEnd = wiStart + (bc.actualWo - 1) * tiling.strideW + tiling.dilationW * (tiling.kw - 1);
            bool leftPad = (wiStart < tiling.padLeft);
            bool rightPad = (wiEnd >= static_cast<uint32_t>(tiling.win) + tiling.padLeft);
            r.padLeft = leftPad ? static_cast<int32_t>(tiling.padLeft - wiStart) : 0;
            r.padRight = rightPad ?
                             static_cast<int32_t>(wiEnd - (static_cast<uint32_t>(tiling.win) + tiling.padLeft) + 1) :
                             0;
            r.wiStart = leftPad ? 0 : (wiStart - tiling.padLeft);
            r.curWi = wiEnd - wiStart + 1 - static_cast<uint32_t>(r.padLeft) - static_cast<uint32_t>(r.padRight);
            r.orgWin = r.curWi;
        } else {
            uint32_t orgWo = static_cast<uint32_t>(tiling.wout);
            uint32_t hoStart = bc.mIdxStart / orgWo;
            uint32_t hoEnd = (bc.mIdxStart + bc.actualM - 1) / orgWo;
            uint32_t hiStart = hoStart * tiling.strideH;
            uint32_t hiEnd = hoEnd * tiling.strideH + tiling.dilationH * (tiling.kh - 1);
            bool topPad = (hiStart < tiling.padTop);
            bool botPad = (hiEnd >= static_cast<uint32_t>(tiling.hin) + tiling.padTop);
            r.padTop = topPad ? static_cast<int32_t>(tiling.padTop - hiStart) : 0;
            r.padBottom = botPad ?
                              static_cast<int32_t>(hiEnd - (static_cast<uint32_t>(tiling.hin) + tiling.padTop) + 1) :
                              0;
            r.hiStart = topPad ? 0 : (hiStart - tiling.padTop);
            r.curHi = hiEnd - hiStart + 1 - static_cast<uint32_t>(r.padTop) - static_cast<uint32_t>(r.padBottom);

            r.orgWin = static_cast<uint32_t>(tiling.win);
            r.curWi = r.orgWin;
            r.padLeft = static_cast<int32_t>(tiling.padLeft);
            r.padRight = static_cast<int32_t>(tiling.padRight);
            r.wiStart = 0;
        }
        return r;
    }
};

// ----------------------------------------------------------------- L1 layout
// Full dual-output offset chain (mirrors ops-nn SetupL1Layout / SetupL1SplitLayout).
template <typename BlockCtx, typename TilingData>
struct ComputeL1LayoutTool {
    __aicore__ inline L1Layout operator()(const TilingData& tiling, uint32_t al1BufCount, uint32_t al1ElemPerBuf,
                                          uint32_t bl1ElemCount) const
    {
        L1Layout l1;
        uint32_t al1BufBytes = al1ElemPerBuf * sizeof(typename BlockCtx::FmapT);
        l1.al1ElemCount = al1BufCount * al1ElemPerBuf;
        l1.al1BufBytes = al1BufBytes;
        l1.bl1ElemCount = bl1ElemCount;
        l1.bl1OffBytes = al1BufCount * al1BufBytes;

        uint32_t afterBl1 = l1.bl1OffBytes + l1.bl1ElemCount * sizeof(typename BlockCtx::WeightT);
        l1.biasL1OffBytes = static_cast<uint32_t>(AlignB(afterBl1, ADDR_ALIGN_SIZE));
        uint32_t afterBias = tiling.hasBias ?
                                 l1.biasL1OffBytes + tiling.singleCoreCo * sizeof(typename BlockCtx::L0cT) :
                                 afterBl1;
        l1.scale0L1OffBytes = static_cast<uint32_t>(AlignB(afterBias, ADDR_ALIGN_SIZE));
        uint32_t afterScale0 = tiling.quantMode0 == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT) ?
                                   l1.scale0L1OffBytes + tiling.singleCoreCo * sizeof(uint64_t) :
                                   afterBias;
        l1.reluWeight0L1OffBytes = static_cast<uint32_t>(AlignB(afterScale0, ADDR_ALIGN_SIZE));
        uint32_t afterReluWeight0 = tiling.reluMode0 == static_cast<uint8_t>(ReluMode::VECTOR_RELU) ?
                                        l1.reluWeight0L1OffBytes + tiling.singleCoreCo * sizeof(float) :
                                        afterScale0;
        l1.scale1L1OffBytes = static_cast<uint32_t>(AlignB(afterReluWeight0, ADDR_ALIGN_SIZE));
        uint32_t afterScale1 = tiling.quantMode1 == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT) ?
                                   l1.scale1L1OffBytes + tiling.singleCoreCo * sizeof(uint64_t) :
                                   afterReluWeight0;
        l1.reluWeight1L1OffBytes = static_cast<uint32_t>(AlignB(afterScale1, ADDR_ALIGN_SIZE));
        l1.endBytes = tiling.reluMode1 == static_cast<uint8_t>(ReluMode::VECTOR_RELU) ?
                          l1.reluWeight1L1OffBytes + tiling.singleCoreCo * sizeof(float) :
                          afterScale1;
        return l1;
    }
};

// -------------------------------------------------------------- Global setup
template <typename BlockCtx, typename TilingData>
struct SetupGmTool {
    __aicore__ inline void operator()(
        const BlockCtx& bc, const TilingData& tiling, GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR y,
        const ExtendParams* ep, uint32_t groupIter, uint32_t groupCoutOff, uint32_t groupChanOff,
        GlobalTensor<typename BlockCtx::FmapT>& fmapGm, GlobalTensor<typename BlockCtx::WeightT>& filterGm,
        GlobalTensor<typename BlockCtx::BiasT>& biasGm, GlobalTensor<typename BlockCtx::OutputT>& outputGm,
        GlobalTensor<typename BlockCtx::Output1T>& output1Gm, GlobalTensor<uint64_t>& scale0Gm,
        GlobalTensor<uint64_t>& scale1Gm, GlobalTensor<float>& reluWeight0Gm, GlobalTensor<float>& reluWeight1Gm) const
    {
        using FmapT = typename BlockCtx::FmapT;
        using WeightT = typename BlockCtx::WeightT;
        using BiasT = typename BlockCtx::BiasT;
        using OutputT = typename BlockCtx::OutputT;
        using Output1T = typename BlockCtx::Output1T;

        uint64_t hwIn = static_cast<uint64_t>(tiling.hin) * tiling.win;
        uint64_t hwOut = static_cast<uint64_t>(tiling.hout) * tiling.wout;

        // fmap: batch + group channel offset (hi/wi offsets applied by Load tools).
        uint64_t groupFmapOff;
        if constexpr (BlockCtx::isNHWCin) {
            groupFmapOff = groupChanOff;
        } else {
            groupFmapOff = static_cast<uint64_t>(groupChanOff) * hwIn;
        }
        uint64_t batchFmapOff = static_cast<uint64_t>(bc.batchStart) * tiling.cin * hwIn;
        fmapGm.SetGlobalBuffer(reinterpret_cast<__gm__ FmapT*>(x) + batchFmapOff + groupFmapOff, tiling.cin * hwIn);

        // weight: FRACTAL_Z uses [k1, n1, GN0, GK0]; NCHW uses nIdx * cin * khkw.
        if constexpr (BlockCtx::weightFmt == ConvFormat::NCHW) {
            uint32_t khkw = tiling.kh * tiling.kw;
            uint64_t wtOff = static_cast<uint64_t>(groupCoutOff + bc.nIdxStart) * tiling.singleCoreCi * khkw;
            filterGm.SetGlobalBuffer(reinterpret_cast<__gm__ WeightT*>(filter) + wtOff,
                                     tiling.singleCoreCo * tiling.singleCoreCi * khkw);
        } else {
            uint32_t n1PerGroup = static_cast<uint32_t>(AlignB(bc.groupCoutStep, GN0)) / GN0;
            uint64_t weightOneIterNz = static_cast<uint64_t>(bc.k1Total) * n1PerGroup * GN0 * BlockCtx::GK0;
            uint64_t weightOffset = (static_cast<uint64_t>(bc.groupIdx) * bc.groupBlockStride + groupIter) *
                                    weightOneIterNz;
            filterGm.SetGlobalBuffer(reinterpret_cast<__gm__ WeightT*>(filter) + weightOffset,
                                     static_cast<uint64_t>(bc.k1Total) * n1PerGroup * GN0 * BlockCtx::GK0);
        }

        // bias: nIdx + group cout offset.
        if (tiling.hasBias) {
            biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ BiasT*>(bias) + groupCoutOff + bc.nIdxStart, bc.actualCo);
        }
        // scale / relu GM for the fixpipe (scalar quant / relu read from GM).
        if (tiling.quantMode0 == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT)) {
            scale0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(ep->scale0) + groupCoutOff + bc.nIdxStart,
                                     bc.actualCo);
        } else if (tiling.quantMode0 == static_cast<uint8_t>(QuantModeType::SCALAR_QUANT)) {
            scale0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(ep->scale0));
        }
        if (tiling.reluMode0 == static_cast<uint8_t>(ReluMode::VECTOR_RELU)) {
            reluWeight0Gm.SetGlobalBuffer(
                reinterpret_cast<__gm__ float*>(ep->reluWeight0) + groupCoutOff + bc.nIdxStart, bc.actualCo);
        } else if (tiling.reluMode0 == static_cast<uint8_t>(ReluMode::SCALAR_RELU)) {
            reluWeight0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ep->reluWeight0));
        }
        if (tiling.dualOutput) {
            if (tiling.quantMode1 == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT)) {
                scale1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(ep->scale1) + groupCoutOff + bc.nIdxStart,
                                         bc.actualCo);
            } else if (tiling.quantMode1 == static_cast<uint8_t>(QuantModeType::SCALAR_QUANT)) {
                scale1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(ep->scale1));
            }
            if (tiling.reluMode1 == static_cast<uint8_t>(ReluMode::VECTOR_RELU)) {
                reluWeight1Gm.SetGlobalBuffer(
                    reinterpret_cast<__gm__ float*>(ep->reluWeight1) + groupCoutOff + bc.nIdxStart, bc.actualCo);
            } else if (tiling.reluMode1 == static_cast<uint8_t>(ReluMode::SCALAR_RELU)) {
                reluWeight1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ep->reluWeight1));
            }
        }

        // output: batch + nIdx + m/ho/wo.
        uint64_t effectiveCout = (tiling.strideWriteDstStride != 0) ? tiling.total_shape_cout : tiling.cout;
        uint64_t batchOutOff = static_cast<uint64_t>(bc.curBatchIdx) * hwOut * effectiveCout;
        if constexpr (BlockCtx::isNHWCout) {
            uint64_t nOutOff = groupCoutOff + bc.nIdxStart;
            uint64_t outOff = (BlockCtx::isHw ? (bc.hoIdxStart * tiling.wout + bc.woIdxStart) : bc.mIdxStart);
            outputGm.SetGlobalBuffer(
                reinterpret_cast<__gm__ OutputT*>(y) + batchOutOff + nOutOff + outOff * effectiveCout, bc.actualCo);
        } else {
            uint64_t nOutOff = (groupCoutOff + bc.nIdxStart) * hwOut;
            uint64_t outOff = (BlockCtx::isHw ? (bc.hoIdxStart * tiling.wout + bc.woIdxStart) : bc.mIdxStart);
            outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ OutputT*>(y) + batchOutOff + nOutOff + outOff,
                                     bc.actualCo * hwOut);
        }
        if (tiling.dualOutput) {
            if constexpr (BlockCtx::isNHWCout) {
                uint64_t nOutOff = groupCoutOff + bc.nIdxStart;
                uint64_t outOff = (BlockCtx::isHw ? (bc.hoIdxStart * tiling.wout + bc.woIdxStart) : bc.mIdxStart);
                output1Gm.SetGlobalBuffer(
                    reinterpret_cast<__gm__ Output1T*>(ep->y1) + batchOutOff + nOutOff + outOff * effectiveCout,
                    bc.actualCo);
            } else {
                uint64_t nOutOff = (groupCoutOff + bc.nIdxStart) * hwOut;
                uint64_t outOff = (BlockCtx::isHw ? (bc.hoIdxStart * tiling.wout + bc.woIdxStart) : bc.mIdxStart);
                output1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ Output1T*>(ep->y1) + batchOutOff + nOutOff + outOff,
                                          bc.actualCo * hwOut);
            }
        }
    }
};

// -------------------------------------------------------------- fmap L1 load
template <typename BlockCtx, typename TilingData>
struct LoadFmapL1Tool {
    __aicore__ inline void operator()(const BlockCtx& bc, const TilingData& tiling, const FmapRange& r,
                                      const GlobalTensor<typename BlockCtx::FmapT>& fmapGm,
                                      LocalTensor<typename BlockCtx::FmapT>& al1) const
    {
        using FmapT = typename BlockCtx::FmapT;
        if constexpr (BlockCtx::isNHWCin) {
            Nd2NzParams p;
            if constexpr (BlockCtx::isHw) {
                if (r.curWi == static_cast<uint32_t>(tiling.win)) {
                    p.ndNum = 1;
                    p.nValue = r.curHi * r.orgWin;
                    p.srcNdMatrixStride = 0;
                    p.dstNzMatrixStride = 0;
                } else {
                    p.ndNum = r.curHi;
                    p.nValue = r.curWi;
                    p.srcNdMatrixStride = static_cast<uint32_t>(tiling.win * tiling.cin);
                    p.dstNzMatrixStride = r.curWi * BlockCtx::GK0;
                }
                p.dValue = static_cast<uint32_t>(tiling.cin);
                p.srcDValue = static_cast<uint32_t>(tiling.cin);
                p.dstNzC0Stride = r.curHi * r.orgWin;
                p.dstNzNStride = 1;
                uint64_t gmOff = static_cast<uint64_t>(r.hiStart) * tiling.win * tiling.cin +
                                 static_cast<uint64_t>(r.wiStart) * tiling.cin;
                DataCopy(al1, fmapGm[gmOff], p);
            } else {
                // M-mode: per group iteration only this group's channels are
                // resident in L1 (singleCoreCi == groupCinStep), so dValue must
                // be the per-group channel count, NOT the full tiling.cin.
                const uint32_t ib = BlockCtx::isInnerBatch() ? bc.curIb : 1;
                const uint32_t rows = r.curHi * r.orgWin;
                if constexpr (BlockCtx::isInnerBatch() && BlockCtx::isKernel1x1Ib()) {
                    // 1x1 merged: destination merges the ib maps into ONE big NZ
                    // matrix (dstNzC0Stride/dstNzMatrixStride, legacy parity); the
                    // SOURCE stays ib separate Nd matrices — NHWC maps are not
                    // one contiguous N run: each row is cin apart inside a map and
                    // maps are cin*hin*win apart.
                    p.ndNum = ib;
                    p.nValue = rows;
                    p.dValue = bc.groupCinStep;
                    p.srcDValue = static_cast<uint32_t>(tiling.cin);
                    p.srcNdMatrixStride = static_cast<uint32_t>(tiling.cin) * tiling.hin * tiling.win;
                    p.dstNzC0Stride = ib * rows;
                    p.dstNzNStride = 1;
                    p.dstNzMatrixStride = rows * BlockCtx::GK0Fmap;
                } else if constexpr (BlockCtx::isInnerBatch()) {
                    // MULTI: each map keeps its own NZ matrix; dstNzMatrixStride
                    // is the per-map matrix size (fmap-k0 aligned).
                    p.ndNum = ib;
                    p.nValue = rows;
                    p.dValue = bc.groupCinStep;
                    p.srcDValue = static_cast<uint32_t>(tiling.cin);
                    p.srcNdMatrixStride = ib > 1 ? static_cast<uint32_t>(tiling.cin) * r.curHi * r.orgWin : 0;
                    p.dstNzC0Stride = rows;
                    p.dstNzNStride = 1;
                    p.dstNzMatrixStride = ib > 1 ? bc.cinAlignedFmap * rows : 0;
                } else {
                    p.ndNum = 1;
                    p.nValue = r.curHi * r.orgWin;
                    p.dValue = bc.groupCinStep;
                    p.srcDValue = static_cast<uint32_t>(tiling.cin);
                    p.srcNdMatrixStride = 0;
                    p.dstNzC0Stride = r.curHi * r.orgWin;
                    p.dstNzNStride = 1;
                    p.dstNzMatrixStride = 0;
                }
                uint64_t gmOff = static_cast<uint64_t>(r.hiStart) * r.orgWin * tiling.cin;
                DataCopy(al1, fmapGm[gmOff], p);
            }
        } else {
            Dn2NzParams p;
            if constexpr (BlockCtx::isHw) {
                if (r.curWi == static_cast<uint32_t>(tiling.win)) {
                    p.dnNum = 1;
                    p.nValue = r.curHi * r.orgWin;
                    p.srcDnMatrixStride = 0;
                    p.dstNzMatrixStride = 0;
                } else {
                    p.dnNum = r.curHi;
                    p.nValue = r.curWi;
                    p.srcDnMatrixStride = static_cast<uint32_t>(tiling.win);
                    p.dstNzMatrixStride = r.curWi * BlockCtx::GK0;
                }
                p.dValue = static_cast<uint32_t>(tiling.cin);
                p.srcDValue = static_cast<uint32_t>(tiling.hin * tiling.win);
                p.dstNzC0Stride = r.curHi * r.orgWin;
                p.dstNzNStride = 1;
                uint64_t gmOff = static_cast<uint64_t>(r.hiStart) * tiling.win + r.wiStart;
                DataCopy(al1, fmapGm[gmOff], p);
            } else {
                // M-mode: per group iteration only this group's channels are
                // resident in L1 (singleCoreCi == groupCinStep), so dValue must
                // be the per-group channel count, NOT the full tiling.cin.
                const uint32_t ibN = BlockCtx::isInnerBatch() ? bc.curIb : 1;
                const uint32_t rowsN = r.curHi * r.orgWin;
                if constexpr (BlockCtx::isInnerBatch() && BlockCtx::isKernel1x1Ib()) {
                    // 1x1 merged: destination strides merge the ib maps into ONE
                    // big NZ matrix (legacy parity); the SOURCE is ib separate Dn
                    // matrices — NCHW rows are contiguous only inside one channel
                    // plane, so maps can never be one contiguous N run.
                    p.dnNum = ibN;
                    p.nValue = rowsN;
                    p.dValue = bc.groupCinStep;
                    p.srcDValue = static_cast<uint32_t>(tiling.hin * tiling.win);
                    p.srcDnMatrixStride = static_cast<uint32_t>(tiling.cin) * tiling.hin * tiling.win;
                    p.dstNzC0Stride = ibN * rowsN;
                    p.dstNzNStride = 1;
                    p.dstNzMatrixStride = rowsN * BlockCtx::GK0Fmap;
                } else if constexpr (BlockCtx::isInnerBatch()) {
                    p.dnNum = ibN;
                    p.nValue = rowsN;
                    p.dValue = bc.groupCinStep;
                    p.srcDnMatrixStride = ibN > 1 ? static_cast<uint32_t>(tiling.cin) * tiling.hin * tiling.win : 0;
                    p.srcDValue = static_cast<uint32_t>(tiling.hin * tiling.win);
                    p.dstNzC0Stride = rowsN;
                    p.dstNzNStride = 1;
                    p.dstNzMatrixStride = ibN > 1 ? bc.cinAlignedFmap * rowsN : 0;
                } else {
                    p.dnNum = 1;
                    p.nValue = r.curHi * r.orgWin;
                    p.dValue = bc.groupCinStep;
                    p.srcDnMatrixStride = 0;
                    p.srcDValue = static_cast<uint32_t>(tiling.hin * tiling.win);
                    p.dstNzC0Stride = r.curHi * r.orgWin;
                    p.dstNzNStride = 1;
                    p.dstNzMatrixStride = 0;
                }
                uint64_t gmOff = static_cast<uint64_t>(r.hiStart) * r.orgWin;
                DataCopy(al1, fmapGm[gmOff], p);
            }
        }
    }
};

// ------------------------------------------------------------ weight L1 load
template <typename BlockCtx, typename TilingData>
struct LoadWeightL1Tool {
    __aicore__ inline void operator()(const BlockCtx& bc, const TilingData& tiling,
                                      const GlobalTensor<typename BlockCtx::WeightT>& filterGm,
                                      LocalTensor<typename BlockCtx::WeightT>& bl1) const
    {
        using WeightT = typename BlockCtx::WeightT;
        uint32_t bl1ElemCount = bc.k1Total * bc.n1PerCore * GN0 * BlockCtx::GK0;
        if constexpr (BlockCtx::weightFmt == ConvFormat::NCHW) {
            uint32_t khkw = tiling.kh * tiling.kw;
            if (khkw == 1) {
                Nd2NzParams p;
                p.ndNum = 1;
                p.nValue = bc.actualCo;
                p.dValue = tiling.singleCoreCi;
                p.srcNdMatrixStride = 0;
                p.srcDValue = tiling.singleCoreCi;
                p.dstNzC0Stride = bc.n1PerCore * GN0;
                p.dstNzNStride = 1;
                p.dstNzMatrixStride = 0;
                DataCopy(bl1, filterGm[0], p);
            } else {
                Dn2NzParams p;
                p.dnNum = bc.actualCo;
                p.nValue = khkw;
                p.dValue = tiling.singleCoreCi;
                p.srcDnMatrixStride = tiling.coutOffsetBlock;
                p.srcDValue = khkw;
                p.dstNzC0Stride = khkw * bc.n1PerCore * GN0;
                p.dstNzNStride = bc.n1PerCore * GN0;
                p.dstNzMatrixStride = BlockCtx::GK0;
                DataCopy(bl1, filterGm[0], p);
            }
        } else {
            if (tiling.nDim == 1 && bc.n1PerCore == static_cast<uint32_t>(AlignB(bc.groupCoutStep, GN0)) / GN0) {
                DataCopy(bl1, filterGm[0], static_cast<int32_t>(bl1ElemCount));
            } else {
                uint32_t n1Start = bc.nIdx * tiling.singleCoreCo / GN0;
                uint32_t tileBytes = GN0 * BlockCtx::GK0 * sizeof(WeightT);
                uint32_t srcGmOff = n1Start * GN0 * BlockCtx::GK0;
                uint32_t n1PerGroup = static_cast<uint32_t>(AlignB(bc.groupCoutStep, GN0)) / GN0;
                uint16_t blkLen = static_cast<uint16_t>((bc.n1PerCore * tileBytes) / 32);
                uint16_t srcGap = static_cast<uint16_t>(((n1PerGroup - bc.n1PerCore) * tileBytes) / 32);
                DataCopyParams cp(static_cast<uint16_t>(bc.k1Total), blkLen, srcGap, 0);
                DataCopy(bl1, filterGm[srcGmOff], cp);
            }
        }
    }
};

// ------------------------------------------------------- bias/scale L1 load
template <typename BlockCtx, typename TilingData>
struct LoadBiasScaleL1Tool {
    __aicore__ inline void operator()(const BlockCtx& bc, const TilingData& tiling,
                                      const GlobalTensor<typename BlockCtx::BiasT>& biasGm,
                                      const GlobalTensor<uint64_t>& scale0Gm, const GlobalTensor<uint64_t>& scale1Gm,
                                      const GlobalTensor<float>& reluWeight0Gm,
                                      const GlobalTensor<float>& reluWeight1Gm, const L1Layout& l1) const
    {
        using BiasT = typename BlockCtx::BiasT;
        if (tiling.hasBias && bc.actualCo > 0) {
            LocalTensor<BiasT> biasL1(TPosition::A1, l1.biasL1OffBytes, tiling.singleCoreCo);
            LoadChannelWiseL1FullLoad<BiasT>(biasL1, biasGm[0], bc.actualCo);
            SetFlag<HardEvent::MTE2_MTE1>(EVT_BIAS_DONE);
        }
        if (tiling.quantMode0 == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT)) {
            LocalTensor<uint64_t> scale0L1(TPosition::A1, l1.scale0L1OffBytes, tiling.singleCoreCo);
            LoadChannelWiseL1FullLoad<uint64_t>(scale0L1, scale0Gm[0], bc.actualCo);
        }
        if (tiling.reluMode0 == static_cast<uint8_t>(ReluMode::VECTOR_RELU)) {
            LocalTensor<float> reluWeight0L1(TPosition::A1, l1.reluWeight0L1OffBytes, tiling.singleCoreCo);
            LoadChannelWiseL1FullLoad<float>(reluWeight0L1, reluWeight0Gm[0], bc.actualCo);
        }
        if (tiling.dualOutput) {
            if (tiling.quantMode1 == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT)) {
                LocalTensor<uint64_t> scale1L1(TPosition::A1, l1.scale1L1OffBytes, tiling.singleCoreCo);
                LoadChannelWiseL1FullLoad<uint64_t>(scale1L1, scale1Gm[0], bc.actualCo);
            }
            if (tiling.reluMode1 == static_cast<uint8_t>(ReluMode::VECTOR_RELU)) {
                LocalTensor<float> reluWeight1L1(TPosition::A1, l1.reluWeight1L1OffBytes, tiling.singleCoreCo);
                LoadChannelWiseL1FullLoad<float>(reluWeight1L1, reluWeight1Gm[0], bc.actualCo);
            }
        }
    }
};

template <typename BlockCtx, typename TilingData>
struct LoadBiasToBTTool {
    using L0cT = typename BlockCtx::L0cT;
    using BiasT = typename BlockCtx::BiasT;
    __aicore__ inline void operator()(const TilingData& tiling, const L1Layout& l1, uint32_t nOff, uint32_t curN) const
    {
        constexpr uint32_t BT_ALIGN = 64;
        // N tiles reuse BT address zero; finish the preceding MMAD before
        // replacing the bias it reads as cmatrix source.
        if (tiling.nL0 < tiling.nBL1) {
            SetFlag<HardEvent::M_MTE1>(EVT_BIAS_DONE);
            WaitFlag<HardEvent::M_MTE1>(EVT_BIAS_DONE);
        }
        uint32_t btElemNum = static_cast<uint32_t>(AlignB(curN * sizeof(L0cT), BT_ALIGN)) / sizeof(L0cT);
        LocalTensor<L0cT> biasBT(TPosition::C2, 0, btElemNum);
        LocalTensor<BiasT> biasL1src(TPosition::A1, l1.biasL1OffBytes, tiling.singleCoreCo);
        uint32_t blkCnt = static_cast<uint32_t>(AlignB(curN * sizeof(BiasT), BT_ALIGN)) / 32;
        DataCopyParams cp(1, static_cast<uint16_t>(blkCnt), 0, 0);
#if defined(__DAV_35_FAMILY__)
        if constexpr (AscendC::IsSameType<typename BlockCtx::WeightT, half>::value) {
            cp.fixShiftVal = FIX_SHIFT_VAL_LEN_A16W16 - tiling.fixedShiftValue;
        }
#endif
        DataCopy(biasBT, biasL1src[nOff], cp);
    }
};

// ------------------------------------------------------------- Load3D setup
template <typename BlockCtx, typename TilingData>
struct SetupLoad3DBaseTool {
    __aicore__ inline Load3DCtx operator()(const BlockCtx& bc, const TilingData& tiling, const FmapRange& r) const
    {
        uint8_t padList[PAD_LIST_NUM] = {
            static_cast<uint8_t>(BlockCtx::isHw ? r.padLeft : static_cast<int32_t>(tiling.padLeft)),
            static_cast<uint8_t>(BlockCtx::isHw ? r.padRight : static_cast<int32_t>(tiling.padRight)),
            static_cast<uint8_t>(r.padTop), static_cast<uint8_t>(PAD_BOTTOM_VALUE)};
        // Innerbatch 1x1: the whole batch group merges into ONE big FMatrix/image
        // — FMatrix rows and the Load3D M extension span all maps. MULTI: per-map
        // windows, the map loop lives in the processor's Mmad call.
        if constexpr (BlockCtx::isInnerBatch() && BlockCtx::isKernel1x1Ib()) {
            // curIb (tail-group aware) maps merge into ONE FMatrix/image.
            Load3DSetFMatrixCal(r.curHi * bc.curIb, r.orgWin, padList);
        } else {
            Load3DSetFMatrixCal(r.curHi, r.orgWin, padList);
        }
        Load3DSetPaddingCal(tiling.offsetx);

        Load3DCtx c;
        // Innerbatch uses the FMAP k0 aligned cin (A16W8 parity: the L1 fmap NZ
        // matrix k extent aligns to C0/sizeof(FmapT), not the weight k0).
        uint32_t cinForL3d = BlockCtx::isInnerBatch() ? bc.cinAlignedFmap : bc.cinAligned;
        c.xtBase = ((static_cast<uint64_t>(tiling.strideW) & MASK_6) << 0) |
                   ((static_cast<uint64_t>(tiling.kw) & MASK_8) << KERNELW_OFFSET) |
                   ((static_cast<uint64_t>(tiling.kh) & MASK_8) << KERNELH_OFFSET) |
                   ((static_cast<uint64_t>(tiling.strideH) & MASK_6) << STRIDEH_OFFSET) |
                   ((static_cast<uint64_t>(tiling.kw) & NINTH_BIT_MASK) << KERNELW_HIGHEST_BIT_OFFSET) |
                   ((static_cast<uint64_t>(tiling.kh) & NINTH_BIT_MASK) << KERNELH_HIGHEST_BIT_OFFSET) |
                   ((static_cast<uint64_t>(tiling.dilationW) & MASK_8) << DILATIONW_OFFSET) |
                   ((static_cast<uint64_t>(tiling.dilationH) & MASK_8) << DILATIONH_OFFSET) |
                   ((static_cast<uint64_t>(cinForL3d) & MASK_16) << CIN_OFFSET);
        uint32_t posM = BlockCtx::isHw ? bc.woIdxStart : (bc.mIdxStart % static_cast<uint32_t>(tiling.wout));
        if constexpr (BlockCtx::isInnerBatch() && BlockCtx::isKernel1x1Ib()) {
            uint32_t mExt = bc.curIb * bc.actualM;
            c.xmTmp = ((static_cast<uint64_t>(mExt) & MASK_16) << MSTEP_OFFSET) |
                      ((static_cast<uint64_t>(posM) & MASK_16) << POSM_OFFSET);
        } else {
            c.xmTmp = ((static_cast<uint64_t>(AlignB(bc.actualM, GM0)) & MASK_16) << MSTEP_OFFSET) |
                      ((static_cast<uint64_t>(posM) & MASK_16) << POSM_OFFSET);
        }
        return c;
    }
};

// ------------------------------------------------------------------ L0 loads
template <typename BlockCtx>
struct LoadAL0Tool {
    __aicore__ inline void operator()(const LocalTensor<typename BlockCtx::FmapT>& al1,
                                      LocalTensor<typename BlockCtx::FmapT>& al0, uint32_t kOff, uint32_t curK,
                                      const Load3DCtx& c) const
    {
        using FmapT = typename BlockCtx::FmapT;
        uint64_t xm = static_cast<uint64_t>(curK) | (static_cast<uint64_t>(kOff) << POSK_OFFSET) | c.xmTmp;
        Load3DBitModeParam param;
        param.SetConfig0(xm);
        param.SetConfig1(c.xtBase);
        LoadData<TPosition::A2, TPosition::A1, FmapT>(al0, al1, param);
    }
};

template <typename BlockCtx>
struct LoadBL0Tool {
    __aicore__ inline void operator()(const BlockCtx& bc, LocalTensor<typename BlockCtx::WeightT>& bl0,
                                      LocalTensor<typename BlockCtx::WeightT>& bl1, uint32_t kOff, uint32_t curK,
                                      uint32_t nOff, uint32_t curN) const
    {
        using WeightT = typename BlockCtx::WeightT;
        uint32_t kStep = static_cast<uint32_t>(CeilDiv(curK, BlockCtx::GK0));
        uint32_t nLoad = static_cast<uint32_t>(AlignB(curN, GN0));
        uint32_t mStep = nLoad / GN0;
        Load2DBitModeParam param;
        param.SetMStartPosition(nOff / GN0);
        param.SetKStartPosition(kOff / BlockCtx::GK0);
        param.SetMStep(static_cast<uint16_t>(mStep));
        param.SetKStep(static_cast<uint16_t>(kStep));
        param.SetSrcStride(static_cast<int32_t>(bc.n1PerCore));
        param.SetDstStride(static_cast<uint16_t>(mStep));
        param.SetIfTranspose(false);
        LoadData<TPosition::B2, TPosition::B1, WeightT>(bl0, bl1, param);
    }
};

// ------------------------------------------------------------------ Mmad
// IsFmPartload preserves the legacy per-variant arch guards: the full_load /
// cin_split kernels set fixShiftVal under __DAV_35_FAMILY__, while the legacy
// fm_partload kernel did so only under __NPU_ARCH__ == 5102.
template <typename BlockCtx, typename TilingData, bool IsFmPartload = false>
struct InitMmadParamsTool {
    __aicore__ inline void operator()(const TilingData& tiling, MmadParams& mp, uint32_t m, uint32_t n, uint32_t ib = 1,
                                      bool ib1x1 = false) const
    {
#if defined(__DAV_35_FAMILY__)
        if constexpr (!IsFmPartload && AscendC::IsSameType<typename BlockCtx::FmapT, half>::value) {
            mp.fixShiftVal = tiling.fixedShiftValue;
        }
#endif
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102)
        if constexpr (IsFmPartload && AscendC::IsSameType<typename BlockCtx::FmapT, half>::value) {
            mp.fixShiftVal = tiling.fixedShiftValue;
        }
#endif
        if (ib1x1) {
            // KERNEL_1X1_MULTI: one Mmad on the merged matrix covers all maps.
            mp.m = ib * m;
#if defined(__DAV_35_FAMILY__)
            mp.disableGemv = true;
#endif
        } else {
            mp.m = m;
        }
        mp.n = n;
        mp.cmatrixInitVal = !(tiling.hasBias);
        mp.cmatrixSource = (tiling.hasBias != 0);
    }
};

// ------------------------------------------------------------------ CopyOut
template <typename BlockCtx, typename TilingData>
struct CopyOutTool {
    template <typename OutputT, uint64_t FixpipeIdx>
    __aicore__ inline QuantMode_t GetQuantPreInt32(const TilingData& tiling) const
    {
        if constexpr (AscendC::IsSameType<OutputT, half>::value) {
            if constexpr (AscendC::IsSameType<typename BlockCtx::WeightT, int8_t>::value) {
                uint8_t quantMode = (FixpipeIdx == 0) ? tiling.quantMode0 : tiling.quantMode1;
                bool isVector = (quantMode == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT));
                return isVector ? QuantMode_t::VDEQF16 : QuantMode_t::DEQF16;
            } else if constexpr (AscendC::IsSameType<typename BlockCtx::WeightT, half>::value) {
                return QuantMode_t::DEQF16;
            }
        } else if constexpr (AscendC::IsSameType<OutputT, int8_t>::value) {
            if constexpr (AscendC::IsSameType<typename BlockCtx::WeightT, int8_t>::value) {
                uint8_t quantMode = (FixpipeIdx == 0) ? tiling.quantMode0 : tiling.quantMode1;
                bool isVector = (quantMode == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT));
                return isVector ? QuantMode_t::VREQ8 : QuantMode_t::REQ8;
            } else if constexpr (AscendC::IsSameType<typename BlockCtx::WeightT, half>::value) {
                return QuantMode_t::REQ8;
            }
        }
        return QuantMode_t::DEQF16;
    }

    template <typename OutputT, uint64_t FixpipeIdx>
    __aicore__ inline QuantMode_t GetQuantPreFp32() const
    {
        if constexpr (AscendC::IsSameType<OutputT, float>::value) {
            return QuantMode_t::NoQuant;
        } else if constexpr (AscendC::IsSameType<OutputT, bfloat16_t>::value) {
            return QuantMode_t::F322BF16;
        }
        return QuantMode_t::F322F16;
    }

    template <typename OutputT, uint64_t FixpipeIdx>
    __aicore__ inline void DoCopyOut(const BlockCtx& bc, const TilingData& tiling, GM_ADDR yAddr,
                                     LocalTensor<typename BlockCtx::L0cT>& cl0, const L1Layout& l1, uint32_t outOffset,
                                     uint32_t curM, uint32_t curMAlign, uint32_t actualCo, uint32_t fpDnNum,
                                     uint32_t fpDstDnStride, uint32_t nOff, uint32_t groupCoutOff,
                                     const GlobalTensor<uint64_t>& scale0Gm, const GlobalTensor<uint64_t>& scale1Gm,
                                     const GlobalTensor<float>& reluWeight0Gm,
                                     const GlobalTensor<float>& reluWeight1Gm) const
    {
        using L0cT = typename BlockCtx::L0cT;
        constexpr bool IsOutput0 = (FixpipeIdx == 0);
        uint8_t reluMode = IsOutput0 ? tiling.reluMode0 : tiling.reluMode1;
        uint8_t quantMode = IsOutput0 ? tiling.quantMode0 : tiling.quantMode1;
        uint32_t scaleL1OffBytes = IsOutput0 ? l1.scale0L1OffBytes : l1.scale1L1OffBytes;
        uint32_t reluWeightL1OffBytes = IsOutput0 ? l1.reluWeight0L1OffBytes : l1.reluWeight1L1OffBytes;
        // Unit-flag protocol: only the LAST fixpipe of a unit may flip; with
        // dual output that is the output-1 fixpipe (legacy behaviour).
        uint32_t unitFlag;
        if constexpr (IsOutput0) {
            unitFlag = (tiling.dualOutput == 1) ? UNIT_FLAG_ENABLE_ONLY : UNIT_FLAG_ENABLE_WITH_FLIP;
        } else {
            unitFlag = UNIT_FLAG_ENABLE_WITH_FLIP;
        }

        constexpr CO2Layout Layout = BlockCtx::isNHWCout ? CO2Layout::ROW_MAJOR : CO2Layout::COLUMN_MAJOR;
        uint64_t hwOut = static_cast<uint64_t>(tiling.hout) * tiling.wout;
        uint64_t effectiveCout = (tiling.strideWriteDstStride != 0) ? tiling.total_shape_cout : tiling.cout;
        uint64_t batchOutOff = static_cast<uint64_t>(bc.curBatchIdx) * hwOut * effectiveCout;

        GlobalTensor<OutputT> outputGm;
        FixpipeParamsArch3510<Layout> fp;
#if defined(__DAV_35_FAMILY__)
        if constexpr (AscendC::IsSameType<typename BlockCtx::WeightT, half>::value) {
            fp.fixShiftVal = FIX_SHIFT_VAL_LEN_A16W16 - tiling.fixedShiftValue;
        }
#endif
        fp.nSize = actualCo;
        fp.mSize = curM;
        fp.srcStride = curMAlign;
        fp.reluEn = reluMode != 0;
        if constexpr (AscendC::IsSameType<L0cT, float>::value) {
            fp.quantPre = GetQuantPreFp32<OutputT, FixpipeIdx>();
        } else {
            fp.quantPre = GetQuantPreInt32<OutputT, FixpipeIdx>(tiling);
        }
        fp.unitFlag = unitFlag;

        uint64_t outOff;
        if constexpr (BlockCtx::isNHWCout) {
            uint64_t nOutOff = groupCoutOff + bc.nIdxStart + nOff;
            outOff = static_cast<uint64_t>(outOffset) * effectiveCout;
            outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ OutputT*>(yAddr) + batchOutOff + nOutOff);
            fp.dstStride = static_cast<uint32_t>(effectiveCout);
            if constexpr (BlockCtx::isInnerBatch()) {
                // Batch-folded Fixpipe: one instruction writes all maps of the group
                // (nd dim iterates maps); strides mirror legacy CopyOutInnerBatch.
                fp.params.ndNum = fpDnNum;
                if constexpr (BlockCtx::isKernel1x1Ib()) {
                    fp.srcStride = AlignB(fpDnNum * curM, GM0);
                    fp.params.srcNdStride = curM;
                } else {
                    fp.srcStride = curMAlign;
                    fp.params.srcNdStride = curMAlign * CeilDiv(actualCo, GM0);
                }
                fp.params.dstNdStride = fpDstDnStride * effectiveCout;
            } else {
                fp.params.ndNum = fpDnNum;
                fp.params.srcNdStride = (fpDnNum == 1) ? 0 : AlignB(curM, GM0);
                fp.params.dstNdStride = fpDstDnStride * effectiveCout;
            }
        } else {
            uint64_t nOutOff = (groupCoutOff + bc.nIdxStart + nOff) * hwOut;
            outOff = static_cast<uint64_t>(outOffset);
            outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ OutputT*>(yAddr) + batchOutOff + nOutOff);
            fp.dstStride = static_cast<uint32_t>(hwOut);
            if constexpr (BlockCtx::isInnerBatch()) {
                fp.params.dnNum = fpDnNum;
                if constexpr (BlockCtx::isKernel1x1Ib()) {
                    fp.srcStride = AlignB(fpDnNum * curM, GM0);
                    fp.params.srcNzMatrixStride = curM;
                } else {
                    fp.srcStride = curMAlign;
                    fp.params.srcNzMatrixStride = curMAlign * CeilDiv(actualCo, GM0);
                }
                fp.params.srcNzC0Stride = 1;
                fp.params.dstDnMatrixStride = fpDstDnStride;
            } else {
                fp.params.dnNum = fpDnNum;
                fp.params.srcNzMatrixStride = (fpDnNum == 1) ? (curMAlign * CeilDiv(actualCo, GM0)) : AlignB(curM, GM0);
                fp.params.dstDnMatrixStride = fpDstDnStride;
                fp.params.srcNzC0Stride = 1;
            }
        }

#if defined(__DAV_35_FAMILY__)
        fp.preReluMode = static_cast<ReluMode>(reluMode);
        if (reluMode == static_cast<uint8_t>(ReluMode::SCALAR_RELU)) {
            float m2 = IsOutput0 ? reluWeight0Gm.GetValue(0) : reluWeight1Gm.GetValue(0);
            fp.reluScalar = reinterpret_cast<uint64_t&>(m2);
        } else if (reluMode == static_cast<uint8_t>(ReluMode::VECTOR_RELU)) {
            LocalTensor<float> reluWeightL1(TPosition::A1, reluWeightL1OffBytes, tiling.singleCoreCo);
            fp.vectorRelu = reluWeightL1[nOff].GetPhyAddr();
        }

        if (quantMode == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT)) {
            LocalTensor<uint64_t> scaleL1(TPosition::A1, scaleL1OffBytes, tiling.singleCoreCo);
            if constexpr (Layout == CO2Layout::ROW_MAJOR) {
                Fixpipe<OutputT, L0cT, CFG_ROW_MAJOR>(outputGm[outOff], cl0, scaleL1[nOff], fp);
            } else {
                Fixpipe<OutputT, L0cT, CFG_COLUMN_MAJOR>(outputGm[outOff], cl0, scaleL1[nOff], fp);
            }
        } else if (quantMode == static_cast<uint8_t>(QuantModeType::SCALAR_QUANT)) {
            fp.deqScalar = IsOutput0 ? scale0Gm.GetValue(0) : scale1Gm.GetValue(0);
            if constexpr (AscendC::IsSameType<typename BlockCtx::WeightT, half>::value) {
                if constexpr (Layout == CO2Layout::ROW_MAJOR) {
                    Fixpipe<OutputT, L0cT, CFG_ROW_MAJOR_FIXED_POINT>(outputGm[outOff], cl0, fp);
                } else {
                    Fixpipe<OutputT, L0cT, CFG_COLUMN_MAJOR_FIXED_POINT>(outputGm[outOff], cl0, fp);
                }
            } else {
                if constexpr (Layout == CO2Layout::ROW_MAJOR) {
                    Fixpipe<OutputT, L0cT, CFG_ROW_MAJOR>(outputGm[outOff], cl0, fp);
                } else {
                    Fixpipe<OutputT, L0cT, CFG_COLUMN_MAJOR>(outputGm[outOff], cl0, fp);
                }
            }
        } else {
            fp.deqScalar = FLOAT_ONE_FIXED_POINT;
            if constexpr (Layout == CO2Layout::ROW_MAJOR) {
                Fixpipe<OutputT, L0cT, CFG_ROW_MAJOR_FIXED_POINT>(outputGm[outOff], cl0, fp);
            } else {
                Fixpipe<OutputT, L0cT, CFG_COLUMN_MAJOR_FIXED_POINT>(outputGm[outOff], cl0, fp);
            }
        }
#else
        fp.deqScalar = FLOAT_ONE_FIXED_POINT;
        if constexpr (Layout == CO2Layout::ROW_MAJOR) {
            Fixpipe<OutputT, L0cT, CFG_ROW_MAJOR>(outputGm[outOff], cl0, fp);
        } else {
            Fixpipe<OutputT, L0cT, CFG_COLUMN_MAJOR>(outputGm[outOff], cl0, fp);
        }
#endif
    }
};

} // namespace small_conv

#endif // CONV2D_SMALL_KERNEL_TILE_OPS_H
