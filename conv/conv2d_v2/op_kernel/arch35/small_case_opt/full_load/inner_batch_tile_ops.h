/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * Inner-batch tile ops: the batch-folded variants of the shared small_case_opt
 * tools, kept in their own file so the shared tile_ops stays identical to the
 * non-innerbatch paths. Naming follows the legacy kernel (LoadAL1InnerBatch /
 * InnerBatchParamsCHW...). InnerBatchMode is the tiling-key InnerBatch SEL
 * value (ConvInnerBatch definitions); the folded flow never touches the L0C
 * unit-flag state machine — both Mmad and Fixpipe keep unitFlag at its
 * UNIT_FLAG_DISABLE default (legacy sets neither when isInnerBatchFlag).
 */
#ifndef INNER_BATCH_TILE_OPS_H
#define INNER_BATCH_TILE_OPS_H

#include "../conv2d_small_kernel_common.h"
#include "../conv2d_small_kernel_block_ctx.h"

namespace small_conv {

// ------------------------------------------------------- innerbatch fmap L1 load
// Only the innerbatch processor routes here (M-mode): the group's curIb maps
// load in ONE instruction — 1x1 (KERNEL_1X1_MULTI) merges the maps into ONE
// big NZ matrix via the destination strides (the source stays ib separate
// matrices: NCHW rows are contiguous only inside one channel plane, NHWC rows
// are cin apart, so maps can never form one contiguous run); MULTI keeps
// per-map matrices. The group channel offset is already folded into fmapGm's
// base (setupFmapGmBatch).
template <typename BlockCtx, typename TilingData, int8_t InnerBatchMode>
struct LoadAL1InnerBatchTool {
    static constexpr bool isKernel1x1Ib = InnerBatchMode == static_cast<int8_t>(ConvInnerBatch::KERNEL_1X1_MULTI_BATCH);

    __aicore__ inline void operator()(const BlockCtx& blockCtx, const TilingData& tiling,
                                      const GlobalTensor<typename BlockCtx::FmapT>& fmapGm,
                                      LocalTensor<typename BlockCtx::FmapT>& al1, uint32_t curHi,
                                      uint32_t hiLoadOff, uint32_t curWi) const
    {
        const uint32_t ib = blockCtx.curIb;
        const uint32_t rows = curHi * curWi;
        const uint32_t curCin = blockCtx.groupCinStep;
        if constexpr (BlockCtx::isNHWCin) {
            Nd2NzParams copyParams;
            // Source-side shape is identical for both scenarios: ib separate
            // matrices, one per map (rows x curCin), maps cin*hin*win apart in GM.
            copyParams.ndNum = ib;
            copyParams.nValue = rows;
            copyParams.dValue = curCin;
            copyParams.srcDValue = static_cast<uint32_t>(tiling.cin);
            copyParams.srcNdMatrixStride = static_cast<uint32_t>(tiling.cin) * tiling.hin * tiling.win;
            copyParams.dstNzNStride = 1;
            if constexpr (isKernel1x1Ib) {
                // 1x1 merged destination: ONE big NZ matrix — the maps' rows pack
                // contiguously inside each K0 block (C0 stride spans all maps).
                copyParams.dstNzC0Stride = ib * rows;
                copyParams.dstNzMatrixStride = rows * BlockCtx::GK0Fmap;
            } else {
                // MULTI destination: each map keeps its own NZ matrix (fmap-k0 sized).
                copyParams.dstNzC0Stride = rows;
                copyParams.dstNzMatrixStride = blockCtx.cinAlignedFmap * rows;
            }
            uint64_t gmOff = static_cast<uint64_t>(hiLoadOff) * curWi * tiling.cin;
            DataCopy(al1, fmapGm[gmOff], copyParams);
        } else {
            Dn2NzParams copyParams;
            // Source-side shape is identical for both scenarios: ib separate
            // matrices, one per map (rows x curCin), maps cin*hin*win apart in GM.
            copyParams.dnNum = ib;
            copyParams.nValue = rows;
            copyParams.dValue = curCin;
            copyParams.srcDValue = static_cast<uint32_t>(tiling.hin * tiling.win);
            copyParams.srcDnMatrixStride = static_cast<uint32_t>(tiling.cin) * tiling.hin * tiling.win;
            copyParams.dstNzNStride = 1;
            if constexpr (isKernel1x1Ib) {
                // 1x1 merged destination: ONE big NZ matrix — the maps' rows pack
                // contiguously inside each K0 block (C0 stride spans all maps).
                copyParams.dstNzC0Stride = ib * rows;
                copyParams.dstNzMatrixStride = rows * BlockCtx::GK0Fmap;
            } else {
                // MULTI destination: each map keeps its own NZ matrix (fmap-k0 sized).
                copyParams.dstNzC0Stride = rows;
                copyParams.dstNzMatrixStride = blockCtx.cinAlignedFmap * rows;
            }
            uint64_t gmOff = static_cast<uint64_t>(hiLoadOff) * curWi;
            DataCopy(al1, fmapGm[gmOff], copyParams);
        }
    }
};

// -------------------------------------------------------- innerbatch Load3D base
// Fold-group variant of SetupLoad3DBaseTool: curIb (tail-group aware) maps
// merge into ONE big FMatrix/image; CIN uses the FMAP k0 aligned cin (A16W8
// parity: the L1 fmap NZ matrix k extent aligns to C0/sizeof(FmapT), not the
// weight k0); the merged M extension spans all maps.
template <typename BlockCtx, typename TilingData, int8_t InnerBatchMode>
struct SetupLoad3DBaseInnerBatchTool {
    static constexpr bool isKernel1x1Ib = InnerBatchMode == static_cast<int8_t>(ConvInnerBatch::KERNEL_1X1_MULTI_BATCH);

    __aicore__ inline Load3DCtx operator()(const BlockCtx& blockCtx, const TilingData& tiling, const FmapRange& r,
                                           uint32_t posM) const
    {
        uint8_t padList[PAD_LIST_NUM] = {static_cast<uint8_t>(r.padLeft), static_cast<uint8_t>(r.padRight),
                                         static_cast<uint8_t>(r.padTop), static_cast<uint8_t>(PAD_BOTTOM_VALUE)};
        // 1x1: the curIb (tail-group aware) maps of the group merge into ONE big
        // FMatrix/image. MULTI: per-map windows, the map loop lives in the Mmad.
        if constexpr (isKernel1x1Ib) {
            Load3DSetFMatrixCal(r.curHi * blockCtx.curIb, r.orgWin, padList);
        } else {
            Load3DSetFMatrixCal(r.curHi, r.orgWin, padList);
        }
        Load3DSetPaddingCal(tiling.offsetx);

        Load3DCtx c;
        c.xtBase = ((static_cast<uint64_t>(tiling.strideW) & MASK_6) << 0) |
                   ((static_cast<uint64_t>(tiling.kw) & MASK_8) << KERNELW_OFFSET) |
                   ((static_cast<uint64_t>(tiling.kh) & MASK_8) << KERNELH_OFFSET) |
                   ((static_cast<uint64_t>(tiling.strideH) & MASK_6) << STRIDEH_OFFSET) |
                   ((static_cast<uint64_t>(tiling.kw) & NINTH_BIT_MASK) << KERNELW_HIGHEST_BIT_OFFSET) |
                   ((static_cast<uint64_t>(tiling.kh) & NINTH_BIT_MASK) << KERNELH_HIGHEST_BIT_OFFSET) |
                   ((static_cast<uint64_t>(tiling.dilationW) & MASK_8) << DILATIONW_OFFSET) |
                   ((static_cast<uint64_t>(tiling.dilationH) & MASK_8) << DILATIONH_OFFSET) |
                   ((static_cast<uint64_t>(blockCtx.cinAlignedFmap) & MASK_16) << CIN_OFFSET);
        if constexpr (isKernel1x1Ib) {
            // Merged M spans the group's maps (host guarantees the full-map M).
            uint32_t mExt = blockCtx.curIb * blockCtx.actualM;
            c.xmTmp = ((static_cast<uint64_t>(mExt) & MASK_16) << MSTEP_OFFSET) |
                      ((static_cast<uint64_t>(posM) & MASK_16) << POSM_OFFSET);
        } else {
            c.xmTmp = ((static_cast<uint64_t>(AlignB(blockCtx.actualM, GM0)) & MASK_16) << MSTEP_OFFSET) |
                      ((static_cast<uint64_t>(posM) & MASK_16) << POSM_OFFSET);
        }
        return c;
    }
};

// ------------------------------------------------------------ innerbatch L0 loads
// Same LoadData as the shared LoadAL0Tool but with a const-ref al0: it accepts
// the offset-shifted temporaries (al0[elemOff]) used by the MULTI per-map loads.
template <typename BlockCtx>
struct LoadAL0InnerBatchTool {
    __aicore__ inline void operator()(const LocalTensor<typename BlockCtx::FmapT>& al1,
                                      const LocalTensor<typename BlockCtx::FmapT>& al0, uint32_t kOff, uint32_t curK,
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

// -------------------------------------------------------- innerbatch Mmad params
// 1x1: ONE Mmad on the merged matrix covers all maps (m = ib * curM, unaligned
// per-map rows — the maps pack contiguously, legacy parity); MULTI: per-map m.
// No unitFlag: the L0C unit state machine is disabled for the whole folded
// flow (legacy sets neither the Mmad nor the Fixpipe unitFlag when
// isInnerBatchFlag).
template <typename BlockCtx, typename TilingData, int8_t InnerBatchMode>
struct InitMmadParamsInnerBatchTool {
    static constexpr bool isKernel1x1Ib = InnerBatchMode == static_cast<int8_t>(ConvInnerBatch::KERNEL_1X1_MULTI_BATCH);

    __aicore__ inline void operator()(const TilingData& tiling, MmadParams& mmadParams, uint32_t m, uint32_t n,
                                      uint32_t ib) const
    {
#if defined(__DAV_35_FAMILY__)
        if constexpr (AscendC::IsSameType<typename BlockCtx::FmapT, half>::value) {
            mmadParams.fixShiftVal = tiling.fixedShiftValue;
        }
#endif
        if constexpr (isKernel1x1Ib) {
            mmadParams.m = ib * m;
#if defined(__DAV_35_FAMILY__)
            mmadParams.disableGemv = true;
#endif
        } else {
            mmadParams.m = m;
        }
        mmadParams.n = n;
        mmadParams.cmatrixInitVal = !(tiling.hasBias);
        mmadParams.cmatrixSource = (tiling.hasBias != 0);
    }
};

// -------------------------------------------------------------- innerbatch CopyOut
// Batch-folded Fixpipe: one instruction writes all maps of the group (dn/nd
// dim iterates the maps); strides mirror legacy CopyOutInnerBatch
// (InnerBatchParamsCHW / InnerBatchParamsHWC).
template <typename BlockCtx, typename TilingData, int8_t InnerBatchMode>
struct CopyOutInnerBatchTool {
    static constexpr bool isKernel1x1Ib = InnerBatchMode == static_cast<int8_t>(ConvInnerBatch::KERNEL_1X1_MULTI_BATCH);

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
    __aicore__ inline void DoCopyOut(const BlockCtx& blockCtx, const TilingData& tiling, GM_ADDR yAddr,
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

        constexpr CO2Layout Layout = BlockCtx::isNHWCout ? CO2Layout::ROW_MAJOR : CO2Layout::COLUMN_MAJOR;
        uint64_t hwOut = static_cast<uint64_t>(tiling.hout) * tiling.wout;
        uint64_t effectiveCout = (tiling.strideWriteDstStride != 0) ? tiling.total_shape_cout : tiling.cout;
        uint64_t batchOutOff = static_cast<uint64_t>(blockCtx.curBatchIdx) * hwOut * effectiveCout;

        GlobalTensor<OutputT> outputGm;
        FixpipeParamsArch3510<Layout> fixpipeParams;
        // The L0C unit-flag state machine is disabled for the folded flow
        // (legacy parity): keep unitFlag at its explicit DISABLE default —
        // the M<->FIX handshake in the processor serializes L0C instead.
        fixpipeParams.unitFlag = UNIT_FLAG_DISABLE;
#if defined(__DAV_35_FAMILY__)
        if constexpr (AscendC::IsSameType<typename BlockCtx::WeightT, half>::value) {
            fixpipeParams.fixShiftVal = FIX_SHIFT_VAL_LEN_A16W16 - tiling.fixedShiftValue;
        }
#endif
        fixpipeParams.nSize = actualCo;
        fixpipeParams.mSize = curM;
        fixpipeParams.srcStride = curMAlign;
        fixpipeParams.reluEn = reluMode != 0;
        if constexpr (AscendC::IsSameType<L0cT, float>::value) {
            fixpipeParams.quantPre = GetQuantPreFp32<OutputT, FixpipeIdx>();
        } else {
            fixpipeParams.quantPre = GetQuantPreInt32<OutputT, FixpipeIdx>(tiling);
        }

        uint64_t outOff;
        if constexpr (BlockCtx::isNHWCout) {
            uint64_t nOutOff = groupCoutOff + blockCtx.nIdxStart + nOff;
            outOff = static_cast<uint64_t>(outOffset) * effectiveCout;
            outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ OutputT*>(yAddr) + batchOutOff + nOutOff);
            fixpipeParams.dstStride = static_cast<uint32_t>(effectiveCout);
            // One Fixpipe writes all maps (nd dim iterates the maps).
            fixpipeParams.params.ndNum = fpDnNum;
            if constexpr (isKernel1x1Ib) {
                // Merged L0C matrix: maps pack contiguously at curM (deliberately
                // NOT M0-aligned — legacy InnerBatchParamsHWC uses the unaligned
                // per-map m) intervals; srcStride carries the M0-aligned
                // whole-matrix extent.
                fixpipeParams.srcStride = AlignB(fpDnNum * curM, GM0);
                fixpipeParams.params.srcNdStride = curM;
            } else {
                fixpipeParams.srcStride = curMAlign;
                fixpipeParams.params.srcNdStride = curMAlign * CeilDiv(actualCo, GM0);
            }
            fixpipeParams.params.dstNdStride = fpDstDnStride * effectiveCout;
        } else {
            uint64_t nOutOff = (groupCoutOff + blockCtx.nIdxStart + nOff) * hwOut;
            outOff = static_cast<uint64_t>(outOffset);
            outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ OutputT*>(yAddr) + batchOutOff + nOutOff);
            fixpipeParams.dstStride = static_cast<uint32_t>(hwOut);
            fixpipeParams.params.dnNum = fpDnNum;
            if constexpr (isKernel1x1Ib) {
                // Merged L0C matrix: maps pack contiguously at curM (deliberately
                // NOT M0-aligned — legacy InnerBatchParamsCHW uses the unaligned
                // per-map m) intervals; srcStride carries the M0-aligned
                // whole-matrix extent.
                fixpipeParams.srcStride = AlignB(fpDnNum * curM, GM0);
                fixpipeParams.params.srcNzMatrixStride = curM;
            } else {
                fixpipeParams.srcStride = curMAlign;
                fixpipeParams.params.srcNzMatrixStride = curMAlign * CeilDiv(actualCo, GM0);
            }
            fixpipeParams.params.srcNzC0Stride = 1;
            fixpipeParams.params.dstDnMatrixStride = fpDstDnStride;
        }

#if defined(__DAV_35_FAMILY__)
        fixpipeParams.preReluMode = static_cast<ReluMode>(reluMode);
        if (reluMode == static_cast<uint8_t>(ReluMode::SCALAR_RELU)) {
            float m2 = IsOutput0 ? reluWeight0Gm.GetValue(0) : reluWeight1Gm.GetValue(0);
            fixpipeParams.reluScalar = reinterpret_cast<uint64_t&>(m2);
        } else if (reluMode == static_cast<uint8_t>(ReluMode::VECTOR_RELU)) {
            LocalTensor<float> reluWeightL1(TPosition::A1, reluWeightL1OffBytes, tiling.singleCoreCo);
            fixpipeParams.vectorRelu = reluWeightL1[nOff].GetPhyAddr();
        }

        if (quantMode == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT)) {
            LocalTensor<uint64_t> scaleL1(TPosition::A1, scaleL1OffBytes, tiling.singleCoreCo);
            if constexpr (Layout == CO2Layout::ROW_MAJOR) {
                Fixpipe<OutputT, L0cT, CFG_ROW_MAJOR>(outputGm[outOff], cl0, scaleL1[nOff], fixpipeParams);
            } else {
                Fixpipe<OutputT, L0cT, CFG_COLUMN_MAJOR>(outputGm[outOff], cl0, scaleL1[nOff], fixpipeParams);
            }
        } else if (quantMode == static_cast<uint8_t>(QuantModeType::SCALAR_QUANT)) {
            fixpipeParams.deqScalar = IsOutput0 ? scale0Gm.GetValue(0) : scale1Gm.GetValue(0);
            if constexpr (AscendC::IsSameType<typename BlockCtx::WeightT, half>::value) {
                if constexpr (Layout == CO2Layout::ROW_MAJOR) {
                    Fixpipe<OutputT, L0cT, CFG_ROW_MAJOR_FIXED_POINT>(outputGm[outOff], cl0, fixpipeParams);
                } else {
                    Fixpipe<OutputT, L0cT, CFG_COLUMN_MAJOR_FIXED_POINT>(outputGm[outOff], cl0, fixpipeParams);
                }
            } else {
                if constexpr (Layout == CO2Layout::ROW_MAJOR) {
                    Fixpipe<OutputT, L0cT, CFG_ROW_MAJOR>(outputGm[outOff], cl0, fixpipeParams);
                } else {
                    Fixpipe<OutputT, L0cT, CFG_COLUMN_MAJOR>(outputGm[outOff], cl0, fixpipeParams);
                }
            }
        } else {
            fixpipeParams.deqScalar = FLOAT_ONE_FIXED_POINT;
            if constexpr (Layout == CO2Layout::ROW_MAJOR) {
                Fixpipe<OutputT, L0cT, CFG_ROW_MAJOR_FIXED_POINT>(outputGm[outOff], cl0, fixpipeParams);
            } else {
                Fixpipe<OutputT, L0cT, CFG_COLUMN_MAJOR_FIXED_POINT>(outputGm[outOff], cl0, fixpipeParams);
            }
        }
#else
        fixpipeParams.deqScalar = FLOAT_ONE_FIXED_POINT;
        if constexpr (Layout == CO2Layout::ROW_MAJOR) {
            Fixpipe<OutputT, L0cT, CFG_ROW_MAJOR>(outputGm[outOff], cl0, fixpipeParams);
        } else {
            Fixpipe<OutputT, L0cT, CFG_COLUMN_MAJOR>(outputGm[outOff], cl0, fixpipeParams);
        }
#endif
    }
};

} // namespace small_conv

#endif // INNER_BATCH_TILE_OPS_H
