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
 * \file only_bl1_fullload_tile_ops.h
 * \brief Tile-layer tools for OnlyBL1FullLoad kernel (tilingKey=466).
 *
 * REUSE-AS-IS from full_mn (consumed via include, source untouched):
 *   LoadAL1SegTool / LoadAL0Tool / MmadTool.
 * NEW tools (baseline-equivalent extractions, design §1.3/§2.4):
 *   LoadBL1FullTool / LoadBiasL1SegTool / LoadBiasToBtSegTool /
 *   SetupLoad3DSegTool / LoadBL0SegTool / CopyOutSegTool.
 */

#ifndef ONLY_BL1_FULLLOAD_TILE_OPS_H
#define ONLY_BL1_FULLLOAD_TILE_OPS_H

#include "only_bl1_fullload_common.h"
#include "only_bl1_fullload_block_ctx.h"
#include "../full_mn_kernel/full_mn_kernel_tile_ops.h"

namespace only_bl1_fullload {

// ---- 1. LoadBL1FullTool: B full NCHW weight -> BL1 NZ (Dn2Nz, once per kernel) ----
// Baseline equivalent: Conv2dFunc::LoadBL1Tools::LoadBL1Data (conv2d_v2_instr_base_impl.h:331-367),
// NCHW + non-1x1 branch. Single full-load segment: dValue takes the tail value (kBL1Iter==maxKBL1Iter==0).
template <typename BlockCtx, typename TilingData>
struct LoadBL1FullTool {
    using WeightT = typename BlockCtx::WeightType;

    __aicore__ inline void operator()(const TilingData& tiling, const GlobalTensor<WeightT>& filterGm,
                                      LocalTensor<WeightT>& bl1, uint32_t currentNBL1) const
    {
        uint64_t kernelHxkernelW = tiling.kh * tiling.kw;
        Dn2NzParams intriParams;
        intriParams.dnNum = currentNBL1;
        intriParams.nValue = static_cast<uint16_t>(kernelHxkernelW);
        intriParams.dValue = tiling.cinBTailInCore; // full-load single segment, tail value
        intriParams.srcDnMatrixStride = tiling.coutOffsetBlock;
        intriParams.srcDValue = static_cast<uint64_t>(kernelHxkernelW);
        intriParams.dstNzC0Stride = static_cast<uint16_t>(kernelHxkernelW * tiling.nBL1);
        intriParams.dstNzNStride = static_cast<uint16_t>(tiling.nBL1);
        intriParams.dstNzMatrixStride = BlockCtx::GK0; // K0 blocks keep ci-major order aligned with A side
        DataCopy<WeightT>(bl1, filterGm[0], intriParams);
    }
};

// ---- 2. LoadBiasL1SegTool: bias GM -> L1 full load (InitConstValue + PipeBarrier + DataCopyPad) ----
// Baseline equivalent: LoadChannelWiseL1Tools::LoadChannelWiseL1FullLoad non-quant branch
// (conv_instr_impl.h:41-56). Clear length = AlignB(loadNum,16)*sizeOfBias/32 (not 4x actualCo variant).
template <typename BlockCtx>
struct LoadBiasL1SegTool {
    using BiasT = typename BlockCtx::BiasType;

    __aicore__ inline void operator()(LocalTensor<BiasT>& biasL1, const GlobalTensor<BiasT>& biasGm,
                                      uint32_t loadNum) const
    {
        uint64_t byteNum = sizeof(BiasT);
        uint16_t initDataNum = static_cast<uint16_t>(AlignB(loadNum, BLOCK_L0_N) * byteNum / C0_SIZE);
        InitConstValueParams<BiasT> initParams(1, initDataNum, 0, 0);
        InitConstValue<BiasT>(biasL1, initParams);
        PipeBarrier<PIPE_MTE2>();

        DataCopyParams dataCopyParams(1, static_cast<uint16_t>(loadNum * byteNum), 0, 0);
        uint8_t rightPadding = static_cast<uint8_t>(AlignB(loadNum * byteNum, PADDING_ALIGN_SIZE) / byteNum -
                                                    loadNum);
        DataCopyPadParams padParams(true, 0, rightPadding, 0);
        DataCopyPad<BiasT>(biasL1, biasGm[0], dataCopyParams, padParams);
    }
};

// ---- 3. LoadBiasToBtSegTool: bias L1 -> BT/C2 (DataCopy, fp16 fixed-point adds fixShiftVal) ----
// Baseline equivalent: LoadBiasBtTools::LoadBiasBt (conv_instr_impl.h:85-110).
// Caller pre-offsets biasL1 by nL0Iter*nL0 (biasFullLoadFlag branch: offset = nBL1Iter*nBL1 + nL0Iter*nL0).
template <typename BlockCtx>
struct LoadBiasToBtSegTool {
    using BiasT = typename BlockCtx::BiasType;
    using L0cT = typename BlockCtx::L0cType;

    __aicore__ inline void operator()(LocalTensor<L0cT>& biasBT, const LocalTensor<BiasT>& biasL1,
                                      uint32_t currentNL0, uint8_t fixedShiftValue) const
    {
        DataCopyParams biasBtCopyParams(1, static_cast<uint16_t>(currentNL0 * sizeof(BiasT) / BT_BLOCK_SIZE), 0, 0);
#if defined(__DAV_35_FAMILY__)
        // fixed-point multiplication should set cvt_mode = 2 and fix_val, which is encapsulated by basic api.
        if constexpr (IsFixedPoint<BlockCtx>::value) {
            biasBtCopyParams.fixShiftVal = FIX_SHIFT_VAL_LEN_A16W16 - fixedShiftValue;
        }
#endif
        DataCopy(biasBT, biasL1, biasBtCopyParams);
    }
};

// ---- 4. SetupLoad3DSegTool: per-cell Load3D invariant setup ----
// Baseline equivalent: LoadAL0ToolsMMode::SetM/SetFirst + LoadAL1ToolsBase::SetLoad3dFMatrix
// (conv_instr_m_mode_impl.h:83-121, conv2d_v2_instr_base_impl.h:47-67).
// xt bitfield is taken directly from the host-pre-encoded unionDataXt (not re-encoded in-kernel).
template <typename BlockCtx, typename TilingData>
struct SetupLoad3DSegTool {
    __aicore__ inline void operator()(const TilingData& tiling, uint32_t curHiLoad, int32_t padTopL1,
                                      bool allPadFlag, uint32_t curSegM, uint32_t posM, uint64_t& load3dXtBase,
                                      uint64_t& load3dXmTmp) const
    {
        // FMatrix: all-pad segment uses the baseline defensive form (MIN_HI_WI + all MAX_PAD_R)
        uint8_t padList[4] = {static_cast<uint8_t>(tiling.padLeft), static_cast<uint8_t>(tiling.padRight),
                              static_cast<uint8_t>(padTopL1), static_cast<uint8_t>(MAX_PAD_R)};
        if (allPadFlag) {
            uint8_t padAll[4] = {static_cast<uint8_t>(MAX_PAD_R), static_cast<uint8_t>(MAX_PAD_R),
                                 static_cast<uint8_t>(MAX_PAD_R), static_cast<uint8_t>(MAX_PAD_R)};
            Load3DSetFMatrixCal(MIN_HI_WI, MIN_HI_WI, padAll);
        } else {
            Load3DSetFMatrixCal(curHiLoad, static_cast<uint32_t>(tiling.win), padList);
        }
        Load3DSetPaddingCal(tiling.offsetx);

        load3dXtBase = static_cast<uint64_t>(tiling.unionDataXt);
        load3dXmTmp = ((static_cast<uint64_t>(curSegM) & MASK_16) << MSTEP_OFFSET) |
                      ((static_cast<uint64_t>(allPadFlag ? 0 : posM) & MASK_16) << POSM_OFFSET);

#if defined(ASC_DEVKIT_VERSION_NUM) && (ASC_DEVKIT_VERSION_NUM >= 90000000)
        LoadDataRepeatParamWithStride repeatParams(0, 1, 0, static_cast<uint16_t>(AlignB(curSegM, M0) / M0));
        SetLoadDataRepeatWithStride(repeatParams);
#else
        LoadDataRepeatParam repeatParams(0, 1, 0, static_cast<uint16_t>(AlignB(curSegM, M0) / M0));
        SetLoadDataRepeat(repeatParams);
#endif
    }
};

// ---- 5. LoadBL0SegTool: Load2D BL1 -> BL0 with injectable MStartPosition/MStep ----
// Baseline equivalent: LoadBL0Tools::SetFirst/LoadBL0 (conv_instr_impl.h:122-161). Unlike full_mn
// LoadBL0Tool (MStartPosition hard-coded 0, MStep = n1PerCore), both are per-N-L0-pass injected here
// so N-L0 multi-pass shapes (nBL1 > nL0) stay supported.
// loadKStep = CeilDiv(currentKL0, GK0) is tool-internal (tail step: kL0Tail/k0, dtype-adaptive).
template <typename BlockCtx>
struct LoadBL0SegTool {
    using WeightT = typename BlockCtx::WeightType;

    __aicore__ inline void operator()(const LocalTensor<WeightT>& bl1, LocalTensor<WeightT>& bl0,
                                      uint32_t kStartPosition, uint32_t currentKL0, uint32_t srcStride,
                                      uint32_t mStartPosition, uint32_t mStep) const
    {
        uint32_t loadKStep = static_cast<uint32_t>(CeilDiv(currentKL0, BlockCtx::GK0));
        Load2DBitModeParam param;
        param.SetMStartPosition(mStartPosition);
        param.SetKStartPosition(kStartPosition);
        param.SetMStep(static_cast<uint16_t>(mStep));
        param.SetKStep(static_cast<uint16_t>(loadKStep));
        param.SetSrcStride(srcStride);
        param.SetDstStride(static_cast<uint16_t>(mStep));
        param.SetIfTranspose(false);
        LoadData<TPosition::B2, TPosition::B1, WeightT>(bl0, bl1, param);
    }
};

// ---- 6. CopyOutSegTool: Fixpipe L0C -> GM (NCHW COLUMN_MAJOR, dtype dispatch) ----
// Baseline equivalent: CopyOutToolsMMode::CopyOut + SetFixpipeIntriParams + SetBaseParams
// (conv_instr_m_mode_impl.h:196-237, 333-343, 381-432). mSize/nSize are the RAW per-segment sizes,
// srcStride is M-aligned. GM offset is pre-applied by the caller via the outputGm view.
// dtype dispatch (design §8): fp16 fixed-point chain (DEQF16 + FIXED_POINT config + fixShiftVal),
// bf16 -> F322BF16, fp32 -> NoQuant; fp16 with float L0C (toolchains without __DAV_35_FAMILY__)
// degrades to F322F16, matching baseline GetQuantPreFp32 (conv_instr_impl.h:357).
template <typename BlockCtx>
struct CopyOutSegTool {
    using OutputT = typename BlockCtx::OutputType;
    using L0cT = typename BlockCtx::L0cType;

    __aicore__ inline void operator()(GlobalTensor<OutputT>& outputGm, LocalTensor<L0cT>& cl0, uint32_t curML0,
                                      uint32_t curNL0, uint64_t hwOut, uint8_t fixedShiftValue) const
    {
        FixpipeParamsArch3510<CO2Layout::COLUMN_MAJOR> fp;
#if defined(__DAV_35_FAMILY__)
        if constexpr (IsFixedPoint<BlockCtx>::value) {
            fp.fixShiftVal = FIX_SHIFT_VAL_LEN_A16W16 - fixedShiftValue;
        }
#endif
        fp.nSize = static_cast<uint16_t>(curNL0);
        fp.mSize = static_cast<uint16_t>(curML0);
        fp.srcStride = static_cast<uint16_t>(AlignB(curML0, BLOCK_L0_M));
        fp.dstStride = static_cast<uint32_t>(hwOut);
        fp.unitFlag = UNIT_FLAG_ENABLE_WITH_FLIP;
        fp.params.dnNum = 1;
        fp.params.srcNzMatrixStride = static_cast<uint32_t>(curNL0 * curML0 / BLOCK_L0_N);
        fp.params.dstDnMatrixStride = static_cast<uint32_t>(hwOut);
        fp.params.srcNzC0Stride = 1;

        if constexpr (IsFixedPoint<BlockCtx>::value) {
            fp.quantPre = QuantMode_t::DEQF16;
            fp.deqScalar = DEQ_SCALAR_ONE;
            Fixpipe<OutputT, L0cT, CFG_COLUMN_MAJOR_FIXED_POINT>(outputGm, cl0, fp);
        } else if constexpr (AscendC::IsSameType<OutputT, bfloat16_t>::value) {
            fp.quantPre = QuantMode_t::F322BF16;
            fp.deqScalar = DEQ_SCALAR_ONE;
            Fixpipe<OutputT, L0cT, CFG_COLUMN_MAJOR>(outputGm, cl0, fp);
        } else if constexpr (AscendC::IsSameType<OutputT, float>::value) {
            fp.quantPre = QuantMode_t::NoQuant;
            fp.deqScalar = DEQ_SCALAR_ONE;
            Fixpipe<OutputT, L0cT, CFG_COLUMN_MAJOR>(outputGm, cl0, fp);
        } else {
            // half output with float L0C (fixed-point chain unavailable on this toolchain)
            fp.quantPre = QuantMode_t::F322F16;
            fp.deqScalar = DEQ_SCALAR_ONE;
            Fixpipe<OutputT, L0cT, CFG_COLUMN_MAJOR>(outputGm, cl0, fp);
        }
    }
};

} // namespace only_bl1_fullload

#endif // ONLY_BL1_FULLLOAD_TILE_OPS_H
