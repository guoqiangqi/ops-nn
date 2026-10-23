/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_mat_mul_add_mul_blaze.h
 * \brief Blaze assembly for the FusedMatMul MM add/mul templates on DAV_3510.
 *
 * Uses existing Blaze kernel specializations with our BlockEpilogueFmmAddMul.
 * Supports all MM add/mul template modes:
 *   - OTF (NO_FULL + ON_THE_FLY): fixpipe_opti with L0C2OUT=0
 *   - 1V2 (NO_FULL + ND_FIXPIPE_1_2): fixpipe_opti with L0C2OUT=2
 *   - A full-load (A_FULL + OTF): al1_full_load with conditional MIX
 *   - B full-load (B_FULL + OTF/1V2): bl1_full_load with conditional MIX
 *   - StreamK (NO_FULL + OTF/1V2): streamk kernel with workspace reduce + fusion
 *
 * AIC: BlockMmad (existing) -> UB accumulator
 * AIV: BlockEpilogueFmmAddMul (ours) -> acc ±× x3 -> GM
 */

#pragma once

#include "blaze/epilogue/block/block_epilogue_fmm_add_mul.h"
#include "blaze/gemm/block/block_mmad.h"
#include "blaze/gemm/block/block_mmad_matmul_fixpipe_opti.h"
#include "blaze/gemm/block/block_mmad_matmul_al1_full_load.h"
#include "blaze/gemm/block/block_mmad_matmul_bl1_full_load.h"
#include "blaze/gemm/block/block_mmad_matmul_streamk.h"
#include "blaze/gemm/block/block_scheduler_matmul_basic.h"
#include "blaze/gemm/block/block_scheduler_matmul_streamk.h"
#include "blaze/gemm/kernel/kernel_universal.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#include "fused_mat_mul_tiling_data.h"

namespace FusedMatMulBlaze {

// inner_precise = 0 (high precision) keeps the accumulator in FP32; 1 (high performance) fuses in the
// element domain, mirroring the legacy MmOutTypeSelector of MatMulMixWithoutQueActKernel.
template <typename CType, int8_t InnerPrecise>
struct FmmAccTypeSelector {
    static constexpr bool useFloat = (InnerPrecise == 0);
    using type = AscendC::Std::conditional_t<useFloat, float, CType>;
};

template <bool ATran, bool BTran>
struct FmmLayoutSelection {
    using LayoutA = AscendC::Std::conditional_t<ATran, asc::te::dn_ext_layout_ptn, asc::te::nd_ext_layout_ptn>;
    using LayoutB = AscendC::Std::conditional_t<BTran, asc::te::dn_ext_layout_ptn, asc::te::nd_ext_layout_ptn>;
};

// Full-load mode constants matching MatMulV3FullLoad enum values from tiling
constexpr uint64_t FMM_FULL_LOAD_NONE = 0;
constexpr uint64_t FMM_FULL_LOAD_A = 1;
constexpr uint64_t FMM_FULL_LOAD_B = 2;
// L0C2OUT mode constants matching MatMulV3L0C2Out enum values from tiling
constexpr uint64_t FMM_L0C2OUT_OTF = 0;
constexpr uint64_t FMM_L0C2OUT_1V2 = 2;

// ----------------------------- OTF / 1V2 (NO_FULL or B_FULL via fixpipe_opti/bl1) -----------------------------
// Uses existing kernel_matmul_fixpipe_opti.h (MIX, supports both OTF and 1V2)
// and kernel_matmul_bl1_full_load.h (conditional MIX for B full-load).
template <typename AType, typename BType, typename CType, typename BiasType, bool ATran, bool BTran,
          uint64_t FusedOpType, int8_t InnerPrecise, uint64_t L0C2OutMode, uint64_t FullLoadMode>
__aicore__ inline void FusedMatMulAddMulKernel(GM_ADDR x1GM, GM_ADDR x2GM, GM_ADDR biasGM, GM_ADDR x3GM, GM_ADDR yGM,
                                               GM_ADDR workspaceGM, const MatMulV3BasicTilingData& tiling)
{
    using AccType = typename FmmAccTypeSelector<CType, InnerPrecise>::type;
    static constexpr bool IS_MUL = (FusedOpType == 2U);
    using Layouts = FmmLayoutSelection<ATran, BTran>;
    using Layout = asc::te::nd_ext_layout_ptn;
    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;

    // B full-load: bl1_full_load policy; A full-load: al1_full_load policy; otherwise fixpipe_opti
    using DispatchPolicy = AscendC::Std::conditional_t<
        FullLoadMode == FMM_FULL_LOAD_B, Blaze::Gemm::MatmulMultiBlockBFullLoad<L0C2OutMode, FusedOpType>,
        AscendC::Std::conditional_t<FullLoadMode == FMM_FULL_LOAD_A,
                                    Blaze::Gemm::MatmulMultiBlockAFullLoad<FMM_FULL_LOAD_A, FusedOpType>,
                                    Blaze::Gemm::MatmulMultiBlockFixpipeOpti<L0C2OutMode, FusedOpType>>>;

    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerMatmulBasic<ProblemShape, FullLoadMode, false, true>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, AType, typename Layouts::LayoutA, BType,
                                                    typename Layouts::LayoutB, AccType, Layout, BiasType, Layout>;
    using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueFmmAddMul<DispatchPolicy, CType, AccType, IS_MUL>;
    using MatmulKernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using KernelParams = typename MatmulKernel::Params;

    // FP32 accumulators need the two AIVs to split M so the acc image plus x3/output staging fits in UB.
    const uint8_t splitM = AscendC::IsSameType<AccType, float>::value ? 1U : 0U;
    // ND_FIXPIPE_1_2 pads every fixpipe row to the 16-element cube block.
    const uint32_t ubPitchGran = L0C2OutMode == FMM_L0C2OUT_1V2 ? 16U : 0U;

    // BlockMmad::Params layouts differ per dispatch policy:
    //   al1_full_load(15): {a,b,c,bias, oriK, mL1,kL1, mL0,nL0,kL0, l1Stages,l0cStages, rowStride, splitM,ubDB}
    //   bl1_full_load(18): {a,b,c,bias,groupList,workspace, oriK, mL1,nL1,kL1, mL0,nL0,kL0,
    //                       l1Stages,l0cStages, splitM,ubDB, rowStride}
    //   fixpipe_opti(19):  bl1 layout + ubPitchGran
    typename BlockMmad::Params mmadParams = {};
    if constexpr (FullLoadMode == FMM_FULL_LOAD_A) {
        mmadParams = {x1GM, x2GM, nullptr, biasGM, tiling.k,
                      tiling.mL1, tiling.kL1, tiling.baseM, tiling.baseN, tiling.baseK,
                      tiling.l1BufferNum, tiling.l0cDB, tiling.rowStride, splitM, 1U};
    } else if constexpr (FullLoadMode == FMM_FULL_LOAD_B) {
        mmadParams = {x1GM, x2GM, nullptr, biasGM, nullptr, workspaceGM, tiling.k,
                      tiling.mL1, tiling.nL1, tiling.kL1, tiling.baseM, tiling.baseN, tiling.baseK,
                      tiling.l1BufferNum, tiling.l0cDB, splitM, 1U, tiling.rowStride};
    } else {
        mmadParams = {x1GM, x2GM, nullptr, biasGM, nullptr, workspaceGM, tiling.k,
                      tiling.mL1, tiling.nL1, tiling.kL1, tiling.baseM, tiling.baseN, tiling.baseK,
                      tiling.l1BufferNum, tiling.l0cDB, splitM, 1U, tiling.rowStride, ubPitchGran};
    }

    KernelParams params = {
        {tiling.m, tiling.n, tiling.k, 1},
        mmadParams,
        {x3GM, yGM, workspaceGM, false, tiling.m},
        {tiling.mL1, tiling.nL1, tiling.kL1, tiling.baseM, tiling.baseN, tiling.baseK, tiling.mTailCnt, tiling.nTailCnt,
         tiling.mBaseTailSplitCnt, tiling.nBaseTailSplitCnt, tiling.mTailMain, tiling.nTailMain,
         static_cast<uint8_t>(tiling.mmadParam > 0 ? 1 : 0), static_cast<uint32_t>(tiling.l2CacheDisable),
         tiling.sliceM, tiling.srcNdStride, tiling.innerBatch, tiling.aswWindowLen}};

    MatmulKernel kernel;
    kernel(params);
}

// ----------------------------- transpose dispatch (mode-aware) -----------------------------
template <uint64_t FusedOpType, int8_t InnerPrecise, uint64_t L0C2OutMode, uint64_t FullLoadMode>
__aicore__ inline void FusedMatMulAddMulBasicDispatch(GM_ADDR x1GM, GM_ADDR x2GM, GM_ADDR biasGM, GM_ADDR x3GM,
                                                      GM_ADDR yGM, GM_ADDR workspaceGM,
                                                      const MatMulV3BasicTilingData& tiling, bool aTran, bool bTran)
{
    if (aTran) {
        if (bTran) {
            FusedMatMulAddMulKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, true, true, FusedOpType, InnerPrecise,
                                    L0C2OutMode, FullLoadMode>(x1GM, x2GM, biasGM, x3GM, yGM, workspaceGM, tiling);
        } else {
            FusedMatMulAddMulKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, true, false, FusedOpType, InnerPrecise,
                                    L0C2OutMode, FullLoadMode>(x1GM, x2GM, biasGM, x3GM, yGM, workspaceGM, tiling);
        }
    } else {
        if (bTran) {
            FusedMatMulAddMulKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, false, true, FusedOpType, InnerPrecise,
                                    L0C2OutMode, FullLoadMode>(x1GM, x2GM, biasGM, x3GM, yGM, workspaceGM, tiling);
        } else {
            FusedMatMulAddMulKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, false, false, FusedOpType, InnerPrecise,
                                    L0C2OutMode, FullLoadMode>(x1GM, x2GM, biasGM, x3GM, yGM, workspaceGM, tiling);
        }
    }
}

// ----------------------------- mode-agnostic entry (called from fused_mat_mul.cpp) -----------------------------
// Selects the appropriate template based on tiling data's fullLoad and l0C2Out fields.
// A full-load is not yet supported (al1 kernel is AIC_ONLY) — falls back to B-full/fixpipe path.
template <uint64_t FusedOpType, int8_t InnerPrecise>
__aicore__ inline void FusedMatMulAddMulEntry(GM_ADDR x1GM, GM_ADDR x2GM, GM_ADDR biasGM, GM_ADDR x3GM, GM_ADDR yGM,
                                              GM_ADDR workspaceGM, const MatMulV3BasicTilingData& tiling, bool aTran,
                                              bool bTran, uint64_t fullLoadMode, uint64_t l0C2OutMode)
{
    if (fullLoadMode == FMM_FULL_LOAD_B) {
        if (l0C2OutMode == FMM_L0C2OUT_1V2) {
            FusedMatMulAddMulBasicDispatch<FusedOpType, InnerPrecise, FMM_L0C2OUT_1V2, FMM_FULL_LOAD_B>(
                x1GM, x2GM, biasGM, x3GM, yGM, workspaceGM, tiling, aTran, bTran);
        } else {
            FusedMatMulAddMulBasicDispatch<FusedOpType, InnerPrecise, FMM_L0C2OUT_OTF, FMM_FULL_LOAD_B>(
                x1GM, x2GM, biasGM, x3GM, yGM, workspaceGM, tiling, aTran, bTran);
        }
    } else if (fullLoadMode == FMM_FULL_LOAD_A) {
        // A full-load: CMCT only has OTF mode (no 1V2 for A full-load)
        FusedMatMulAddMulBasicDispatch<FusedOpType, InnerPrecise, FMM_L0C2OUT_OTF, FMM_FULL_LOAD_A>(
            x1GM, x2GM, biasGM, x3GM, yGM, workspaceGM, tiling, aTran, bTran);
    } else {
        if (l0C2OutMode == FMM_L0C2OUT_1V2) {
            FusedMatMulAddMulBasicDispatch<FusedOpType, InnerPrecise, FMM_L0C2OUT_1V2, FMM_FULL_LOAD_NONE>(
                x1GM, x2GM, biasGM, x3GM, yGM, workspaceGM, tiling, aTran, bTran);
        } else {
            FusedMatMulAddMulBasicDispatch<FusedOpType, InnerPrecise, FMM_L0C2OUT_OTF, FMM_FULL_LOAD_NONE>(
                x1GM, x2GM, biasGM, x3GM, yGM, workspaceGM, tiling, aTran, bTran);
        }
    }
}

// ----------------------------- StreamK kernel -----------------------------
// Reuses kernel_matmul_streamk.h (no modification) + our BlockEpilogueFmmAddMul.
// The streamK kernel calls epilogueOp.Init(7 params) + epilogueOp() (no params).
template <typename AType, typename BType, typename CType, typename BiasType, bool ATran, bool BTran,
          uint64_t FusedOpType, int8_t InnerPrecise, uint64_t L0C2OutMode>
__aicore__ inline void FusedMatMulAddMulStreamKKernel(GM_ADDR x1GM, GM_ADDR x2GM, GM_ADDR biasGM, GM_ADDR x3GM,
                                                      GM_ADDR yGM, GM_ADDR workspaceGM,
                                                      const MatMulV3BasicTilingData& tiling)
{
    using AccType = typename FmmAccTypeSelector<CType, InnerPrecise>::type;
    static constexpr bool IS_MUL = (FusedOpType == 2U);
    using Layouts = FmmLayoutSelection<ATran, BTran>;
    using Layout = asc::te::nd_ext_layout_ptn;
    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using DispatchPolicy = Blaze::Gemm::MatmulMultiBlockWithStreamK<
        static_cast<Blaze::Gemm::MatMulL0C2Out>(L0C2OutMode), FusedOpType>;
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerMatmulStreamK<ProblemShape>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, AType, typename Layouts::LayoutA, BType,
                                                    typename Layouts::LayoutB, float, Layout, BiasType, Layout>;
    using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueFmmAddMul<DispatchPolicy, CType, AccType, IS_MUL>;
    using MatmulKernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using KernelParams = typename MatmulKernel::Params;

    KernelParams params = {
        {tiling.m, tiling.n, tiling.k, 1},
        {x1GM, x2GM, nullptr, biasGM, nullptr, workspaceGM, tiling.mL1, tiling.nL1, tiling.kL1, tiling.baseM,
         tiling.baseN, tiling.baseK, tiling.l1BufferNum, tiling.l0cDB},
        {x3GM, yGM, workspaceGM, false, tiling.m},
        {tiling.usedCoreNum, tiling.baseM, tiling.baseN, tiling.baseK, tiling.skSingleCoreK, tiling.kL1,
         static_cast<uint8_t>(tiling.mmadParam > 0 ? 1 : 0), static_cast<uint32_t>(tiling.l2CacheDisable),
         tiling.aswWindowLen}};

    MatmulKernel kernel;
    kernel(params);
}

// ----------------------------- K=0 special path (MM only, Tensor API) -----------------------------
constexpr uint64_t FMM_KEQ_ZERO_COPY_UB_SIZE = 32 * 1024;

template <class X_DTYPE>
__aicore__ inline void FusedMatMulKEqZeroAddMm(GM_ADDR x3GM, GM_ADDR yGM,
                                               const MatMulV3KEqZeroBasicTilingData& tilingData)
{
    if ASCEND_IS_AIC {
        return;
    }
    const uint64_t totalDataAmount = tilingData.totalDataAmount;
    const uint64_t aivNum = tilingData.aivNum;
    if (aivNum == 0 || totalDataAmount == 0) {
        return;
    }
    const uint64_t dataCountPerAiv = Ceil(totalDataAmount, aivNum);
    const uint64_t coreOffset = AscendC::GetBlockIdx() * dataCountPerAiv;
    if (coreOffset >= totalDataAmount) {
        return;
    }
    const uint64_t copyDataAmount = AscendC::Std::min(dataCountPerAiv, totalDataAmount - coreOffset);
    const uint64_t chunkDataCount = FMM_KEQ_ZERO_COPY_UB_SIZE / sizeof(X_DTYPE);

    uint64_t copied = 0;
    while (copied < copyDataAmount) {
        const uint64_t outputOffset = coreOffset + copied;
        uint64_t curCopyCount = AscendC::Std::min(chunkDataCount, copyDataAmount - copied);
        auto ubStorage = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::ub, X_DTYPE>(0),
            asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn>(1, static_cast<int64_t>(curCopyCount)));
        auto x3GmStorage = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::gm>(reinterpret_cast<__gm__ X_DTYPE*>(x3GM) + outputOffset),
            asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn>(1, static_cast<int64_t>(curCopyCount)));
        auto yGmStorage = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::gm>(reinterpret_cast<__gm__ X_DTYPE*>(yGM) + outputOffset),
            asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn>(1, static_cast<int64_t>(curCopyCount)));

        auto copyGmToUb = asc::te::make_copy(asc::te::copy_gm_to_ub{});
        asc::te::copy(copyGmToUb, ubStorage, x3GmStorage);
        SetFlag<HardEvent::MTE2_MTE3>(static_cast<event_t>(0));
        WaitFlag<HardEvent::MTE2_MTE3>(static_cast<event_t>(0));
        auto copyUbToGm = asc::te::make_copy(asc::te::copy_ub_to_gm{});
        asc::te::copy(copyUbToGm, yGmStorage, ubStorage);
        SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(0));
        WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(0));
        copied += curCopyCount;
    }
}

struct FmmKeqZeroClearVfParams {
    __ubuf__ DTYPE_Y* outAddr{nullptr};
    uint32_t elemCount{0};
};

static __simd_vf__ inline void FmmKeqZeroClearVf(const FmmKeqZeroClearVfParams params)
{
    constexpr uint32_t vl = AscendC::GetVecLen() / sizeof(DTYPE_Y);
    const uint32_t loops = (params.elemCount + vl - 1U) / vl;
    for (uint32_t i = 0; i < loops; ++i) {
        const uint32_t remain = params.elemCount - i * vl;
        uint32_t valid = remain < vl ? remain : vl;
        AscendC::Reg::MaskReg mask = AscendC::Reg::UpdateMask<DTYPE_Y>(valid);
        AscendC::Reg::RegTensor<DTYPE_Y> zeroReg;
        AscendC::Reg::Duplicate(zeroReg, static_cast<DTYPE_Y>(0));
        AscendC::Reg::DataCopy<DTYPE_Y, AscendC::Reg::StoreDist::DIST_NORM_B32>(params.outAddr + i * vl, zeroReg, mask);
    }
}

__aicore__ inline void FusedMatMulKEqZeroMulMm(GM_ADDR biasGM, GM_ADDR yGM,
                                               const MatMulV3KEqZeroBasicTilingData& tilingData)
{
    (void)biasGM;
    if ASCEND_IS_AIC {
        return;
    }
    const uint64_t aivNum = tilingData.aivNum;
    const uint64_t totalDataAmount = tilingData.totalDataAmount;
    if (aivNum == 0 || totalDataAmount == 0) {
        return;
    }
    const uint64_t everyAivDataCount = Ceil(totalDataAmount, aivNum);
    const uint64_t noTailAivNum = MMV3DivFloor(totalDataAmount, everyAivDataCount);
    const uint64_t tailDataCount = totalDataAmount - everyAivDataCount * noTailAivNum;
    const uint64_t usedAivNum = noTailAivNum + static_cast<uint64_t>(tailDataCount != 0);

    const uint64_t coreIdx = AscendC::GetBlockIdx();
    if (coreIdx >= usedAivNum) {
        return;
    }
    uint64_t copyDataAmount = everyAivDataCount;
    if (tailDataCount != 0 && coreIdx == usedAivNum - 1) {
        copyDataAmount = tailDataCount;
    }

    const uint64_t chunkElemCount = FMM_KEQ_ZERO_COPY_UB_SIZE / sizeof(DTYPE_Y);
    uint64_t cleared = 0;
    while (cleared < copyDataAmount) {
        const uint64_t curCount = AscendC::Std::min(chunkElemCount, copyDataAmount - cleared);
        auto ubStorage = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::ub, DTYPE_Y>(0),
            asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn>(1, static_cast<int64_t>(curCount)));
        FmmKeqZeroClearVfParams vfParams{reinterpret_cast<__ubuf__ DTYPE_Y*>(ubStorage.data().get()),
                                         static_cast<uint32_t>(curCount)};
        asc_vf_call<FmmKeqZeroClearVf>(vfParams);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(static_cast<event_t>(0));
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(static_cast<event_t>(0));
        auto yGmStorage = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::gm>(reinterpret_cast<__gm__ DTYPE_Y*>(yGM) +
                                                         coreIdx * everyAivDataCount + cleared),
            asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn>(1, static_cast<int64_t>(curCount)));
        auto copyUbToGm = asc::te::make_copy(asc::te::copy_ub_to_gm{});
        asc::te::copy(copyUbToGm, yGmStorage, ubStorage);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(static_cast<event_t>(0));
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(static_cast<event_t>(0));
        cleared += curCount;
    }
}

} // namespace FusedMatMulBlaze
