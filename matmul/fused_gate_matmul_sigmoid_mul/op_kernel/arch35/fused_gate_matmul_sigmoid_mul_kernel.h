/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "fused_gate_matmul_sigmoid_mul_epilogue.h"
#include "blaze/gemm/block/block_mmad_matmul_basic.h"
#include "blaze/gemm/block/block_mmad_matmul_bl1_full_load.h"

namespace FGM {
namespace Detail {
struct CoreRows {
    uint64_t begin;
    uint32_t count;
};

__aicore__ inline CoreRows GetCoreRows(const FusedGateMatmulSigmoidMulParams& params, uint32_t coreIdx)
{
    const uint32_t rowsPerCore = params.m / params.usedCoreNum;
    const uint32_t remainder = params.m % params.usedCoreNum;
    return {static_cast<uint64_t>(coreIdx) * rowsPerCore + Min(coreIdx, remainder),
            rowsPerCore + (coreIdx < remainder)};
}

template <typename BlockMmad, typename TensorB, typename TensorBias>
__aicore__ inline void ComputeTile(BlockMmad& blockMmad, TensorB& gmB, TensorBias& gmBias, GM_ADDR x,
                                   __gm__ float* workspace, const CoreRows& rows,
                                   const FusedGateMatmulSigmoidMulParams& params, uint16_t slot)
{
    const int64_t m = rows.count;
    const int64_t n = params.n;
    const int64_t k = params.k;
    auto xAddr = reinterpret_cast<__gm__ bfloat16_t*>(x) + rows.begin * k;
    auto gmA = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>(xAddr),
                                    Blaze::Gemm::MakeNDExtLayout<bfloat16_t>(m, k, k));
    auto gmC = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>(workspace),
                                    Blaze::Gemm::MakeNDExtLayout<float>(m, n, n));
    typename BlockMmad::TupleShape tileShape{m, n, k, 1L};
    blockMmad(gmA, gmB, gmBias, gmC, tileShape);
    Sync::NotifyVector<Sync::SYNC_MODE_INTRA, PIPE_FIX>(GATE_READY_FLAG + slot, true);
}

template <uint32_t CvStages, bool FullLoadWeight>
__aicore__ inline void RunCube(GM_ADDR x, GM_ADDR weight, __gm__ float* workspace,
                               const FusedGateMatmulSigmoidMulTilingData& tiling, const CoreRows& rows)
{
    using LayoutA = asc::te::nd_ext_layout_ptn;
    using LayoutB = asc::te::dn_ext_layout_ptn;
    using LayoutC = asc::te::nd_ext_layout_ptn;
    using DispatchPolicy = AscendC::Std::conditional_t<FullLoadWeight, Blaze::Gemm::MatmulMultiBlockBFullLoad<>,
                                                       Blaze::Gemm::MatmulMultiBlockBasic<>>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, bfloat16_t, LayoutA, bfloat16_t, LayoutB, float,
                                                    LayoutC, float, LayoutC>;
    using MakeLayoutB = asc::te::frame_layout_format<LayoutB, AscendC::Std::Int<asc::te::c0_element<bfloat16_t>>>;

    const auto& params = tiling.params;
    const auto& cubeTiling = tiling.cubeTiling;
    typename BlockMmad::Params mmaParams{};
    mmaParams.aGmAddr = x;
    mmaParams.bGmAddr = weight;
    mmaParams.mL1 = CeilAlign(cubeTiling.baseM, CUBE_ALIGN);
    mmaParams.nL1 = CeilAlign(params.n, CUBE_ALIGN);
    mmaParams.kL1 = cubeTiling.kL1;
    mmaParams.mL0 = cubeTiling.baseM;
    mmaParams.nL0 = params.n;
    mmaParams.kL0 = cubeTiling.baseK;
    mmaParams.l1Stages = cubeTiling.l1BufferNum;
    mmaParams.l0cStages = CvStages;
    if constexpr (FullLoadWeight) {
        mmaParams.oriK = params.k;
    }

    BlockMmad blockMmad;
    blockMmad.Init(mmaParams);
    const int64_t n = params.n;
    const int64_t k = params.k;
    auto gmB = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::gm>(reinterpret_cast<__gm__ bfloat16_t*>(weight)),
        MakeLayoutB{}(k, n));
    auto gmBias = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::gm>(static_cast<__gm__ float*>(nullptr)),
        Blaze::Gemm::MakeNDExtLayout<float>(1L, n, n));

    if constexpr (CvStages == FGM_SINGLE_STAGE) {
        ComputeTile(blockMmad, gmB, gmBias, x, workspace, rows, params, 0);
    } else {
        const uint32_t tileCount = CeilDiv(rows.count, cubeTiling.baseM);
        for (uint32_t tile = 0; tile < tileCount; ++tile) {
            const uint16_t slot = tile % CvStages;
            if (tile >= CvStages) {
                Sync::WaitForVector<Sync::SYNC_MODE_INTRA, PIPE_FIX>(SLOT_FREE_FLAG + slot, true);
            }
            const uint32_t offset = tile * cubeTiling.baseM;
            const CoreRows tileRows{rows.begin + offset, Min(rows.count - offset, cubeTiling.baseM)};
            ComputeTile(blockMmad, gmB, gmBias, x, workspace + slot * params.workspaceTileElements, tileRows, params,
                        slot);
        }
    }
}

template <uint32_t CvStages>
__aicore__ inline void RunVectorTile(BlockEpilogueFusedGateMatmulSigmoidMul<CvStages>& epilogue,
                                     __gm__ float* workspace, const CoreRows& rows,
                                     const FusedGateMatmulSigmoidMulParams& params, uint16_t slot, bool reuse)
{
    AscendC::GlobalTensor<float> gateWorkspace;
    if (params.k != 0) {
        gateWorkspace.SetGlobalBuffer(workspace + slot * params.workspaceTileElements);
    }
    epilogue(gateWorkspace, rows.begin * params.n, rows.count * params.n, params.d, slot, reuse, params.k == 0);
}

template <uint32_t CvStages>
__aicore__ inline void RunVector(GM_ADDR attention, GM_ADDR y, __gm__ float* workspace,
                                 const FusedGateMatmulSigmoidMulTilingData& tiling, const CoreRows& rows)
{
    const auto& params = tiling.params;
    const uint32_t baseM = tiling.cubeTiling.baseM;
    BlockEpilogueFusedGateMatmulSigmoidMul<CvStages> epilogue;
    epilogue.Init(attention, y, params, baseM);
    if constexpr (CvStages == FGM_SINGLE_STAGE) {
        RunVectorTile(epilogue, workspace, rows, params, 0, false);
    } else {
        const uint32_t tileCount = CeilDiv(rows.count, baseM);
        for (uint32_t tile = 0; tile < tileCount; ++tile) {
            const uint32_t offset = tile * baseM;
            const CoreRows tileRows{rows.begin + offset, Min(rows.count - offset, baseM)};
            RunVectorTile(epilogue, workspace, tileRows, params, tile % CvStages, tile + CvStages < tileCount);
        }
    }
}
} // namespace Detail

template <uint32_t CvStages, bool FullLoadWeight>
__aicore__ inline void FusedGateMatmulSigmoidMulKernel(GM_ADDR x, GM_ADDR weight, GM_ADDR attention, GM_ADDR y,
                                                       GM_ADDR workspace,
                                                       const FusedGateMatmulSigmoidMulTilingData& tiling)
{
    const auto& params = tiling.params;
    if (params.m == 0 || params.n == 0 || params.d == 0) {
        return;
    }
    uint32_t coreIdx = AscendC::GetBlockIdx();
    if ASCEND_IS_AIV {
        coreIdx /= AscendC::GetTaskRation();
    }
    if (coreIdx >= params.usedCoreNum) {
        return;
    }

    const auto rows = Detail::GetCoreRows(params, coreIdx);
    __gm__ float* gateWorkspace = nullptr;
    if (params.k != 0) {
        auto workspaceAddr = reinterpret_cast<__gm__ float*>(GetUserWorkspace(workspace));
        gateWorkspace = workspaceAddr + static_cast<uint64_t>(coreIdx) * CvStages * params.workspaceTileElements;
    }
    if ASCEND_IS_AIC {
        if (params.k != 0) {
            Detail::RunCube<CvStages, FullLoadWeight>(x, weight, gateWorkspace, tiling, rows);
        }
    }
    if ASCEND_IS_AIV {
        Detail::RunVector<CvStages>(attention, y, gateWorkspace, tiling, rows);
    }
}
} // namespace FGM
