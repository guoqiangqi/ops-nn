/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file mat_mul_basic_split_k.h
 * \brief
 */
#pragma once

#include "blaze/gemm/kernel/kernel_universal.h"
#include "blaze/gemm/block/block_mmad.h"
#include "blaze/gemm/block/block_scheduler_matmul_basic.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#include "blaze/gemm/utils/layout_utils.h"

namespace MatmulV3Advanced {

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class A_LAYOUT, class B_LAYOUT, class C_LAYOUT,
          bool IS_SPLIT_SINGLE_CORE_K = true, uint64_t NON_CONTIGIOUS_TYPE = 0>
__aicore__ inline void MatMulBasicSplitKKernel(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM, GM_ADDR cGM,
                                               GM_ADDR workspaceGM, const MatMulV3BasicTilingData& tilingData,
                                               int64_t batch = 0)
{
    // 定义矩阵的类型和布局
    using AType = A_TYPE;
    using BType = B_TYPE;
    using BiasType = BIAS_TYPE;
    using OutType = C_TYPE;

    using LayoutA = A_LAYOUT;
    using LayoutB = B_LAYOUT;
    using LayoutC = C_LAYOUT;
    using LayoutBias = LayoutC;

    // 定义shape的形状，tuple保存 m n k batch
    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;

    // 定义scheduler类型
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerMatmulBasic<ProblemShape,
                                                                         Blaze::Gemm::NONE_FULL_LOAD_MODE>;

    // 定义MMAD类型
    using DispatchPolicy = Blaze::Gemm::MatmulMultiBlockBasicSplitK<
        Blaze::Gemm::NONE_FULL_LOAD_MODE, IS_SPLIT_SINGLE_CORE_K, Blaze::Gemm::KernelMmadMultiBlockBasic,
        NON_CONTIGIOUS_TYPE>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, AType, LayoutA, BType, LayoutB, OutType, LayoutC,
                                                    BiasType, LayoutBias>;

    // 定义BlockEpilogue类型
    using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueEmpty;

    // 定义Kernel类型
    using MatmulKernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    // Physical A strides belong to the caller; the Kernel does not interpret rowStride/srcNdStride.
    auto strideA = [&]() __aicore__ {
        if constexpr (NON_CONTIGIOUS_TYPE ==
                      static_cast<uint64_t>(Blaze::Gemm::NoContiguousType::NON_CONTIGUOUS_TYPE_SLICE)) {
            return asc::te::make_stride(static_cast<int64_t>(tilingData.srcNdStride),
                                        asc::te::make_stride(static_cast<uint64_t>(tilingData.k), 1L));
        } else if constexpr (!BlockMmad::TRANS_A) {
            uint64_t rowStride = tilingData.rowStride == 0 ? tilingData.k : tilingData.rowStride;
            return asc::te::make_stride(static_cast<uint64_t>(tilingData.m) * rowStride,
                                        asc::te::make_stride(asc::te::make_stride(asc::te::_0{}, rowStride),
                                                             asc::te::make_stride(asc::te::_0{}, asc::te::_1{})));
        } else {
            return AscendC::Std::ignore_t{};
        }
    }();
    using Params = typename MatmulKernel::template Params<decltype(strideA)>;
    Params params = {{tilingData.m, tilingData.n, tilingData.k, batch}, // shape
                     {aGM, bGM, cGM, biasGM, nullptr, nullptr, tilingData.mL1, tilingData.nL1, tilingData.kL1,
                      tilingData.baseM, tilingData.baseN, tilingData.baseK, tilingData.l1BufferNum, tilingData.l0cDB,
                      tilingData.k, 0, tilingData.splitSingleCoreKBase},
                     {}, // epilogue args
                     {tilingData.mL1, tilingData.nL1, tilingData.kL1, tilingData.baseM, tilingData.baseN,
                      tilingData.baseK, tilingData.mTailCnt, tilingData.nTailCnt, tilingData.mBaseTailSplitCnt,
                      tilingData.nBaseTailSplitCnt, tilingData.mTailMain, tilingData.nTailMain, tilingData.mmadParam,
                      static_cast<uint32_t>(tilingData.l2CacheDisable), tilingData.sliceM, tilingData.srcNdStride,
                      tilingData.innerBatch, tilingData.aswWindowLen}}; // scheduler params
    params.strideA = strideA;
    MatmulKernel mm;
    mm(params);
}
} // namespace MatmulV3Advanced
