/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file mat_mul_pingpong_basic.h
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
          uint64_t FULL_LOAD_MODE = 0, uint64_t FUSED_OP_TYPE = 0, uint64_t NON_CONTIGIOUS_TYPE = 0>
__aicore__ inline void MatMulBasicKernel(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM, GM_ADDR cGM, GM_ADDR workspaceGM,
                                         const MatMulV3BasicTilingData& tilingData)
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
    constexpr bool isSlice = NON_CONTIGIOUS_TYPE ==
                             static_cast<uint64_t>(Blaze::Gemm::NoContiguousType::NON_CONTIGUOUS_TYPE_SLICE);
    auto m = [&]() __aicore__ {
        if constexpr (isSlice) {
            return Blaze::make_shape(static_cast<int64_t>(tilingData.sliceM),
                                     static_cast<int64_t>(tilingData.m / tilingData.sliceM));
        } else {
            return static_cast<int64_t>(tilingData.m);
        }
    }();
    auto problemShape = Blaze::make_shape(m, static_cast<int64_t>(tilingData.n), static_cast<int64_t>(tilingData.k),
                                          Blaze::_1{}, static_cast<int64_t>(tilingData.m),
                                          static_cast<int64_t>(tilingData.n));
    using ProblemShape = decltype(problemShape);

    static constexpr bool isNDFormat = !(Blaze::Gemm::IsWeightNz<LayoutB>::value);
    static constexpr bool isFp32 = (AscendC::Std::is_same_v<BType, float>);
    // 定义scheduler类型
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerMatmulBasic<ProblemShape, FULL_LOAD_MODE, isFp32,
                                                                         isNDFormat>;

    // 定义MMAD类型
    using DispatchPolicy = Blaze::Gemm::MatmulMultiBlockBasic<
        FULL_LOAD_MODE, FUSED_OP_TYPE, Blaze::Gemm::KernelMmadMultiBlockBasic, NON_CONTIGIOUS_TYPE>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, AType, LayoutA, BType, LayoutB, OutType, LayoutC,
                                                    BiasType, LayoutBias>;

    // 定义BlockEpilogue类型
    using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueEmpty;

    // 定义Kernel类型
    using MatmulKernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    auto strideA = [&]() __aicore__ {
        if constexpr (isSlice) {
            // 与原 3D slice 路径一致：段内行步长固定为 K。
            return Blaze::make_stride(
                Blaze::make_stride(static_cast<int64_t>(tilingData.k), static_cast<int64_t>(tilingData.srcNdStride)),
                Blaze::_1{}, static_cast<int64_t>(tilingData.m) * tilingData.k);
        } else if constexpr (AscendC::Std::is_same_v<LayoutA, asc::te::nd_ext_layout_ptn>) {
            int64_t rowStride = tilingData.rowStride == 0 ? tilingData.k : tilingData.rowStride;
            return Blaze::make_stride(rowStride, Blaze::_1{}, static_cast<int64_t>(tilingData.m) * rowStride);
        } else {
            return AscendC::Std::ignore_t{};
        }
    }();
    using Params = typename MatmulKernel::template Params<decltype(strideA)>;
    Params params = {
        problemShape, // shape
        {aGM, bGM, cGM, biasGM, nullptr, nullptr, tilingData.mL1, tilingData.nL1, tilingData.kL1, tilingData.baseM,
         tilingData.baseN, tilingData.baseK, tilingData.l1BufferNum, tilingData.l0cDB, nullptr, tilingData.rowStride},
        {}, // epilogue args
        {tilingData.mL1, tilingData.nL1, tilingData.kL1, tilingData.baseM, tilingData.baseN, tilingData.baseK,
         tilingData.mTailCnt, tilingData.nTailCnt, tilingData.mBaseTailSplitCnt, tilingData.nBaseTailSplitCnt,
         tilingData.mTailMain, tilingData.nTailMain, tilingData.mmadParam,
         static_cast<uint32_t>(tilingData.l2CacheDisable), tilingData.sliceM, tilingData.srcNdStride,
         tilingData.innerBatch, tilingData.aswWindowLen}, // scheduler params
        strideA};
    MatmulKernel mm;
    mm(params);
}
} // namespace MatmulV3Advanced
