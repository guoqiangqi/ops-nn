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
 * \file mat_mul_pingpong_basic_tensor.h
 * \brief
 */
#ifndef MAT_MUL_PINGPONG_BASIC_TENSOR_H
#define MAT_MUL_PINGPONG_BASIC_TENSOR_H

#include "cmct_tensor/block/block_scheduler_policy.h"
#include "cmct_tensor/block/block_scheduler_utils.h"
#include "cmct_tensor/kernel/kernel_matmul_basic.h"
#include "cmct_tensor/block/block_mmad_pingpong_basic.h"
#include "cmct_tensor/block/block_scheduler_aswt.h"
#include "cmct_tensor/policy/dispatch_policy.h"

namespace MatmulV3Advanced {

template <
    class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, bool A_TRANS, bool B_TRANS, bool NDForamt,
    uint64_t FULL_LOAD_MODE = 0, uint64_t FUSED_OP_TYPE = 0>
__aicore__ inline void MatMulBasicKernel(
    GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM, GM_ADDR cGM, GM_ADDR workspaceGM,
    const MatMulV3BasicTilingData& tilingData, int64_t batch = 0)
{
    // 定义L1和L0的TileShape
    constexpr static int32_t C0_SIZE = AscendC::AuxGetC0Size<A_TYPE>();
    // 定义矩阵的类型和布局
    using AType = A_TYPE;
    using BType = B_TYPE;
    using BiasType = BIAS_TYPE;
    using OutType = C_TYPE;

    // ND layout
    using LayoutA = AscendC::Std::conditional_t<
        A_TRANS, AscendC::Te::FrameLayoutFormat<AscendC::Te::DNExtLayoutPtn>,
        AscendC::Te::FrameLayoutFormat<AscendC::Te::NDExtLayoutPtn>>;
    // ND| NZ layout
    using LayoutB = AscendC::Std::conditional_t<
        B_TRANS,
        AscendC::Std::conditional_t<
            NDForamt,
            AscendC::Te::FrameLayoutFormat<AscendC::Te::ZNLayoutPtn, AscendC::Te::LayoutTraitDefault<BType>>,
            AscendC::Te::FrameLayoutFormat<AscendC::Te::DNExtLayoutPtn>>,
        AscendC::Std::conditional_t<
            NDForamt,
            AscendC::Te::FrameLayoutFormat<AscendC::Te::NZLayoutPtn, AscendC::Te::LayoutTraitDefault<BType>,
            AscendC::Te::FrameLayoutFormat<AscendC::Te::NDExtLayoutPtn>>>;
    using LayoutC = AscendC::Te::FrameLayoutFormat<AscendC::Te::NDExtLayoutPtn>;
    using LayoutBias = AscendC::Te::FrameLayoutFormat<AscendC::Te::NDExtLayoutPtn>;

    // 定义shape的形状，tuple保存 m n k batch
    using ProblemShape = AscendC::Te::Shape<int64_t, int64_t, int64_t, int64_t>;

    // 定义scheduler类型
    using BlockScheduler = Cmct::Tensor::Gemm::Block::BlockSchedulerAswtBuiltIn<ProblemShape, FULL_LOAD_MODE>;

    // 定义MMAD类型
    using DispatchPolicy = Cmct::Tensor::Gemm::MatmulMultiBlockWithTensorApi<FULL_LOAD_MODE, FUSED_OP_TYPE>;
    using BlockMmad = Cmct::Tensor::Gemm::Block::BlockMmadTensor<
        DispatchPolicy, A_TRANS, B_TRANS, NDForamt, AType, LayoutA, BType, LayoutB, OutType, LayoutC, 
        BiasType, LayoutBias>;

    // 定义Fusion类型
    using FusionOp = Cmct::Tensor::Gemm::Block::DefaultFusion<OutType, OutType>;

    // 定义BlockEpilogue类型
    using BlockEpilogue = Cmct::Tensor::Gemm::Block::BlockEpilogueEmpty;

    // 定义Kernel类型
    using MatmulKernel =
        Cmct::Tensor::Gemm::Kernel::KernelMatmulBasic<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using Params = typename MatmulKernel::Params;
    Params params = {
        {tilingData.m, tilingData.n, tilingData.k, batch}, // shape
        {aGM, bGM, cGM, biasGM},                           // gm addr
        {},                                                // epilogue args
        {params.tilingData->mL1,
         params.tilingData->nL1,
         params.tilingData->kL1,
         params.tilingData->baseM,
         params.tilingData->baseN,
         params.tilingData->baseK,
         params.tilingData->mTailCnt,
         params.tilingData->nTailCnt,
         params.tilingData->mBaseTailSplitCnt,
         params.tilingData->nBaseTailSplitCnt,
         params.tilingData->mTailMain,
         params.tilingData->nTailMain,
         params.tilingData->isHf32,
         params.tilingData->l1BufferNum,
         params.tilingData->l0cDB,
         params.tilingData->ubDB,
         params.tilingData->l2CacheDisable,
         params.tilingData->sliceM,
         params.tilingData->srcNdStride,
         params.tilingData->innerBatch}};
    MatmulKernel mm;
    mm(params);
}
} // namespace MatmulV3Advanced
#endif