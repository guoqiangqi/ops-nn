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
 * \file quant_matmul_situ_quant.h
 * \brief QuantMatmulSituQuant kernel wrapper（Tensor 仓方案 C：拼带一次全宽 MMAD）。
 *
 * host 契约（全部由 tiling 计算，kernel 侧零校验、零拦截）：
 *   - ProblemShape.N = 2 * halfN（x2 融合权重全宽），M/K/batch 取自 tiling；
 *   - schParams.baseN / tail 系参数均为**半宽**口径，与 kernel 内部
 *     BlockScheduler{ProblemShape{m, halfN, k, b}}、BlockEpilogue 单半输出一致；
 *   - qbmmParams.baseN 为半宽调度块，kernel 内部按 l0BlockShape.N = 2*baseN 布局全宽 L0C；
 *   - concat 帧约束：baseM * 2 * baseN <= MAX_SINGLE_MN（epilogue 静态 UB 布局）。
 *
 * 算子侧只做三件事：解析 tiling、直传 GM 地址、构造 Params 后调用 Tensor 仓 kernel；
 * B/scaleB/bias 的两片切分、全宽 L1 拼带、一次全宽 MMAD、L0C2UB 连续写满 [gate|up] 帧、
 * Situ 激活 + OCP MX 量化全部在 Tensor 仓内完成。ND 与 weightNZ 两种 bLayout 均已支持。
 *
 * ## linear_beta 的编译期分派
 *
 * epilogue 的 up 支路线性 tanh 由**模板参数** HasLinearBeta_ 控制（不是运行时开关），
 * 因此本 wrapper 也把它提升为模板参数 HAS_LINEAR_BETA，并在入口按
 * `tilingData->linearBeta > 0` 运行时二选一地实例化：
 *   - linearBeta <= 0：HasLinearBeta_=false，epilogue 编译时裁掉 up 支路，up 保持恒等（默认路径，代码量/寄存器更省）；
 *   - linearBeta >  0：HasLinearBeta_=true ，epilogue 执行 up = linearBeta * tanh(up/linearBeta)。
 * 代价是同一份 kernel 代码被实例化两份（编译期体积 +~1x epilogue），换取线性支路零运行时开销。
 */
#pragma once
#include "blaze/gemm/block/block_scheduler_qbmm.h"
#include "blaze/epilogue/block/block_epilogue_situ_mx_quant.h"
#include "blaze/gemm/block/block_mmad_qbmm_mx.h"
#include "blaze/gemm/kernel/kernel_qbmm_situ_mx_quant_c.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#include "quant_matmul_situ_quant_tiling_data.h"
#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif

template <class A_TYPE, class B_TYPE, class C_TYPE, class aLayout, class bLayout, class cLayout,
          uint64_t FULL_LOAD_MODE = 0, bool HAS_LINEAR_BETA = false>
__aicore__ inline void QuantMatmulSituQuantKernelImpl(GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR x1_scale,
                                                     GM_ADDR x2_scale, GM_ADDR y, GM_ADDR y_scale, GM_ADDR workspace,
                                                     const void* tilingData)
{
    using AType = A_TYPE;
    using BType = B_TYPE;
    using BiasType = float;
    using OutType = C_TYPE;
    using MatmulOutType = float; // MMAD 的 L0C 累加器
    const uint64_t L0C2UBMode = 1;

    // BlockEpilogue：Situ 激活 + OCP MX 量化，消费 concat [gate|up] 帧，输出单半
    // HAS_LINEAR_BETA=false 时 epilogue 编译期裁掉 up 支路（up 恒等）；true 时启用 up = lb*tanh(up/lb)
    using BlockEpilogue =
        Blaze::Epilogue::Block::BlockEpilogueSituMxQuant<OutType, MatmulOutType, fp8_e8m0_t, HAS_LINEAR_BETA>;
    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;

    // 调度器：kernel 内部以半宽 ProblemShape 构造，baseN 语义 = 输出块宽
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerQuantBatchMatmulV3<ProblemShape, FULL_LOAD_MODE, aLayout,
                                                                                 bLayout, AType>;

    // MMAD：方案 C 拼带入口（curN = 2 * 半宽块宽，一次全宽 MMAD）。
    // 末位 ConcatN_=true：启用主线 BlockMmad 的 CONCAT_N 分支（curN = curGmN * 2，n_ = ProblemShape.N
    // 全宽，块内 CopyConcatGM2L1 按全宽距拼接左右半），并让 kernel 侧按 BlockMmad::CONCAT_N 选路。
    // 方案 B/方案 A 走各自 wrapper，保持 ConcatN_=false（前者两次半宽 MMAD，后者单条全宽带加载）。
    using DispatchPolicy =
        Blaze::Gemm::MatmulWithScaleMx<FULL_LOAD_MODE, false, Blaze::Gemm::KernelMmadWithScaleMxSituQuantC, L0C2UBMode,
                                       0, true>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, AType, aLayout, BType, bLayout, MatmulOutType,
                                                    cLayout, BiasType, cLayout>;

    // kernel 仓方案 C 的 GemmUniversal 特化（模板参数由 ScheduleType = KernelMmadWithScaleMxSituQuantC 选中）
    using MatmulKernel =
        Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using Params = typename MatmulKernel::Params;
    using QBMMTiling = typename MatmulKernel::QBMMTiling;

    const QMSQ::QuantMatmulSituQuantTilingData* situTilingData =
        static_cast<const QMSQ::QuantMatmulSituQuantTilingData*>(tilingData);
    DequantBmm::BasicAPICubeTiling matmulTiling = situTilingData->mmTilingData.matmulTiling;
    DequantBmm::SlidingWindowParams slidingWindowParams = situTilingData->mmTilingData.adaptiveSlidingWin;

    // 全宽优先用 tiling 显式下发的 fullWidthN，缺失时按 concat 因子从 matmulTiling.n（半宽）兜底
    // （matmulTiling.n 已被 SwitchToHalfWidthN() 切成半宽，baseN / tail 系参数同为半宽口径）
    const int64_t halfN = static_cast<int64_t>(matmulTiling.n);
    const int64_t fullN = situTilingData->fullWidthN != 0U ? static_cast<int64_t>(situTilingData->fullWidthN) :
                                                              (halfN << 1);

    const DequantBmm::QuantBatchMatmulV3BasicAPIDataParams& dataParams = situTilingData->mmTilingData.params;
    QBMMTiling qbmmParams{dataParams.batchA1, dataParams.batchA2, dataParams.batchA3, dataParams.batchA4,
                          dataParams.batchB1, dataParams.batchB2, dataParams.batchB3, dataParams.batchB4,
                          dataParams.batchC1, dataParams.batchC2, dataParams.batchC3, dataParams.batchC4,
                          dataParams.biasThreeDim, matmulTiling.baseM, matmulTiling.baseN, matmulTiling.baseK,
                          static_cast<uint32_t>(matmulTiling.isBias), static_cast<uint32_t>(matmulTiling.dbL0C)};

    Params params = {
        // concat 全宽 ProblemShape：B/scaleB/bias 的 GM 布局与 batch 步长按全宽推导
        {matmulTiling.m, fullN, matmulTiling.k, dataParams.batchC},
        // MMAD 侧：gm 地址 + bias/scale 语义位
        {x1, x2, y, bias, x1_scale, x2_scale},
        // Epilogue 侧：输出地址 + Situ 四元组 + 量化三元组（Params 字段与 tiling 逐项对应，顺序固定）
        // 量化三元组严格对位 BlockEpilogueSituMxQuant::Params 中 activateLeft 之后的字段：
        //   QuantAlg quantAlg / ROUND_MODE_FP4 fp4RoundMode / float dtypeMax
        {y, y_scale, situTilingData->beta, situTilingData->invBeta, situTilingData->linearBeta,
         situTilingData->invLinearBeta, situTilingData->activateLeft,
         static_cast<Blaze::Epilogue::Block::QuantAlg>(situTilingData->scaleAlg),
         static_cast<Blaze::Epilogue::Block::ROUND_MODE_FP4>(situTilingData->roundMode),
         situTilingData->dstTypeMax},
        // L1 参数：kL1 / scaleKL1 / L1 buffer 数
        {matmulTiling.kBL1, matmulTiling.scaleKL1, matmulTiling.nBufferNum},
        // 滑动窗口分核：baseN 及 tail 系全部半宽
        {matmulTiling.baseM, matmulTiling.baseN, slidingWindowParams.mTailTile, slidingWindowParams.nTailTile,
         slidingWindowParams.mBaseTailSplitCnt, slidingWindowParams.nBaseTailSplitCnt, slidingWindowParams.mTailMain,
         slidingWindowParams.nTailMain},
        qbmmParams};
    MatmulKernel qbmm;
    qbmm(params);
}

// 入口：按 tiling 下发的 linearBeta 是否为正，运行时二选一地实例化 epilogue。
// 判定放在 wrapper 而非 kernel 仓，是因为 up 支路的存在与否是 epilogue 的编译期模板参数。
template <class A_TYPE, class B_TYPE, class C_TYPE, class aLayout, class bLayout, class cLayout,
          uint64_t FULL_LOAD_MODE = 0>
__aicore__ inline void QuantMatmulSituQuantKernel(GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR x1_scale,
                                                 GM_ADDR x2_scale, GM_ADDR y, GM_ADDR y_scale, GM_ADDR workspace,
                                                 const void* tilingData)
{
    const QMSQ::QuantMatmulSituQuantTilingData* situTilingData =
        static_cast<const QMSQ::QuantMatmulSituQuantTilingData*>(tilingData);
    if (situTilingData->linearBeta > 0.0f) {
        QuantMatmulSituQuantKernelImpl<A_TYPE, B_TYPE, C_TYPE, aLayout, bLayout, cLayout, FULL_LOAD_MODE, true>(
            x1, x2, bias, x1_scale, x2_scale, y, y_scale, workspace, tilingData);
    } else {
        QuantMatmulSituQuantKernelImpl<A_TYPE, B_TYPE, C_TYPE, aLayout, bLayout, cLayout, FULL_LOAD_MODE, false>(
            x1, x2, bias, x1_scale, x2_scale, y, y_scale, workspace, tilingData);
    }
}
