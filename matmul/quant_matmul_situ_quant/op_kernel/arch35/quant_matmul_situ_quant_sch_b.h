/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for the root of the software repository.
 * This program is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file quant_matmul_situ_quant_sch_b.h
 * \brief QuantMatmulSituQuant kernel wrapper —— **方案 B（两次半宽 MMAD 直落 concat 帧）**。
 *
 * 与方案 C（`quant_matmul_situ_quant.h`，`kernel_qbmm_situ_mx_quant_c.h`）的唯一差别是
 * `BlockMmad` 的 `ScheduleType`：
 *
 *   方案 C：`KernelMmadWithScaleMxSituQuantC` —— block_mmad 内 `ConcatN` 把左右两片 GM 半带
 *           拼成一条全宽 L1/L0B，再做 **一次全宽 MMAD** 直落 `[gate|up]` 帧。
 *   方案 B：`KernelMmadWithScaleMxSituQuant`   —— block_mmad 走 **普通单带** 路径，由 kernel 内核
 *           自己做 **两次半宽 MMAD**（gate 取 nPos、up 取 nPos+halfN），各写 concat 帧的一个半列。
 *
 * ## 1. host 契约：与方案 C 逐字相同（无需改 tiling）
 *
 *   - `ProblemShape.N` = **全宽** `2·halfN`（x2 融合权重宽度）；B 内核内部 `halfN = n >> 1`。
 *   - `qbmmParams.baseN` / `schParams` 全部为**半宽**口径（调度块 = 单半输出块宽）。
 *   - `epilogueParams` = Situ 四元组（`beta/invBeta/linearBeta/invLinearBeta/activateLeft`）+ 量化三元组
 *     （`quantAlg/fp4RoundMode/dtypeMax`）；epilogue 实现在 B/C 之间**共用同一类型**
 *     （`block_epilogue_situ_mx_quant.h`），该类型已扩展量化参数以支持 fp4 输出。
 *   - `Params` 六个聚合字段的**顺序与类型也完全一致**：
 *     `problemShape, mmadParams, epilogueParams, l1Params, schParams, qbmmParams`。
 *   - 容量约束同源：两者都用 `BlockEpilogueSituMxQuant::GetConcatL0c2UbTensor(baseM, baseN)`，
 *     故 `baseM · 2·baseN ≤ MAX_SINGLE_MN`（= `SITU_MAX_SINGLE_MN`）对 B 同样成立。
 *
 * 因此两个方案可以在**同一套 tiling 数据**下直接对拍/测性能，只需切换 kernel 的 ScheduleType。
 *
 * ## 2. 两种方案的取舍（供选型参考）
 *
 * | 维度 | 方案 B（两次半宽 MMAD） | 方案 C（拼带一次全宽 MMAD） |
 * |---|---|---|
 * | GM→L1 搬入 | 两次单带 `CopyBToL1`（gate / up 各一次） | 一次 `CopyConcatGM2L1` 拼全宽带 |
 * | MMAD 次数 | 2 次半宽 | 1 次全宽 |
 * | A 侧复用 | 两次 mmad 共用同一份 A（L0A 命中） | 一次 |
 * | N 分块自由度 | `baseN ≤ halfN` 任意 | 任意（与 B 同级） |
 * | 代码改动面 | block_mmad **零改动**（走既有单带路径） | block_mmad 需 `ConcatN` 分支 |
 * | 适用倾向 | 结构最简、便于先跑通与定位问题 | 搬入与 MMAD 次数更省，偏性能 |
 *
 * 选型建议：先用方案 B 打通并对拍（不依赖 concat 新路径），再切方案 C 做性能对比。
 *
 * ## 3. 作用域约定
 *
 * 与方案 C wrapper（`quant_matmul_situ_quant.h` 的 `QuantMatmulSituQuantKernel`）一样放在
 * **全局作用域**，函数名加 `SchB` 后缀区分；两者的 tiling 数据类型都是 `QMSQ::` 命名空间下的
 * `QuantMatmulSituQuantTilingData`。
 *
 * ## 4. 算子侧职责
 *
 * 与方案 C 一致：只解析 tiling、直传 GM 地址、构造 Params 后调用 Tensor 仓 kernel；
 * B/scaleB/bias 的两片切分、concat 帧成型、Situ 激活 + OCP MX 量化全在 Tensor 仓内完成。
 * ND 与 weight-NZ（`nz_layout_ptn` / `nd_ext_layout_ptn`）两种 bLayout 均已支持。
 */

#pragma once
#include "blaze/gemm/block/block_scheduler_qbmm.h"
#include "blaze/epilogue/block/block_epilogue_situ_mx_quant.h"
#include "blaze/gemm/block/block_mmad_qbmm_mx.h"
#include "blaze/gemm/kernel/kernel_qbmm_situ_mx_quant.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#include "quant_matmul_situ_quant_tiling_data.h"
#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif

/*!
 * \brief 方案 B 入口：AIC 两次半宽 MMAD → AIV 一次 Situ 激活 + OCP MX 量化。
 *
 * \tparam[in] A_TYPE       x1 元素类型（fp8_e4m3fn_t / fp8_e5m2_t）
 * \param[in] B_TYPE       x2 元素类型（本算子 def 只允许 fp8_e4m3fn_t）
 * \param[in] C_TYPE       y 元素类型（fp8_e4m3fn_t / fp8_e5m2_t）
 * \param[in] aLayout      x1 的 GM layout（nd_ext / dn_ext）
 * \param[in] bLayout      x2 的 GM layout（nd_ext / dn_ext / nz / zn）
 * \param[in] cLayout      y 的 GM layout（nd_ext）
 * \param[in] FULL_LOAD_MODE  0 = A 侧不满载分块，1 = A 侧满载分块
 * \param[in] HAS_LINEAR_BETA  epilogue 是否编译 up 支路线性 tanh（见下方分派说明）
 * \param[in] tilingData   QMSQ::QuantMatmulSituQuantTilingData 指针
 *
 * ## linear_beta 的编译期分派（与方案 C 完全一致）
 *
 * epilogue 的 up 支路线性 tanh 由模板参数 HasLinearBeta_ 控制（不是运行时开关），
 * 因此本 wrapper 也把它提升为模板参数 HAS_LINEAR_BETA，并在入口按
 * `tilingData->linearBeta > 0` 运行时二选一地实例化：
 *   - linearBeta <= 0：HasLinearBeta_=false，up 保持恒等（默认路径）；
 *   - linearBeta >  0：HasLinearBeta_=true ，up = linearBeta * tanh(up/linearBeta)。
 */
template <class A_TYPE, class B_TYPE, class C_TYPE, class aLayout, class bLayout, class cLayout,
          uint64_t FULL_LOAD_MODE = 0, bool HAS_LINEAR_BETA = false>
__aicore__ inline void QuantMatmulSituQuantKernelSchBImpl(GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR x1_scale,
                                                          GM_ADDR x2_scale, GM_ADDR y, GM_ADDR y_scale,
                                                          GM_ADDR workspace, const void* tilingData)
{
    using AType = A_TYPE;
    using BType = B_TYPE;
    using BiasType = float;
    using OutType = C_TYPE;
    using MatmulOutType = float; // MMAD 的 L0C 累加器
    const uint64_t L0C2UBMode = 1;

    // BlockEpilogue：Situ 激活 + OCP MX 量化，消费 concat [gate|up] 帧，输出单半
    // （与方案 C 共用同一 epilogue 类型，量化参数 quantAlg/fp4RoundMode/dtypeMax 已透传；
    //  HAS_LINEAR_BETA 决定是否编译 up 支路线性 tanh）
    using BlockEpilogue =
        Blaze::Epilogue::Block::BlockEpilogueSituMxQuant<OutType, MatmulOutType, fp8_e8m0_t, HAS_LINEAR_BETA>;
    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;

    // 调度器：与方案 C 同一个调度器；kernel 内部以半宽 ProblemShape 迭代，baseN 语义 = 输出块宽
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerQuantBatchMatmulV3<ProblemShape, FULL_LOAD_MODE, aLayout,
                                                                                 bLayout, AType>;

    // ★★★ 方案 B 的唯一差异点：ScheduleType = KernelMmadWithScaleMxSituQuant（普通单带路径）★★★
    // 换成 KernelMmadWithScaleMxSituQuantC 且末位 ConcatN_=true 即为方案 C
    // （block_mmad 走 ConcatN 拼带分支，一次全宽 MMAD）
    using DispatchPolicy = Blaze::Gemm::MatmulWithScaleMx<FULL_LOAD_MODE, false,
                                                          Blaze::Gemm::KernelMmadWithScaleMxSituQuant, L0C2UBMode>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, AType, aLayout, BType, bLayout, MatmulOutType,
                                                    cLayout, BiasType, cLayout>;

    // 方案 B 内核的 GemmUniversal 特化（由 ScheduleType = KernelMmadWithScaleMxSituQuant 经 enable_if 选中）
    using MatmulKernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using Params = typename MatmulKernel::Params;
    using QBMMTiling = typename MatmulKernel::QBMMTiling;

    const QMSQ::QuantMatmulSituQuantTilingData* situTilingData =
        static_cast<const QMSQ::QuantMatmulSituQuantTilingData*>(tilingData);
    DequantBmm::BasicAPICubeTiling matmulTiling = situTilingData->mmTilingData.matmulTiling;
    DequantBmm::SlidingWindowParams slidingWindowParams = situTilingData->mmTilingData.adaptiveSlidingWin;

    // 全宽优先用 tiling 显式下发的 fullWidthN，缺失时按 concat 因子从 matmulTiling.n（半宽）兜底
    // （方案 B 内核内部同样按 halfN = N >> 1 取右半偏移，故这里必须给全宽）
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
        // ① 全宽 ProblemShape：B/scaleB/bias 的 GM 布局与 batch 步长按全宽推导
        //    （方案 B 内部 halfN = N >> 1，据此切 gate(nPos) / up(nPos+halfN) 两片）
        {matmulTiling.m, fullN, matmulTiling.k, dataParams.batchC},
        // ② MMAD 侧：gm 地址 + bias/scale 语义位
        {x1, x2, y, bias, x1_scale, x2_scale},
        // ③ Epilogue 侧：输出地址 + Situ 四元组 + 量化三元组（与方案 C 逐字相同，顺序固定）
        //    量化三元组严格对位 BlockEpilogueSituMxQuant::Params 中 activateLeft 之后的字段：
        //      QuantAlg quantAlg / ROUND_MODE_FP4 fp4RoundMode / float dtypeMax
        {y, y_scale, situTilingData->beta, situTilingData->invBeta, situTilingData->linearBeta,
         situTilingData->invLinearBeta, situTilingData->activateLeft,
         static_cast<Blaze::Epilogue::Block::QuantAlg>(situTilingData->scaleAlg),
         static_cast<Blaze::Epilogue::Block::ROUND_MODE_FP4>(situTilingData->roundMode),
         situTilingData->dstTypeMax},
        // ④ L1 参数：kL1 / scaleKL1 / L1 buffer 数
        {matmulTiling.kBL1, matmulTiling.scaleKL1, matmulTiling.nBufferNum},
        // ⑤ 滑动窗口分核：baseN 及 tail 系全部半宽
        {matmulTiling.baseM, matmulTiling.baseN, slidingWindowParams.mTailTile, slidingWindowParams.nTailTile,
         slidingWindowParams.mBaseTailSplitCnt, slidingWindowParams.nBaseTailSplitCnt, slidingWindowParams.mTailMain,
         slidingWindowParams.nTailMain},
        // ⑥ QBMM 调度：baseN 为半宽调度块（方案 B 的两次半宽 mmad 各取一个 baseN）
        qbmmParams};

    MatmulKernel op;
    op(params);
}

// 入口：按 tiling 下发的 linearBeta 是否为正，运行时二选一地实例化 epilogue（与方案 C 同一策略）。
template <class A_TYPE, class B_TYPE, class C_TYPE, class aLayout, class bLayout, class cLayout,
          uint64_t FULL_LOAD_MODE = 0>
__aicore__ inline void QuantMatmulSituQuantKernelSchB(GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR x1_scale,
                                                      GM_ADDR x2_scale, GM_ADDR y, GM_ADDR y_scale, GM_ADDR workspace,
                                                      const void* tilingData)
{
    const QMSQ::QuantMatmulSituQuantTilingData* situTilingData =
        static_cast<const QMSQ::QuantMatmulSituQuantTilingData*>(tilingData);
    if (situTilingData->linearBeta > 0.0f) {
        QuantMatmulSituQuantKernelSchBImpl<A_TYPE, B_TYPE, C_TYPE, aLayout, bLayout, cLayout, FULL_LOAD_MODE, true>(
            x1, x2, bias, x1_scale, x2_scale, y, y_scale, workspace, tilingData);
    } else {
        QuantMatmulSituQuantKernelSchBImpl<A_TYPE, B_TYPE, C_TYPE, aLayout, bLayout, cLayout, FULL_LOAD_MODE, false>(
            x1, x2, bias, x1_scale, x2_scale, y, y_scale, workspace, tilingData);
    }
}
