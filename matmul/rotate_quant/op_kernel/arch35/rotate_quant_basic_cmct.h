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
 * \file rotate_quant_basic_cmct.h
 * \brief
 */

#ifndef ROTATE_QUANT_BASIC_CMCT_H
#define ROTATE_QUANT_BASIC_CMCT_H

#include "cmct/block/block_scheduler_policy.h"
#include "cmct/block/block_scheduler_utils.h"
#include "cmct/kernel/kernel_rotate_quant.h"
#include "cmct/epilogue/block_epilogue_rotate_quant.h"
#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 9201) || (__NPU_ARCH__ == 9202))
#include "cmct/epilogue/block_epilogue_rotate_quant_hif4.h"
#endif
#include "block_scheduler_rotate_quant.h"
#include "rotate_quant_tiling_data.h"
// v121(9201/9202) 引入 archTag/capTag 模板参数声明(asc_opc 检测到 TPL 声明后按模板方式生成 kernel wrapper,
// 与 rotate_quant_apt.cpp 的模板入口匹配);
// 3510 不引入, 保持主线 kernel(arch35/rotate_quant.cpp)的 extern "C" 非模板调用方式, 避免wrapper生成
// rotate_quant<TEMPLATE_PARAMS>(...)模板调用与非模板入口冲突(ordered comparison between pointer and zero).
#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 9201) || (__NPU_ARCH__ == 9202))
#include "rotate_quant_struct.h"
#else
// 取值与 rotate_quant_struct.h 中 TPL_ARCH_3510/TPL_CAP_MXFP 定义保持一致
constexpr uint64_t TPL_ARCH_3510 = 0;
constexpr uint64_t TPL_CAP_MXFP = 0;
#endif

namespace RotateQuantNS {
using namespace Cmct;
using namespace Cmct::Gemm;

// EpilogueSelector: selects hif4 epilogue when CAP_TAG == TPL_CAP_HIF4 (only available on 9201),
// mxfp epilogue otherwise. Primary template selects mxfp; partial specialization for HIF4 is
// guarded by __NPU_ARCH__ == 9201 so that 3510 compilation never references the hif4 epilogue.
template <uint64_t CAP_TAG, class CType, class OutType, class ScaleType, class FusionOp>
struct EpilogueSelector {
    using type = Block::BlockEpilogueRotateQuant<CType, OutType, ScaleType, FusionOp>;
};
#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 9201) || (__NPU_ARCH__ == 9202))
template <class CType, class OutType, class ScaleType, class FusionOp>
struct EpilogueSelector<TPL_CAP_HIF4, CType, OutType, ScaleType, FusionOp> {
    using type = Block::BlockEpilogueRotateQuantHif4<CType, OutType, ScaleType, FusionOp>;
};
#endif

// 模板参数带默认值以兼容主线统一入口kernel(arch35/rotate_quant.cpp)的4参数调用:
// 默认 TPL_ARCH_3510/TPL_CAP_MXFP 与主线原 BlockEpilogueRotateQuant 行为一致;
// v121 apt kernel(rotate_quant_apt.cpp)显式传入 archTag/capTag 实现平台/能力分发.
template <class X_TYPE, class Y_TYPE, class SCALE_TYPE, class C_LAYOUT, uint64_t ARCH_TAG = TPL_ARCH_3510,
          uint64_t CAP_TAG = TPL_CAP_MXFP>
__aicore__ inline void RotateQuantCmctKernel(GM_ADDR xGM, GM_ADDR rotGM, GM_ADDR alphaGM, GM_ADDR yGM, GM_ADDR scaleGM,
                                             GM_ADDR workspaceGM,
                                             const RotateQuantAptOpt::RotateQuantAptTilingData& tilingData)
{
    using L1TileShape = AscendC::Shape<_0, _0, _0>;
    using L0TileShape = AscendC::Shape<_0, _0, _0>;

    using AType = X_TYPE;
    using BType = X_TYPE;
    using CType = bfloat16_t;
    using BiasType = X_TYPE;
    using OutType = Y_TYPE;
    using ScaleType = SCALE_TYPE;

    using LayoutA = C_LAYOUT;
    using LayoutB = C_LAYOUT;
    using LayoutC = C_LAYOUT;

    using BlockScheduler = BuiltInRotateQuantScheduler;

    using DispatchPolicy = MatmulRotateQuant<>;
    using BlockMmad = Block::BlockMmadBuilder<AType, LayoutA, BType, LayoutB, CType, LayoutC, BiasType, LayoutC,
                                              L1TileShape, L0TileShape, BlockScheduler, DispatchPolicy>;

    using FusionOp = Block::DefaultFusion<OutType, CType>;

    using BlockEpilogue = typename EpilogueSelector<CAP_TAG, CType, OutType, ScaleType, FusionOp>::type;

    using ProblemShape = MatmulShape;

    using MatmulKernel = Kernel::KernelRotateQuant<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using Params = typename MatmulKernel::Params;
    Params params = {
        {tilingData.M, tilingData.N, tilingData.K, tilingData.B}, {xGM, rotGM, alphaGM}, {yGM, scaleGM}, {&tilingData}};

    MatmulKernel mm;
    mm(params);
}
} // namespace RotateQuantNS
#endif // ROTATE_QUANT_BASIC_CMCT_H
