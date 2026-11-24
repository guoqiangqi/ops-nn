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
 * \file hadamard_dynamic_quant_v3_basic_cmct.h
 * \brief
 */

#ifndef HADAMARD_DYNAMIC_QUANT_V3_BASIC_CMCT_H
#define HADAMARD_DYNAMIC_QUANT_V3_BASIC_CMCT_H

#include "cmct/utils/layout_utils.h"
#include "cmct/epilogue/fusion/default_fusion_op.h"
#include "block_scheduler_hadamard_dynamic_quant_v3.h"
#include "block_mmad_hadamard_dynamic_quant_v3.h"
#include "block_epilogue_hadamard_dynamic_quant_v3.h"
#include "kernel_hadamard_dynamic_quant_v3.h"
#include "hadamard_dynamic_quant_v3_tiling_data.h"

namespace HadamardDynamicQuantV3NS {
using namespace Cmct;
using namespace Cmct::Gemm;

template <class X_TYPE>
struct HadamardDynamicQuantV3MmadParams {
    GM_ADDR aGmAddr{nullptr};
    GM_ADDR bGmAddr{nullptr};
    GM_ADDR cGmAddr{nullptr};
};

template <class X_TYPE, class Y_TYPE, class SCALE_TYPE, class LAYOUT_B, int32_t NGROUP>
struct HadamardDynamicQuantV3KernelConfig {
    using AType = X_TYPE;
    using BType = X_TYPE;
    using CType = bfloat16_t;
    using BiasType = X_TYPE;
    using L1TileShape = AscendC::Shape<_0, _0, _0>;
    using L0TileShape = AscendC::Shape<_0, _0, _0>;
    static constexpr CubeFormat formatB = TagToFormat<LAYOUT_B>::format;
    static constexpr bool transB = TagToTrans<LAYOUT_B>::value;
    using AMatmulType = AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, AType, false>;
    using BMatmulType = AscendC::MatmulType<AscendC::TPosition::GM, formatB, BType, transB>;
    using CMatmulType = AscendC::MatmulType<AscendC::TPosition::VECIN, CubeFormat::ND, CType>;
    using BiasMatmulType = AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, BiasType>;
    using Params = HadamardDynamicQuantV3MmadParams<X_TYPE>;
    using BlockMmadOp = Block::BlockMmadHadamardDynamicQuantV3<AMatmulType, BMatmulType, CMatmulType, BiasMatmulType>;
    using BlockEpilogueOp = Block::BlockEpilogueHadamardDynamicQuantV3<CType, Y_TYPE, SCALE_TYPE,
                                                                       Block::DefaultFusion<Y_TYPE, CType>, NGROUP>;
    using KernelOp = Kernel::KernelHadamardDynamicQuantV3<MatmulShape, HadamardDynamicQuantV3KernelConfig,
                                                          BlockEpilogueOp, BuiltInRotateQuantScheduler>;
};

template <class X_TYPE, class Y_TYPE, class SCALE_TYPE, class LAYOUT_B, int32_t NGROUP>
__aicore__ inline void HadamardDynamicQuantV3CmctKernelImpl(
    GM_ADDR xGM, GM_ADDR signHGM, GM_ADDR yGM, GM_ADDR scaleGM, GM_ADDR workspaceGM,
    const HadamardDynamicQuantV3Opt::HadamardDynamicQuantV3TilingData& tilingData)
{
    using Config = HadamardDynamicQuantV3KernelConfig<X_TYPE, Y_TYPE, SCALE_TYPE, LAYOUT_B, NGROUP>;
    using KernelOp = typename Config::KernelOp;
    using Params = typename KernelOp::Params;
    Params params = {
        {tilingData.M, tilingData.N, tilingData.K, tilingData.B}, {xGM, signHGM, nullptr}, {yGM, scaleGM}, {&tilingData}};
    KernelOp mm;
    mm(params);
}

template <class X_TYPE, class Y_TYPE, class SCALE_TYPE, class LAYOUT_B>
__aicore__ inline void HadamardDynamicQuantV3CmctKernel(
    GM_ADDR xGM, GM_ADDR signHGM, GM_ADDR yGM, GM_ADDR scaleGM, GM_ADDR workspaceGM,
    const HadamardDynamicQuantV3Opt::HadamardDynamicQuantV3TilingData& tilingData)
{
    if (tilingData.nGroup >= 4U) {
        HadamardDynamicQuantV3CmctKernelImpl<X_TYPE, Y_TYPE, SCALE_TYPE, LAYOUT_B, 4>(xGM, signHGM, yGM, scaleGM,
                                                                                      workspaceGM, tilingData);
    } else if (tilingData.nGroup == 2U) {
        HadamardDynamicQuantV3CmctKernelImpl<X_TYPE, Y_TYPE, SCALE_TYPE, LAYOUT_B, 2>(xGM, signHGM, yGM, scaleGM,
                                                                                      workspaceGM, tilingData);
    } else {
        HadamardDynamicQuantV3CmctKernelImpl<X_TYPE, Y_TYPE, SCALE_TYPE, LAYOUT_B, 1>(xGM, signHGM, yGM, scaleGM,
                                                                                      workspaceGM, tilingData);
    }
}
} // namespace HadamardDynamicQuantV3NS
#endif // HADAMARD_DYNAMIC_QUANT_V3_BASIC_CMCT_H
