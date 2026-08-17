/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file cmct_ref_convertor.h
 * \brief Convert CMCT tiling data into the reference weight-quant kernel's
 *        six-field Params and invoke the Blaze GemmUniversal specialization.
 *
 * The reference kernel (blaze/gemm/kernel/weight_quant_matmul_kernel.h) is the
 * skill-validated V+C prologue+MMAD implementation. This convertor adapts the
 * existing CMCT `WeightQuantBatchMatmulV2ASTilingDataParams` (which drives the
 * legacy ScmcKernel and the hand-written Blaze kernel) into the reference
 * Params:
 *   { problemShape, mmadParams, l1Params, schParams, mmadTiling, prologueParams }
 *
 * Only the INT8 weight path is routed here. INT8 with non-16-aligned K/N
 * (fractal-axis rejection domain per skill contract) and all non-INT8 weights
 * (hifloat8/fp8/int4) are handled by the caller through fallback paths.
 */
#ifndef CMCT_REF_CONVERTOR_H
#define CMCT_REF_CONVERTOR_H

#include "kernel_basic_intf.h"
#include "kernel_operator.h"
#include "kernel_operator_intf.h"
#include "blaze/gemm/kernel/weight_quant_matmul_kernel.h"
#include "blaze/gemm/block/weight_quant_matmul_block_mmad.h"
#include "blaze/gemm/block/block_scheduler_matmul_swat_with_tail_split.h"
#include "blaze/gemm/policy/dispatch_policy.h"

namespace WeightQuantBatchMatmulV2 {

namespace RefConvertor {

// Fractal-axis alignment bounds (skill weight-quant-tiling-contract §4).
static constexpr uint64_t BLOCK_CUBE = 16UL;

// Reference-tiling size bounds (weight_quant_tiling.h in the ref project).
static constexpr uint64_t BASIC_BLOCK_SIZE_16 = 16UL;
static constexpr uint64_t BASIC_BLOCK_SIZE_128 = 128UL;
static constexpr uint64_t DB_SIZE = 2UL;

// Device memory facts (Ascend 950 / DAV_3510); the ref tiling host used the
// same values via platform API. Bounds are compile-time only; the actual
// tiling fields come from CMCT tiling and these constants only size the
// nUbSize/kUbSize derivation guard.
static constexpr uint64_t L1_TOTAL_SIZE = 512UL * 1024UL;
static constexpr uint64_t UB_TOTAL_SIZE = 192UL * 1024UL;

template <typename T>
constexpr uint64_t ElemBytes()
{
    return sizeof(T);
}

// nUbSize / kUbSize derivation from CMCT tiling, mirroring the reference
// CalL1AndUbTiling() decisions (weight_quant_tiling.h) using only inputs that
// are present in CMCT tiling (baseM/baseN/baseK, stepKb, kSize, hasBias).
// transB=false: nUbSize = Align(baseN, 128); transB=true: nUbSize =
//   baseN - (baseN/32)*16 (N split across 2 AIVs).
// kL1 = stepKb * baseK (CMCT's KB-L1 chunk). kUbSize:
//   transB=true  -> Align(kL1, 128)
//   transB=false -> CeilDiv(kL1, 32) * 16
struct TilingDeriver {
    __aicore__ inline static uint64_t NUbSize(uint64_t baseN, bool transB)
    {
        if (transB) {
            return baseN - (baseN / 32UL) * BASIC_BLOCK_SIZE_16;
        }
        return (baseN + BASIC_BLOCK_SIZE_128 - 1UL) / BASIC_BLOCK_SIZE_128 * BASIC_BLOCK_SIZE_128;
    }

    __aicore__ inline static uint64_t KUbSize(uint64_t kL1, bool transB)
    {
        if (transB) {
            return (kL1 + BASIC_BLOCK_SIZE_128 - 1UL) / BASIC_BLOCK_SIZE_128 * BASIC_BLOCK_SIZE_128;
        }
        return (kL1 + 32UL - 1UL) / 32UL * BASIC_BLOCK_SIZE_16;
    }
};

// Fractal-axis alignment guard. transB=false -> K%16==0; transB=true -> N%16==0.
__aicore__ inline bool AlignAvailable(uint64_t m, uint64_t n, uint64_t k, bool transB)
{
    if (transB) {
        return (n % BLOCK_CUBE) == 0UL;
    }
    return (k % BLOCK_CUBE) == 0UL;
}

// The reference kernel expects B as DNExt (transB=true) or NDExt (transB=false)
// with an INT8 element type, and the A side as NDExt. The block mmad reads the
// dequantized B (half/bf16) from L1.
template <typename XType, typename WeightType, typename YType, bool TransB>
using RefLayoutB = AscendC::Std::conditional_t<TransB, AscendC::Te::DNExtLayoutPtn, AscendC::Te::NDExtLayoutPtn>;

template <typename XType, typename WeightType, typename YType, bool TransB>
struct RefKernelTypes {
    using AType = XType;
    using BType = WeightType;
    using CType = YType;
    using DequantBType = XType; // reference block: DequantBType == AType

    using LayoutA = AscendC::Te::NDExtLayoutPtn;
    using LayoutB = AscendC::Std::conditional_t<TransB, AscendC::Te::DNExtLayoutPtn, AscendC::Te::NDExtLayoutPtn>;
    using LayoutC = AscendC::Te::NDExtLayoutPtn;
    using LayoutBias = AscendC::Te::NDExtLayoutPtn;

    using ProblemShape = AscendC::Te::Shape<int64_t, int64_t, int64_t>;

    using DispatchPolicy = Blaze::Gemm::WeightQuantMatmulPolicy<0UL>;

    using BlockMmad = Blaze::Gemm::Block::BlockMmad<
        DispatchPolicy, AType, LayoutA, BType, LayoutB, CType, LayoutC, DequantBType, LayoutBias>;

    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerMatmulSwatWithTailSplit<ProblemShape>;

    using KernelImpl = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, void, BlockScheduler>;
};

template <typename XType, typename WeightType, typename YType, bool TransB,
          bool HasAntiquantOffset, bool IsBiasFp32>
__aicore__ inline void InvokeRefKernel(GM_ADDR x, GM_ADDR weight, GM_ADDR antiquantScale, GM_ADDR antiquantOffset,
                                       GM_ADDR bias, GM_ADDR y, GM_ADDR workspace,
                                       wqbmmv2_tiling::WeightQuantBatchMatmulV2ASTilingDataParams& tilingDataIn)
{
    using Types = RefKernelTypes<XType, WeightType, YType, TransB>;
    using KernelImpl = typename Types::KernelImpl;
    using Params = typename KernelImpl::Params;
    using BlockMmadParams = typename Types::BlockMmad::Params;
    using L1Params = typename Types::BlockMmad::L1Params;
    using BlockSchedulerParams = typename Types::BlockScheduler::Params;
    using MatmulTiling = typename KernelImpl::MatmulTiling;
    using PrologueParams = typename KernelImpl::PrologueParams;

    const bool hasBias = (tilingDataIn.hasBias != 0);
    const bool hasOffset = HasAntiquantOffset;

    const uint64_t mSize = tilingDataIn.mSize;
    const uint64_t nSize = tilingDataIn.nSize;
    const uint64_t kSize = tilingDataIn.kSize;
    const uint64_t baseM = static_cast<uint64_t>(tilingDataIn.matmulTiling.baseM);
    const uint64_t baseN = static_cast<uint64_t>(tilingDataIn.matmulTiling.baseN);
    const uint64_t baseK = static_cast<uint64_t>(tilingDataIn.matmulTiling.baseK);
    const uint64_t stepKb = static_cast<uint64_t>(tilingDataIn.matmulTiling.stepKb > 0 ?
                                                       tilingDataIn.matmulTiling.stepKb :
                                                       tilingDataIn.matmulTiling.stepKa);
    const uint64_t kL1 = stepKb * baseK;
    const uint64_t nUbSize = TilingDeriver::NUbSize(baseN, TransB);
    const uint64_t kUbSize = TilingDeriver::KUbSize(kL1, TransB);
    const uint8_t dbL0C = static_cast<uint8_t>(tilingDataIn.matmulTiling.dbL0C > 1 ? 2 : 1);

    if (AscendC::GetBlockIdx() == 0) {
        printf("[REF-CONV] m=%lu n=%lu k=%lu baseM=%lu baseN=%lu baseK=%lu stepKb=%lu stepKa=%lu "
               "kL1=%lu nUb=%lu kUb=%lu dbL0C=%u transB=%d\n",
               mSize, nSize, kSize, baseM, baseN, baseK,
               static_cast<uint64_t>(tilingDataIn.matmulTiling.stepKb),
               static_cast<uint64_t>(tilingDataIn.matmulTiling.stepKa), kL1, nUbSize, kUbSize,
               static_cast<unsigned>(dbL0C), static_cast<int>(TransB));
    }

    typename Types::ProblemShape problemShape{
        static_cast<int64_t>(mSize), static_cast<int64_t>(nSize), static_cast<int64_t>(kSize)};

    BlockMmadParams mmadParams{x, hasBias ? bias : nullptr, y};

    L1Params l1Params{kL1};

    BlockSchedulerParams schParams{
        static_cast<int32_t>(baseM), static_cast<int32_t>(baseN), static_cast<int32_t>(baseK)};

    MatmulTiling mmadTiling{
        static_cast<uint32_t>(baseM), static_cast<uint32_t>(baseN), static_cast<uint32_t>(baseK), dbL0C};

    PrologueParams prologueParams{
        weight, antiquantScale, hasOffset ? antiquantOffset : nullptr,
        static_cast<uint32_t>(nUbSize), static_cast<uint32_t>(kUbSize),
        static_cast<uint8_t>(hasOffset ? 1 : 0)};

    Params params{problemShape, mmadParams, l1Params, schParams, mmadTiling, prologueParams};

    KernelImpl kernel;
    kernel(params);
}

} // namespace RefConvertor

} // namespace WeightQuantBatchMatmulV2

#endif // CMCT_REF_CONVERTOR_H