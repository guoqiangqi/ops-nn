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
 * \file qbmm_x2_pergroup_a8w4.h
 * \brief Operator tiling adapter and CMCT composition for MC62 X2 per-group.
 */
#pragma once
#include "../quant_batch_matmul_v3_tiling_data.h"
#include "qbmm_x2_pergroup_aic.h"
#include "qbmm_x2_pergroup_aiv.h"
#include "cmct/kernel/kernel_qbmm_x2_pergroup.h"

namespace QuantBatchMatmulV3 {

// The common CMCT implementation never includes this operator's tiling headers.
// This is the only conversion from the existing serialized BasicAPI ABI.
__aicore__ inline Cmct::Gemm::QbmmX2PerGroupTiling MakeX2PerGroupCmctTiling(
    const DequantBmm::QuantBatchMatmulV3BasicAPITilingData& data)
{
    Cmct::Gemm::QbmmX2PerGroupTiling result;
    const auto& mm = data.matmulTiling;
    result.matmulTiling = {mm.m, mm.n, mm.k, mm.baseM, mm.baseN, mm.baseK,
                           mm.kAL1, mm.kBL1, mm.dbL0C};
    const auto& p = data.params;
    result.params = {p.batchA1, p.batchA2, p.batchA3, p.batchA4,
                     p.batchB1, p.batchB2, p.batchB3, p.batchB4,
                     p.batchC1, p.batchC2, p.batchC3, p.batchC4,
                     p.batchC, p.groupSizeK, p.biasThreeDim};
    return result;
}

// BType=int4b_t is enabled by the current dispatch. The same interface accepts
// int8_t for the future A8W8 integration, without depending on its old GM kernel.
template <class BType, bool TransB>
__aicore__ inline void QbmmX2PerGroupCmctKernel(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR bias, GM_ADDR y,
    const DequantBmm::QuantBatchMatmulV3BasicAPITilingData& data, AscendC::TPipe* pipe)
{
    using WeightPolicy = Cmct::Gemm::X2PerGroupWeightTraits<BType>;
    using BlockMmad = Cmct::Gemm::Block::BlockMmadX2PerGroup<WeightPolicy, TransB>;
    using BlockEpilogue = Cmct::Gemm::Block::BlockEpilogueX2PerGroup;
    using BlockScheduler = Cmct::Gemm::X2PerGroupLinearScheduler;
    using Kernel = Cmct::Gemm::Kernel::QuantMmBatchX2PerGroup<
        Cmct::Gemm::MatmulShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    typename Kernel::Params params{{x1, x2, scale, bias, y}, MakeX2PerGroupCmctTiling(data)};
#if QBMM_X2PG_DEBUG
    if (AscendC::GetBlockIdx() == 0) {
        AscendC::PRINTF("[X2PG][CMCT] weightBits=%u transB=%u directUB=1 M=%u N=%u K=%u G=%u\n",
                        static_cast<uint32_t>(8 / WeightPolicy::ELEMENTS_PER_BYTE),
                        static_cast<uint32_t>(TransB), static_cast<uint32_t>(data.matmulTiling.m),
                        static_cast<uint32_t>(data.matmulTiling.n), static_cast<uint32_t>(data.matmulTiling.k),
                        static_cast<uint32_t>(data.params.groupSizeK));
    }
#endif
    Kernel kernel;
    kernel(params, pipe);
}

} // namespace QuantBatchMatmulV3
