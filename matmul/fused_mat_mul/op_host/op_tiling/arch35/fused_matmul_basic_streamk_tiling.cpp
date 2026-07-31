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
 * \file fused_matmul_asw_basic_tiling.cpp
 * \brief
 */
#include "fused_matmul_basic_streamk_tiling.h"
#include "fused_matmul_builtin_tiling.h"
#include "fused_matmul_builtin_tiling_strategy.h"
#include "fused_matmul_common.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_tiling_registry.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_common_advanced.h"
#include "matmul/common/op_host/math_util.h"

namespace optiling {
namespace fused_matmul {
using namespace strategy;
MM_REGISTER_TILING_TEMPLATE(FusedMatMul, FusedMatMulStreamKTiling, DAV_3510, BASIC_STREAM_K_INHERITED_FROM_MMV3);
MM_REGISTER_TILING_TEMPLATE(FusedMatMul, FusedMatMulBatchStreamKTiling, DAV_3510, BATCH_STREAM_K_INHERITED_FROM_BMMV3);

bool FusedMatMulStreamKTiling::IsCapable()
{
    if (args_.batchInfo->batchC > 1) {
        return false;
    }
    auto attrs = context_->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    std::string opType = attrs->GetAttrPointer<char>(ATTR_OP_TYPE_IDX);
    // Only relu and "" and 16cast32 support streamK unconditionally
    if (FusedOpTypeSupportStreamK.find(opType) == FusedOpTypeSupportStreamK.end()) {
        return false;
    }

    // add/mul SK/DP shapes are now handled by the Mix kernel (MatMulMixStreamKActKernel) which
    // fuses x3 on BOTH DP tiles (cube fixpipe -> UB -> AIV) and SK tiles (workspace GM K-accum).
    // Drop the historical "pure SK only (totalMN <= aicNum/2)" guard so DPSK mixed shapes also
    // enter this template; the parent IsCapable decides SK vs DPSK admission as usual.

    return MatMulV3BasicStreamKTiling::IsCapable();
}

bool FusedMatMulBatchStreamKTiling::IsCapable()
{
    if (!IsFusedMatMulBmmShape(context_)) {
        return false;
    }
    auto attrs = context_->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    std::string opType = attrs->GetAttrPointer<char>(ATTR_OP_TYPE_IDX);
    if (opType != "relu" && opType != "add" && opType != "mul" && !opType.empty()) {
        return false;
    }

    return BatchMatMulV3BasicStreamKTiling::IsCapable();
}

uint64_t FusedMatMulBatchStreamKTiling::GetTilingKey() const
{
    MatMulV3TilingKey tmp = MatMulV3TilingKey();
    MatMulV3TilingKey& tilingKey = tilingKeyObj == nullptr ? tmp : *tilingKeyObj;
    return tilingKey.SetTrans(args_.isATrans, args_.isBTrans)
        .SetBatchModel(MatMulV3BatchModel::FUSED_BATCH_MODEL)
        .SetModel(MatMulV3Model::STREAM_K)
        .SetFullLoad(MatMulV3FullLoad::NONE_FULL_LOAD)
        .SetL0C2Out(GetL0C2OutFlag())
        .SetApiLevel(MatMulV3ApiLevel::BASIC_LEVEL)
        .GetTilingKey();
}

std::vector<size_t> FusedMatMulStreamKTiling::GetWorkspaceSize() const
{
    // Two-phase Mix path (add/mul SK/DP): BOTH DP and SK tiles occupy workspace GM slots.
    // DP tile = kCnt 1, SK tile = kCnt skKTileNum. Unified mn-linear layout needs
    // totalMNCnt*skKTileNum float slots of 256*256 each, which exceeds the parent's
    // aicNum slots. Take the max so relu/none/original-SK (smaller need) stay safe.
    size_t slotBytes = BASIC_BLOCK_SIZE_256 * BASIC_BLOCK_SIZE_256 * DATA_SIZE_FP32; // 256*256*4
    size_t slots = compileInfo_.aicNum;
    auto attrs = context_->GetAttrs();
    std::string opType = (attrs != nullptr) ? std::string(attrs->GetAttrPointer<char>(ATTR_OP_TYPE_IDX)) : "";
    if (opType == "add" || opType == "mul") {
        uint64_t batch = (args_.batchInfo != nullptr && args_.batchInfo->batchC > 0) ? args_.batchInfo->batchC : 1UL;
        uint64_t mCnt = (args_.mValue + BASIC_BLOCK_SIZE_256 - 1UL) / BASIC_BLOCK_SIZE_256;
        uint64_t nCnt = (args_.nValue + BASIC_BLOCK_SIZE_256 - 1UL) / BASIC_BLOCK_SIZE_256;
        uint64_t totalMNCnt = mCnt * nCnt * batch;
        uint64_t skSingleCoreK = (runInfo_.singleCoreK > 0UL) ? runInfo_.singleCoreK : 1UL;
        uint64_t skKTileNum = (args_.kValue + skSingleCoreK - 1UL) / skSingleCoreK;
        if (skKTileNum < 1UL) { skKTileNum = 1UL; }
        uint64_t need = totalMNCnt * skKTileNum;
        if (need > slots) {
            slots = need;
        }
        OP_LOGI(args_.opName, "[MIXDIAG] m=%lu n=%lu k=%lu baseM=%lu baseN=%lu baseK=%lu stepKa=%lu "
                "stepKb=%lu usedCoreNum=%lu singleCoreK=%lu skSingleCoreK=%lu skKTileNum=%lu totalMNCnt=%lu slots=%zu",
                static_cast<uint64_t>(args_.mValue), static_cast<uint64_t>(args_.nValue),
                static_cast<uint64_t>(args_.kValue), runInfo_.baseM, runInfo_.baseN, runInfo_.baseK,
                runInfo_.stepKa, runInfo_.stepKb, runInfo_.usedCoreNum,
                runInfo_.singleCoreK, skSingleCoreK, skKTileNum, totalMNCnt, slots);
    }
    size_t workspaceSize = slots * slotBytes + RPC_WORKSIZE * MB_SIZE;
    OP_LOGI(args_.opName, "FusedMatMul streamk workspace size is %lu (slots=%zu)", workspaceSize, slots);
    return {workspaceSize};
}

} // namespace fused_matmul
} // namespace optiling
