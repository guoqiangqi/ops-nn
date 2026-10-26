/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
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
#include "matmul/common/op_host/math_util_nn.h"

namespace optiling {
namespace fused_matmul {
using namespace strategy;
MM_REGISTER_TILING_TEMPLATE(FusedMatMul, FusedMatMulStreamKTiling, DAV_3510, BASIC_STREAM_K_INHERITED_FROM_MMV3);
MM_REGISTER_TILING_TEMPLATE(FusedMatMul, FusedMatMulBatchStreamKTiling, DAV_3510, BATCH_STREAM_K_INHERITED_FROM_BMMV3);
MM_REGISTER_TILING_TEMPLATE(FusedMatMul, FusedMatMulStreamKTiling, DAV_9201, BASIC_STREAM_K_INHERITED_FROM_MMV3);
MM_REGISTER_TILING_TEMPLATE(FusedMatMul, FusedMatMulStreamKTiling, DAV_9202, BASIC_STREAM_K_INHERITED_FROM_MMV3);

bool FusedMatMulStreamKTiling::IsCapable()
{
    if (args_.batchInfo->batchC > 1) {
        return false;
    }
    auto attrs = context_->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    std::string opType = attrs->GetAttrPointer<char>(ATTR_OP_TYPE_IDX);
    if ((compileInfo_.npuArch == NpuArch::DAV_9201 || compileInfo_.npuArch == NpuArch::DAV_9202) && opType != "relu" &&
        opType != "16cast32") {
        return false;
    }
    // Only the op types in FusedOpTypeSupportStreamK support Stream-K.
    if (FusedOpTypeSupportStreamK.find(opType) == FusedOpTypeSupportStreamK.end()) {
        return false;
    }
    if ((opType == "add" || opType == "mul") && args_.cType == ge::DT_FLOAT &&
        args_.mValue * args_.nValue >= compileInfo_.aicNum * BASIC_BLOCK_SIZE_256 * BASIC_BLOCK_SIZE_256) {
        // The FP32 fallback only fuses SK tiles; it must not admit a DP prefix.
        return false;
    }

    // GELU uses the original AIV epilogue, which only handles pure SK.
    if (IsGeluOpType(opType)) {
        constexpr uint64_t BASIC_BLOCK_SIZE_256 = 256UL;
        constexpr uint64_t NUM_TWO = 2UL;
        uint64_t mCnt = (args_.mValue + BASIC_BLOCK_SIZE_256 - 1) / BASIC_BLOCK_SIZE_256;
        uint64_t nCnt = (args_.nValue + BASIC_BLOCK_SIZE_256 - 1) / BASIC_BLOCK_SIZE_256;
        uint64_t totalMNCnt = mCnt * nCnt;
        // Pure SK requires totalMNCnt <= aicNum / 2
        // A DP prefix would bypass the GELU epilogue.
        if (totalMNCnt > compileInfo_.aicNum / NUM_TWO) {
            return false;
        }
    }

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
    // Only SK partials need workspace; DP tiles are published directly to shared UB.
    size_t slotBytes = BASIC_BLOCK_SIZE_256 * BASIC_BLOCK_SIZE_256 * DATA_SIZE_FP32; // 256*256*4
    uint64_t mTiles = (args_.mValue + runInfo_.baseM - 1UL) / runInfo_.baseM;
    uint64_t nTiles = (args_.nValue + runInfo_.baseN - 1UL) / runInfo_.baseN;
    uint64_t kTiles = (args_.kValue + runInfo_.singleCoreK - 1UL) / runInfo_.singleCoreK;
    size_t slots = (mTiles * nTiles % compileInfo_.aicNum) * kTiles;
    size_t workspaceSize = slots * slotBytes + RPC_WORKSIZE * MB_SIZE;
    OP_LOGI(args_.opName, "FusedMatMul streamk workspace size is %lu (slots=%zu)", workspaceSize, slots);
    return {workspaceSize};
}

std::vector<size_t> FusedMatMulBatchStreamKTiling::GetWorkspaceSize() const
{
    // Fused batch SK uses fixed FP32 slots after the generated entry's system prefix.
    size_t workspaceSize = compileInfo_.aicNum * BASIC_BLOCK_SIZE_256 * BASIC_BLOCK_SIZE_256 * DATA_SIZE_FP32 +
                           RPC_WORKSIZE * MB_SIZE;
    OP_LOGI(args_.opName, "FusedMatMul batch streamk workspace size is %lu", workspaceSize);
    return {workspaceSize};
}

} // namespace fused_matmul
} // namespace optiling
