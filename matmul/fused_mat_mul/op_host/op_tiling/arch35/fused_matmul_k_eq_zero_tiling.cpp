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
 * \file fused_matmul_k_eq_zero_tiling.cpp
 * \brief
 */

#include <algorithm>

#include "fused_matmul_k_eq_zero_tiling.h"
#include "fused_matmul_builtin_tiling_strategy.h"
#include "fused_matmul_common.h"
#include "fused_matmul_tiling_key.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_tiling_registry.h"

namespace optiling {
namespace fused_matmul {
using namespace strategy;

MM_REGISTER_TILING_TEMPLATE(FusedMatMul, FusedMatMulKEqZeroTiling, DAV_3510, K_EQ_ZERO_INHERITED_FROM_MMV3);

bool FusedMatMulKEqZeroTiling::IsCapable()
{
    if (args_.kValue != 0UL) {
        return false;
    }
    if (args_.hasBias) {
        return false;
    }
    if (batchInfo_ != nullptr && batchInfo_->batchC > 1UL) {
        return false;
    }
    auto attrs = context_->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    std::string opType = attrs->GetAttrPointer<char>(ATTR_OP_TYPE_IDX);
    if (opType != "gelu_erf" && opType != "gelu_tanh") {
        return false;
    }
    // Without bias, K=0 produces zero MMAD output and gelu(0) is still zero.
    return true;
}

ge::graphStatus FusedMatMulKEqZeroTiling::DoOpTiling()
{
    runInfo_.totalDataAmount = args_.mValue * args_.nValue;
    runInfo_.usedCoreNum = std::min(runInfo_.totalDataAmount, static_cast<uint64_t>(compileInfo_.aivNum));
    return ge::GRAPH_SUCCESS;
}

uint64_t FusedMatMulKEqZeroTiling::GetNumBlocks() const
{
    return runInfo_.usedCoreNum;
}

uint64_t FusedMatMulKEqZeroTiling::GetTilingKey() const
{
    MatMulV3TilingKey tmp = MatMulV3TilingKey();
    MatMulV3TilingKey& tilingKey = tilingKeyObj == nullptr ? tmp : *tilingKeyObj;
    return tilingKey.SetTrans(false, false)
        .SetApiLevel(MatMulV3ApiLevel::BASIC_LEVEL)
        .SetBatchModel(MatMulV3BatchModel::BATCH_MODEL)
        .SetModel(MatMulV3Model::K_EQUAL_ZERO)
        .SetFullLoad(MatMulV3FullLoad::NONE_FULL_LOAD)
        .SetL0C2Out(MatMulV3L0C2Out::ON_THE_FLY)
        .GetTilingKey();
}

ge::graphStatus FusedMatMulKEqZeroTiling::GetTilingData(TilingResult& tiling) const
{
    return GetTilingDataImpl<MatMulV3KEqZeroBasicTilingData>(tiling);
}
} // namespace fused_matmul
} // namespace optiling
