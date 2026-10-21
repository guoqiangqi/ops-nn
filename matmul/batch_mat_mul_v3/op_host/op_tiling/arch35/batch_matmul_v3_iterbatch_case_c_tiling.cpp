/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "batch_matmul_v3_iterbatch_case_c_tiling.h"
#include "batch_matmul_v3_common_advanced.h"
#include "batch_matmul_v3_tiling_strategy.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_tiling_registry.h"
#include "../../../op_kernel/arch35/batch_mat_mul_v3_tiling_key.h"

namespace optiling {
namespace batch_matmul_v3_advanced {
using namespace matmul_v3_advanced;
using namespace strategy;
MM_REGISTER_TILING_TEMPLATE(BatchMatMulV3, BatchMatMulV3IterBatchCaseCTiling, DAV_3510, ITER_BATCH_CASE_C);

bool BatchMatMulV3IterBatchCaseCTiling::IsCapable()
{
    plan_ = {};
    if (compileInfo_.npuArch != NpuArch::DAV_3510 || compileInfo_.aicNum == 0 || compileInfo_.aicNum > UINT32_MAX ||
        strcmp(context_->GetNodeType(), "BatchMatMulV3") != 0 || args_.isAvoidTensorApi || args_.isATrans ||
        args_.isBTrans || args_.hasBias || args_.aFormat != ge::FORMAT_ND || args_.bFormat != ge::FORMAT_ND ||
        args_.outFormat != ge::FORMAT_ND || (args_.aType != ge::DT_FLOAT16 && args_.aType != ge::DT_BF16) ||
        args_.aType != args_.bType || args_.aType != args_.cType || IsInputNonContiguousTranspose(context_, 0UL) ||
        IsInputNonContiguousTranspose(context_, 1UL)) {
        return false;
    }
    if (batchInfo_->batchA != batchInfo_->batchB || batchInfo_->batchA != batchInfo_->batchC ||
        batchInfo_->batchA0 != batchInfo_->batchB0 || batchInfo_->batchA1 != batchInfo_->batchB1 ||
        batchInfo_->batchA2 != batchInfo_->batchB2 || batchInfo_->batchA3 != batchInfo_->batchB3) {
        return false;
    }
    const IterBatchCaseCCapacity caps{compileInfo_.l1Size, compileInfo_.l0ASize, compileInfo_.l0BSize,
                                      compileInfo_.l0CSize, static_cast<uint32_t>(compileInfo_.aicNum)};
    return SelectIterBatchCaseCPlan(batchInfo_->batchC, args_.mValue, args_.kValue, args_.nValue, caps, plan_);
}

ge::graphStatus BatchMatMulV3IterBatchCaseCTiling::DoOpTiling()
{
    if (plan_.baseK == 0) {
        return ge::GRAPH_FAILED;
    }
    OP_LOGI(args_.opName,
            "[iterbatch_case_c_v1] kernel_plan=resident_stream mode=%u blocks=%u "
            "baseM=%u baseN=%u baseK=%u kL1=%u panelM=%u panelN=%u residentPrefetch=%u hasTail=%u",
            static_cast<uint32_t>(plan_.mode), plan_.blocks, plan_.baseM, plan_.baseN, plan_.baseK, plan_.kL1,
            plan_.panelM, plan_.panelN, static_cast<uint32_t>(plan_.residentPrefetch),
            static_cast<uint32_t>(plan_.hasTail));
    return ge::GRAPH_SUCCESS;
}

uint64_t BatchMatMulV3IterBatchCaseCTiling::GetTilingKey() const
{
    return GET_TPL_TILING_KEY(MAT_MUL_TENSOR_LEVEL, MAT_MUL_NO_TRANS, MAT_MUL_NO_TRANS, MAT_MUL_ITER_BATCH_CASE_C,
                              MAT_MUL_BASIC, MAT_MUL_NO_FULL_LOAD, MAT_MUL_ON_THE_FLY);
}

ge::graphStatus BatchMatMulV3IterBatchCaseCTiling::GetTilingData(TilingResult& tiling) const
{
    if (plan_.baseK == 0) {
        return ge::GRAPH_FAILED;
    }
    try {
        tiling.tilingData = std::make_shared<BatchMatMulV3IterBatchCaseCTilingData>(ToIterBatchCaseCTiling(plan_));
    } catch (const std::bad_alloc&) {
        OP_LOGE(args_.opName, "Failed to allocate Case C tiling data");
        return ge::GRAPH_FAILED;
    }
    tiling.tilingDataSize = sizeof(BatchMatMulV3IterBatchCaseCTilingData);
    return ge::GRAPH_SUCCESS;
}
} // namespace batch_matmul_v3_advanced
} // namespace optiling
