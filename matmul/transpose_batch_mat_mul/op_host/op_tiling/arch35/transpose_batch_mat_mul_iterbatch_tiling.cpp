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
 * \file transpose_batch_mat_mul_iterbatch_tiling.cpp
 * \brief Reuse BMM IterBatch capability and tiling computation.
 */

#include "transpose_batch_mat_mul_iterbatch_tiling.h"
#include "transpose_batch_mat_mul_tiling_strategy.h"
#include "transpose_batch_mat_mul_common.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_tiling_registry.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_tiling_helper.h"

namespace optiling {
namespace transpose_batch_mat_mul_advanced {
using namespace strategy;
MM_REGISTER_TILING_TEMPLATE(TransposeBatchMatMul, TransposeBatchMatMulIterBatchTiling, DAV_3510, ITER_BATCH);

bool TransposeBatchMatMulIterBatchTiling::IsCapable()
{
    if (args_.cType == ge::DT_INT8) {
        return false;
    }
    return BatchMatMulV3IterBatchBasicApiTiling::IsCapable();
}

ge::graphStatus TransposeBatchMatMulIterBatchTiling::DoOpTiling()
{
    const auto* attrs = context_->GetAttrs();
    const auto* aPerm = static_cast<const int64_t*>(attrs->GetAttrPointer<gert::ContinuousVector>(0)->GetData());
    const auto* bPerm = static_cast<const int64_t*>(attrs->GetAttrPointer<gert::ContinuousVector>(1)->GetData());
    const auto* yPerm = static_cast<const int64_t*>(attrs->GetAttrPointer<gert::ContinuousVector>(NUM_TWO)->GetData());
    permX1_ = aPerm[BATCH_IDX] == 1L ? TBMMPermX1::PERM_X1_1_0_2 :
                                       (args_.isATrans ? TBMMPermX1::PERM_X1_0_2_1 : TBMMPermX1::PERM_X1_0_1_2);
    permX2_ = bPerm[BATCH_IDX] == 1L ? TBMMPermX2::PERM_X2_1_0_2 :
                                       (args_.isBTrans ? TBMMPermX2::PERM_X2_0_2_1 : TBMMPermX2::PERM_X2_0_1_2);
    permY_ = yPerm[BATCH_IDX] == 0L ? TBMMPermY::PERM_Y_0_1_2 : TBMMPermY::PERM_Y_1_0_2;
    if (attrs->GetAttrNum() >= ATTR_NUM) {
        batchSplitFactor_ = std::max(*attrs->GetAttrPointer<int32_t>(ATTR_NUM - 1), 1);
    }
    const bool isBNonContiguous = permX2_ == TBMMPermX2::PERM_X2_1_0_2 ||
                                  (args_.isBTrans && context_->InputIsView(1UL) &&
                                   MatMulV3TilingHelper::IsTransposeNonContiguous(context_, 1UL));
    nonContiguousType_ = TBMMNonContiguousType::CONTIGUOUS;
    if (isBNonContiguous) {
        nonContiguousType_ = permX1_ == TBMMPermX1::PERM_X1_1_0_2 ? TBMMNonContiguousType::AB_NON_CONTIGUOUS :
                                                                    TBMMNonContiguousType::B_NON_CONTIGUOUS;
    }

    const auto ret = BatchMatMulV3IterBatchBasicApiTiling::DoOpTiling();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    // 仅适配TBMM的逻辑batch轴和输出拆分，容量、分块和Fixpipe选择全部复用BMM。
    if (isBNonContiguous || batchSplitFactor_ > 1) {
        runInfo_.innerBatch = batchInfo_->batchC / batchSplitFactor_;
        while (runInfo_.innerBatch % runInfo_.iterBatchL1 != 0UL) {
            --runInfo_.iterBatchL1;
        }
        runInfo_.iterBatchL0 = std::min(runInfo_.iterBatchL0, runInfo_.iterBatchL1);
    }
    return ge::GRAPH_SUCCESS;
}

uint64_t TransposeBatchMatMulIterBatchTiling::GetTilingKey() const
{
    return TBMMTilingKey()
        .SetApiLevel(TBMMApiLevel::TBMM_TENSOR_LEVEL)
        .SetPermX1(permX1_)
        .SetPermX2(permX2_)
        .SetBatchSplitMode(batchSplitFactor_ > 1 ? TBMMBatchSplit::BATCH_SPLIT_TRUE : TBMMBatchSplit::BATCH_SPLIT_FALSE)
        .SetPermY(permY_)
        .SetModel(TBMMModel::TBMM_ITER_BATCH)
        .SetL0C2Out(static_cast<TBMML0C2Out>(l0C2Out_))
        .SetNonContiguousType(nonContiguousType_)
        .GetTilingKey();
}

ge::graphStatus TransposeBatchMatMulIterBatchTiling::GetTilingData(TilingResult& tiling) const
{
    return GetTilingDataImpl<BatchMatMulV3TilingData>(tiling);
}

ge::graphStatus TransposeBatchMatMulIterBatchTiling::GetTilingDataProcess(BatchMatMulV3TilingData& tilingData) const
{
    tilingData.batchSplitFactor = batchSplitFactor_;
    const auto ret = MatMulV3BaseTiling::GetTilingDataProcess(tilingData);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    // iterbatch 全矩阵驻留 L1，沿用 BMM iterbatch 的完整 M/N/K cache 判断口径。
    tilingData.matMulTilingData.l2CacheDisable = SetDisableL2cache(args_.mValue, args_.kValue, args_.kValue,
                                                                   args_.nValue);
    return ge::GRAPH_SUCCESS;
}

} // namespace transpose_batch_mat_mul_advanced
} // namespace optiling
