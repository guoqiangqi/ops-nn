/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_mat_mul_k_equal_zero_tiling.cpp
 * \brief
 */
#include "fused_mat_mul_k_equal_zero_tiling.h"

#include "fused_mat_mul_tiling_strategy.h"
#include "fused_mat_mul_common.h"
#include "matmul/common/op_host/fused_mat_mul_op_type.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_tiling_registry.h"
#include "matmul/mat_mul_v3/op_kernel/arch35/mat_mul_tiling_data.h"

namespace optiling {
namespace fused_matmul {
using namespace strategy;
MM_REGISTER_TILING_TEMPLATE(FusedMatMul, FusedMatMulKEqZeroTiling, DAV_3510, INPUT_K_EQUAL_ZERO_INHERITED_FROM_BMMV3);
MM_REGISTER_TILING_TEMPLATE(FusedMatMul, FusedMatMulKEqZeroTiling, DAV_9201, INPUT_K_EQUAL_ZERO_INHERITED_FROM_BMMV3);
MM_REGISTER_TILING_TEMPLATE(FusedMatMul, FusedMatMulKEqZeroTiling, DAV_9202, INPUT_K_EQUAL_ZERO_INHERITED_FROM_BMMV3);

bool FusedMatMulKEqZeroTiling::IsCapable()
{
    auto attrs = context_->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    std::string opType = attrs->GetAttrPointer<char>(ATTR_OP_TYPE_IDX);
    if ((compileInfo_.npuArch == NpuArch::DAV_9201 || compileInfo_.npuArch == NpuArch::DAV_9202) && opType != "relu") {
        return false;
    }
    if (!opType.empty() && opType != "relu" && !IsGeluOpType(opType) && !IsAddMulOpType(opType)) {
        return false;
    }
    return BatchMatMulV3KEqZeroTiling::IsCapable();
}

uint64_t FusedMatMulKEqZeroTiling::GetTilingKey() const
{
    const std::string opType = context_->GetAttrs()->GetAttrPointer<char>(ATTR_OP_TYPE_IDX);
    if (IsAddMulOpType(opType)) {
        // Only the batched add/mul key needs the x3 broadcast dimensions.
        const uint64_t batchModel = IsFusedBatchMatMulOp(context_->GetNodeType()) ? MAT_MUL_FOR_FUSED_BATCH :
                                                                                    MAT_MUL_FOR_BATCH;
        const uint64_t fusedOp = opType == "add" ? F_OPTYPE_ADD : F_OPTYPE_MUL;
        return GET_TPL_TILING_KEY(MAT_MUL_TENSOR_LEVEL, F_NO_TRANS, batchModel, MAT_MUL_K_EQUAL_ZERO,
                                  MAT_MUL_NO_FULL_LOAD, MAT_MUL_ON_THE_FLY, fusedOp, F_INNER_PRECISE_HIGH_PERFORMANCE);
    }
    MatMulV3TilingKey tmp = MatMulV3TilingKey();
    MatMulV3TilingKey& tilingKey = tilingKeyObj == nullptr ? tmp : *tilingKeyObj;
    return tilingKey.SetTrans(false, false)
        .SetApiLevel(MatMulV3ApiLevel::TENSOR_LEVEL)
        .SetBatchModel(MatMulV3BatchModel::BATCH_MODEL)
        .SetModel(MatMulV3Model::K_EQUAL_ZERO)
        .SetFullLoad(MatMulV3FullLoad::NONE_FULL_LOAD)
        .SetL0C2Out(MatMulV3L0C2Out::ON_THE_FLY)
        .GetTilingKey();
}

ge::graphStatus FusedMatMulKEqZeroTiling::GetTilingData(TilingResult& tiling) const
{
    const std::string opType = context_->GetAttrs()->GetAttrPointer<char>(ATTR_OP_TYPE_IDX);
    if (IsFusedBatchMatMulOp(context_->GetNodeType()) && IsAddMulOpType(opType)) {
        return GetTilingDataImpl<BatchMatMulV3BasicTilingData>(tiling);
    }
    return BatchMatMulV3KEqZeroTiling::GetTilingData(tiling);
}
} // namespace fused_matmul
} // namespace optiling
