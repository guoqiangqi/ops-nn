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
 * \file fused_matmul_with_scale_add_batch_asw_basic_tiling.cpp
 * \brief FusedMatMul with scale/add adaptation of the
 * fused BMM ASW basic tiling.
 */

#include "fused_matmul_with_scale_add_batch_asw_basic_tiling.h"

#include "error_util.h"
#include "fused_matmul_common.h"
#include "fused_matmul_builtin_tiling_strategy.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_tiling_registry.h"

namespace optiling {
namespace fused_matmul {
using namespace strategy;
MM_REGISTER_TILING_TEMPLATE(FusedMatMul, FusedMatMulWithScaleAddBatchAswBasicTiling, DAV_3510,
                            SCALE_ADD_ASWT_BASIC_INHERITED_FROM_BMMV3);

namespace {

constexpr size_t Y_INDEX = 0UL;

bool IsSupported16BitNdInput(const gert::TilingContext* context, size_t index)
{
    const auto* desc = index == INPUT_X1_IDX || index == INPUT_X2_IDX ? context->GetInputDesc(index) :
                                                                        context->GetOptionalInputDesc(index);
    return desc != nullptr && (desc->GetDataType() == ge::DT_BF16 || desc->GetDataType() == ge::DT_FLOAT16) &&
           desc->GetStorageFormat() == ge::FORMAT_ND;
}

} // namespace

bool FusedMatMulWithScaleAddBatchAswBasicTiling::CheckTensorContract() const
{
    const auto* x1Shape = context_->GetInputShape(INPUT_X1_IDX);
    const auto* x2Shape = context_->GetInputShape(INPUT_X2_IDX);
    const auto* biasShape = context_->GetOptionalInputShape(INPUT_BIAS_IDX);
    const auto* x3Shape = context_->GetOptionalInputShape(INPUT_X3_IDX);
    const auto* yShape = context_->GetOutputShape(Y_INDEX);
    const auto* x1Desc = context_->GetInputDesc(INPUT_X1_IDX);
    const auto* x2Desc = context_->GetInputDesc(INPUT_X2_IDX);
    const auto* x3Desc = context_->GetOptionalInputDesc(INPUT_X3_IDX);
    const auto* yDesc = context_->GetOutputDesc(Y_INDEX);
    const bool hasBias = biasShape != nullptr && biasShape->GetOriginShape().GetDimNum() != 0UL;
    if (x1Shape == nullptr || x2Shape == nullptr || x3Shape == nullptr || yShape == nullptr || yDesc == nullptr ||
        !IsSupported16BitNdInput(context_, INPUT_X1_IDX) || !IsSupported16BitNdInput(context_, INPUT_X2_IDX) ||
        !IsSupported16BitNdInput(context_, INPUT_X3_IDX) || yDesc->GetStorageFormat() != ge::FORMAT_ND || hasBias) {
        return false;
    }
    const ge::DataType inputType = x1Desc->GetDataType();
    if (x2Desc->GetDataType() != inputType || x3Desc->GetDataType() != inputType || yDesc->GetDataType() != inputType) {
        return false;
    }

    const auto x1 = x1Shape->GetOriginShape();
    const auto x2 = x2Shape->GetOriginShape();
    const auto x3 = x3Shape->GetOriginShape();
    const auto y = yShape->GetOriginShape();
    if (x1.GetDimNum() != FUSED_MATMUL_BATCH_MATMUL_DIM_NUM || x2.GetDimNum() != FUSED_MATMUL_BATCH_MATMUL_DIM_NUM ||
        x3.GetDimNum() != FUSED_MATMUL_BATCH_MATMUL_DIM_NUM || y.GetDimNum() != FUSED_MATMUL_BATCH_MATMUL_DIM_NUM) {
        return false;
    }

    const int64_t batch = x1.GetDim(0);
    const int64_t m = x1.GetDim(1);
    const int64_t k = x1.GetDim(2);
    const int64_t n = x2.GetDim(2);
    return batch > 0 && m > 0 && n > 0 && k > 0 && x2.GetDim(0) == batch && x2.GetDim(1) == k &&
           x3.GetDim(0) == batch && x3.GetDim(1) == m && x3.GetDim(2) == n && y.GetDim(0) == batch &&
           y.GetDim(1) == m && y.GetDim(2) == n;
}

bool FusedMatMulWithScaleAddBatchAswBasicTiling::IsCapable()
{
    if (batchInfo_ == nullptr || batchInfo_->batchA != batchInfo_->batchB || batchInfo_->batchA != batchInfo_->batchC ||
        !BatchMatMulV3AswBasicTiling::IsCapable()) {
        return false;
    }
    if (compileInfo_.npuArch != NpuArch::DAV_3510 || compileInfo_.aicNum == 0 ||
        compileInfo_.aivNum != compileInfo_.aicNum * 2 || args_.isATrans || args_.isBTrans || args_.isHf32 ||
        (args_.aType != ge::DT_BF16 && args_.aType != ge::DT_FLOAT16) || args_.bType != args_.aType ||
        args_.cType != args_.aType || args_.aFormat != ge::FORMAT_ND || args_.bFormat != ge::FORMAT_ND ||
        args_.outFormat != ge::FORMAT_ND || !CheckTensorContract()) {
        return false;
    }

    return true;
}

ge::graphStatus FusedMatMulWithScaleAddBatchAswBasicTiling::GetTilingDataProcess(
    FusedMatMulWithScaleAddTilingData& tilingData) const
{
    const auto* attrs = context_->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    const ge::graphStatus ret = BatchMatMulV3AswBasicTiling::GetTilingDataProcess(tilingData.matMulTilingData);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    const auto* alpha = attrs->GetAttrPointer<float>(ATTR_ALPHA_IDX);
    const auto* beta = attrs->GetAttrPointer<float>(ATTR_BETA_IDX);
    tilingData.alpha = alpha == nullptr ? 1.0F : *alpha;
    tilingData.beta = beta == nullptr ? 1.0F : *beta;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FusedMatMulWithScaleAddBatchAswBasicTiling::GetTilingData(TilingResult& tiling) const
{
    return GetScaleAddTilingDataImpl<FusedMatMulWithScaleAddTilingData>(tiling);
}

uint64_t FusedMatMulWithScaleAddBatchAswBasicTiling::GetTilingKey() const
{
    return GET_TPL_TILING_KEY(MAT_MUL_BASIC_LEVEL, F_NO_TRANS, MAT_MUL_FOR_FUSED_BATCH, MAT_MUL_BASIC,
                              MAT_MUL_NO_FULL_LOAD, MAT_MUL_1V2_ND_ALIG_FIXPIPE, F_OPTYPE_SCALE_ADD,
                              F_INNER_PRECISE_HIGH_PERFORMANCE);
}

} // namespace fused_matmul

} // namespace optiling
