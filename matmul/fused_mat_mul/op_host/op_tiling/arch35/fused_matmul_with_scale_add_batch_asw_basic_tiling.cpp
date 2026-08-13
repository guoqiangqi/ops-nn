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

constexpr size_t X1_INDEX = 0;
constexpr size_t X2_INDEX = 1;
constexpr size_t BIAS_INDEX = 2;
constexpr size_t X3_INDEX = INPUT_X3_IDX;
constexpr size_t ALPHA_INDEX = INPUT_ALPHA_IDX;
constexpr size_t BETA_INDEX = INPUT_BETA_IDX;
constexpr size_t Y_INDEX = 0;
constexpr size_t EXPECTED_RANK = 3;

bool IsSupported16BitNdInput(const gert::TilingContext* context, size_t index)
{
    const auto* desc = index == X1_INDEX || index == X2_INDEX ? context->GetInputDesc(index) :
                                                                context->GetOptionalInputDesc(index);
    return desc != nullptr && (desc->GetDataType() == ge::DT_BF16 || desc->GetDataType() == ge::DT_FLOAT16) &&
           desc->GetStorageFormat() == ge::FORMAT_ND;
}

} // namespace

bool FusedMatMulWithScaleAddBatchAswBasicTiling::CheckOptionalScalar(size_t index, ge::DataType dataType) const
{
    const auto* desc = context_->GetOptionalInputDesc(index);
    const auto* shape = context_->GetOptionalInputShape(index);
    if (desc == nullptr && shape == nullptr) {
        return true;
    }
    if (desc == nullptr || shape == nullptr || desc->GetDataType() != dataType ||
        desc->GetStorageFormat() != ge::FORMAT_ND) {
        return false;
    }
    return shape->GetOriginShape().GetShapeSize() == 1;
}

bool FusedMatMulWithScaleAddBatchAswBasicTiling::CheckTensorContract() const
{
    const auto* x1Shape = context_->GetInputShape(X1_INDEX);
    const auto* x2Shape = context_->GetInputShape(X2_INDEX);
    const auto* biasShape = context_->GetOptionalInputShape(BIAS_INDEX);
    const auto* x3Shape = context_->GetOptionalInputShape(X3_INDEX);
    const auto* yShape = context_->GetOutputShape(Y_INDEX);
    const auto* x1Desc = context_->GetInputDesc(X1_INDEX);
    const auto* x2Desc = context_->GetInputDesc(X2_INDEX);
    const auto* x3Desc = context_->GetOptionalInputDesc(X3_INDEX);
    const auto* yDesc = context_->GetOutputDesc(Y_INDEX);
    if (x1Shape == nullptr || x2Shape == nullptr || x3Shape == nullptr || yShape == nullptr || yDesc == nullptr ||
        !IsSupported16BitNdInput(context_, X1_INDEX) || !IsSupported16BitNdInput(context_, X2_INDEX) ||
        !IsSupported16BitNdInput(context_, X3_INDEX) || yDesc->GetStorageFormat() != ge::FORMAT_ND ||
        biasShape != nullptr) {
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
    if (x1.GetDimNum() != EXPECTED_RANK || x2.GetDimNum() != EXPECTED_RANK || x3.GetDimNum() != EXPECTED_RANK ||
        y.GetDimNum() != EXPECTED_RANK) {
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
    if (compileInfo_.npuArch != NpuArch::DAV_3510 || compileInfo_.aicNum == 0 ||
        compileInfo_.aivNum != compileInfo_.aicNum * 2 || args_.isATrans || args_.isBTrans || args_.isHf32 ||
        (args_.aType != ge::DT_BF16 && args_.aType != ge::DT_FLOAT16) || args_.bType != args_.aType ||
        args_.cType != args_.aType || args_.aFormat != ge::FORMAT_ND || args_.bFormat != ge::FORMAT_ND ||
        args_.outFormat != ge::FORMAT_ND || batchInfo_ == nullptr || batchInfo_->batchA != batchInfo_->batchB ||
        batchInfo_->batchA != batchInfo_->batchC || !CheckTensorContract()) {
        return false;
    }

    return CheckOptionalScalar(ALPHA_INDEX, args_.aType) && CheckOptionalScalar(BETA_INDEX, args_.aType);
}

uint64_t FusedMatMulWithScaleAddBatchAswBasicTiling::GetTilingKey() const
{
    return GET_TPL_TILING_KEY(MAT_MUL_BASIC_LEVEL, F_NO_TRANS, MAT_MUL_FOR_FUSED_BATCH, MAT_MUL_BASIC,
                              MAT_MUL_NO_FULL_LOAD, MAT_MUL_1V2_ND_ALIG_FIXPIPE, F_OPTYPE_SCALE_ADD,
                              F_INNER_PRECISE_HIGH_PERFORMANCE);
}

} // namespace fused_matmul

} // namespace optiling
