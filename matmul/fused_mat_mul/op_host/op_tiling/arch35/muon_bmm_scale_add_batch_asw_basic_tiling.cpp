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
 * \file muon_bmm_scale_add_batch_asw_basic_tiling.cpp
 * \brief MuonBmmScaleAdd adaptation of the fused BMM ASW basic tiling.
 */

#include "muon_bmm_scale_add_batch_asw_basic_tiling.h"

#include "error_util.h"
#include "fused_matmul_builtin_tiling_strategy.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_tiling_registry.h"
#include "muon_bmm_scale_add_tilingkey.h"

namespace optiling {
namespace fused_matmul {
namespace {

constexpr size_t X1_INDEX = 0;
constexpr size_t X2_INDEX = 1;
constexpr size_t BIAS_INDEX = 2;
constexpr size_t ALPHA_INDEX = 3;
constexpr size_t BETA_INDEX = 4;
constexpr size_t Y_INDEX = 0;
constexpr size_t EXPECTED_RANK = 3;

bool IsBf16NdInput(const gert::TilingContext* context, size_t index)
{
    const auto* desc = context->GetInputDesc(index);
    return desc != nullptr && desc->GetDataType() == ge::DT_BF16 && desc->GetStorageFormat() == ge::FORMAT_ND;
}

} // namespace

using namespace strategy;
MM_REGISTER_TILING_TEMPLATE(
    MuonBmmScaleAdd, MuonBmmScaleAddBatchAswBasicTiling, DAV_3510, ASWT_BASIC_INHERITED_FROM_BMMV3);

bool MuonBmmScaleAddBatchAswBasicTiling::CheckOptionalScalar(size_t index, bool& isPresent) const
{
    const auto* desc = context_->GetOptionalInputDesc(index);
    const auto* shape = context_->GetOptionalInputShape(index);
    isPresent = desc != nullptr || shape != nullptr;
    if (!isPresent) {
        return true;
    }
    if (desc == nullptr || shape == nullptr || desc->GetDataType() != ge::DT_FLOAT ||
        desc->GetStorageFormat() != ge::FORMAT_ND) {
        return false;
    }
    return shape->GetStorageShape().GetShapeSize() == 1;
}

bool MuonBmmScaleAddBatchAswBasicTiling::CheckTensorContract() const
{
    const auto* x1Shape = context_->GetInputShape(X1_INDEX);
    const auto* x2Shape = context_->GetInputShape(X2_INDEX);
    const auto* biasShape = context_->GetInputShape(BIAS_INDEX);
    const auto* yShape = context_->GetOutputShape(Y_INDEX);
    const auto* yDesc = context_->GetOutputDesc(Y_INDEX);
    if (x1Shape == nullptr || x2Shape == nullptr || biasShape == nullptr || yShape == nullptr || yDesc == nullptr ||
        !IsBf16NdInput(context_, X1_INDEX) || !IsBf16NdInput(context_, X2_INDEX) ||
        !IsBf16NdInput(context_, BIAS_INDEX) || yDesc->GetDataType() != ge::DT_BF16 ||
        yDesc->GetStorageFormat() != ge::FORMAT_ND) {
        return false;
    }

    const auto x1 = x1Shape->GetOriginShape();
    const auto x2 = x2Shape->GetOriginShape();
    const auto bias = biasShape->GetOriginShape();
    const auto y = yShape->GetOriginShape();
    if (x1.GetDimNum() != EXPECTED_RANK || x2.GetDimNum() != EXPECTED_RANK ||
        bias.GetDimNum() != EXPECTED_RANK || y.GetDimNum() != EXPECTED_RANK) {
        return false;
    }

    const int64_t batch = x1.GetDim(0);
    const int64_t m = x1.GetDim(1);
    const int64_t k = x1.GetDim(2);
    const int64_t n = x2.GetDim(2);
    return batch > 0 && m > 0 && n > 0 && k > 0 && x2.GetDim(0) == batch && x2.GetDim(1) == k &&
           bias.GetDim(0) == batch && bias.GetDim(1) == m && bias.GetDim(2) == n && y.GetDim(0) == batch &&
           y.GetDim(1) == m && y.GetDim(2) == n;
}

bool MuonBmmScaleAddBatchAswBasicTiling::IsCapable()
{
    if (compileInfo_.npuArch != NpuArch::DAV_3510 || compileInfo_.aicNum == 0 ||
        compileInfo_.aivNum != compileInfo_.aicNum * 2 || args_.isATrans || args_.isBTrans || args_.isHf32 ||
        args_.aType != ge::DT_BF16 || args_.bType != ge::DT_BF16 || args_.cType != ge::DT_BF16 ||
        args_.aFormat != ge::FORMAT_ND || args_.bFormat != ge::FORMAT_ND || args_.outFormat != ge::FORMAT_ND ||
        batchInfo_ == nullptr || batchInfo_->batchA != batchInfo_->batchB || batchInfo_->batchA != batchInfo_->batchC ||
        !CheckTensorContract()) {
        return false;
    }

    return CheckOptionalScalar(ALPHA_INDEX, hasAlpha_) && CheckOptionalScalar(BETA_INDEX, hasBeta_);
}

ge::graphStatus MuonBmmScaleAddBatchAswBasicTiling::DoOpTiling()
{
    const ge::graphStatus status = BatchMatMulV3AswBasicTiling::DoOpTiling();
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MuonBmmScaleAddBatchAswBasicTiling::AdjustOpTiling()
{
    const ge::graphStatus status = BatchMatMulV3AswBasicTiling::AdjustOpTiling();
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }

    // The scheduler emits mL1 x nL1 tiles. Keep each tile within one base tile:
    // this BlockMmad does not split M, and its multi-N UB layout is not row-major
    // across baseN chunks as required by the Muon epilogue.
    runInfo_.stepM = 1;
    runInfo_.stepN = 1;
    runInfo_.dbL0C = 1;
    return ge::GRAPH_SUCCESS;
}

uint64_t MuonBmmScaleAddBatchAswBasicTiling::GetTilingKey() const
{
    return GET_TPL_TILING_KEY(hasAlpha_, hasBeta_);
}

} // namespace fused_matmul
} // namespace optiling
