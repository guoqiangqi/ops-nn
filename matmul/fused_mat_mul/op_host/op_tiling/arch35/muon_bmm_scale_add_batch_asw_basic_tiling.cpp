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
#include "fused_matmul_common.h"
#include "fused_matmul_builtin_tiling_strategy.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_compile_info_advanced.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_tiling_cfg.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_tiling_registry.h"
#include "register/op_def_registry.h"

#include <string>

namespace optiling {
namespace fused_matmul {
namespace {

constexpr size_t X1_INDEX = 0;
constexpr size_t X2_INDEX = 1;
constexpr size_t BIAS_INDEX = 2;
constexpr size_t X3_INDEX = INPUT_X3_IDX;
constexpr size_t ALPHA_INDEX = INPUT_ALPHA_IDX;
constexpr size_t BETA_INDEX = INPUT_BETA_IDX;
constexpr size_t Y_INDEX = 0;
constexpr size_t EXPECTED_RANK = 3;

bool IsBf16NdInput(const gert::TilingContext* context, size_t index)
{
    const auto* desc = index == X1_INDEX || index == X2_INDEX ? context->GetInputDesc(index) :
                                                               context->GetOptionalInputDesc(index);
    return desc != nullptr && desc->GetDataType() == ge::DT_BF16 && desc->GetStorageFormat() == ge::FORMAT_ND;
}

} // namespace

bool MuonBmmScaleAddBatchAswBasicTiling::CheckRequiredScalar(size_t index) const
{
    const auto* desc = context_->GetOptionalInputDesc(index);
    const auto* shape = context_->GetOptionalInputShape(index);
    if (desc == nullptr || shape == nullptr || desc->GetDataType() != ge::DT_FLOAT ||
        desc->GetStorageFormat() != ge::FORMAT_ND) {
        return false;
    }
    return shape->GetOriginShape().GetShapeSize() == 1;
}

bool MuonBmmScaleAddBatchAswBasicTiling::CheckTensorContract() const
{
    const auto* x1Shape = context_->GetInputShape(X1_INDEX);
    const auto* x2Shape = context_->GetInputShape(X2_INDEX);
    const auto* biasShape = context_->GetOptionalInputShape(BIAS_INDEX);
    const auto* x3Shape = context_->GetOptionalInputShape(X3_INDEX);
    const auto* yShape = context_->GetOutputShape(Y_INDEX);
    const auto* yDesc = context_->GetOutputDesc(Y_INDEX);
    if (x1Shape == nullptr || x2Shape == nullptr || x3Shape == nullptr || yShape == nullptr || yDesc == nullptr ||
        !IsBf16NdInput(context_, X1_INDEX) || !IsBf16NdInput(context_, X2_INDEX) ||
        !IsBf16NdInput(context_, X3_INDEX) || yDesc->GetDataType() != ge::DT_BF16 ||
        yDesc->GetStorageFormat() != ge::FORMAT_ND || biasShape != nullptr) {
        return false;
    }

    const auto x1 = x1Shape->GetOriginShape();
    const auto x2 = x2Shape->GetOriginShape();
    const auto x3 = x3Shape->GetOriginShape();
    const auto y = yShape->GetOriginShape();
    if (x1.GetDimNum() != EXPECTED_RANK || x2.GetDimNum() != EXPECTED_RANK ||
        x3.GetDimNum() != EXPECTED_RANK || y.GetDimNum() != EXPECTED_RANK) {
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

    return CheckRequiredScalar(ALPHA_INDEX) && CheckRequiredScalar(BETA_INDEX);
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
    return GET_TPL_TILING_KEY(
        MAT_MUL_BASIC_LEVEL, F_NO_TRANS, MAT_MUL_FOR_FUSED_BATCH, MAT_MUL_BASIC, MAT_MUL_NO_FULL_LOAD,
        MAT_MUL_1V2_ND_ALIG_FIXPIPE, F_OPTYPE_FUSED_MATMUL_V2, F_INNER_PRECISE_HIGH_PERFORMANCE);
}

ge::graphStatus FusedMatMulV2TilingFunc(gert::TilingContext* context)
{
    OP_TILING_CHECK(context == nullptr, CUBE_INNER_ERR_REPORT("FusedMatMul", "context is null"),
                    return ge::GRAPH_FAILED);

    const auto* attrs = context->GetAttrs();
    if (attrs == nullptr || attrs->GetAttrPointer<char>(ATTR_OP_TYPE_IDX) == nullptr ||
        std::string(attrs->GetAttrPointer<char>(ATTR_OP_TYPE_IDX)) != FUSED_MATMUL_V2_OP_TYPE) {
        return ge::GRAPH_PARAM_INVALID;
    }

    const auto* x1Shape = context->GetInputShape(X1_INDEX);
    const auto* x2Shape = context->GetInputShape(X2_INDEX);
    const auto* biasShape = context->GetOptionalInputShape(BIAS_INDEX);
    const auto* x3Shape = context->GetOptionalInputShape(X3_INDEX);
    const auto* yShape = context->GetOutputShape(Y_INDEX);
    const auto* x1Desc = context->GetInputDesc(X1_INDEX);
    const auto* x2Desc = context->GetInputDesc(X2_INDEX);
    const auto* x3Desc = context->GetOptionalInputDesc(X3_INDEX);
    const auto* yDesc = context->GetOutputDesc(Y_INDEX);
    if (x1Shape == nullptr || x2Shape == nullptr || x3Shape == nullptr || yShape == nullptr ||
        x1Desc == nullptr || x2Desc == nullptr || x3Desc == nullptr || yDesc == nullptr || biasShape != nullptr) {
        return ge::GRAPH_FAILED;
    }

    OP_TILING_CHECK(context->GetOptionalInputDesc(ALPHA_INDEX) == nullptr ||
                        context->GetOptionalInputShape(ALPHA_INDEX) == nullptr ||
                        context->GetOptionalInputDesc(BETA_INDEX) == nullptr ||
                        context->GetOptionalInputShape(BETA_INDEX) == nullptr,
                    CUBE_INNER_ERR_REPORT("FusedMatMul", "fused_matmul_v2 requires non-null alpha and beta"),
                    return ge::GRAPH_FAILED);

    const auto x1 = x1Shape->GetOriginShape();
    const auto x2 = x2Shape->GetOriginShape();
    const auto x3 = x3Shape->GetOriginShape();
    const auto y = yShape->GetOriginShape();
    if (x1.GetDimNum() != EXPECTED_RANK || x2.GetDimNum() != EXPECTED_RANK ||
        x3.GetDimNum() != EXPECTED_RANK || y.GetDimNum() != EXPECTED_RANK ||
        x1.GetDim(0) != x2.GetDim(0) || x1.GetDim(2) != x2.GetDim(1) || x3.GetDim(0) != x1.GetDim(0) ||
        x3.GetDim(1) != x1.GetDim(1) || x3.GetDim(2) != x2.GetDim(2) || y.GetDim(0) != x1.GetDim(0) ||
        y.GetDim(1) != x1.GetDim(1) || y.GetDim(2) != x2.GetDim(2)) {
        return ge::GRAPH_FAILED;
    }

    if (attrs->GetAttrPointer<bool>(ATTR_TRANS_X1_IDX) == nullptr ||
        attrs->GetAttrPointer<bool>(ATTR_TRANS_X2_IDX) == nullptr ||
        attrs->GetAttrPointer<bool>(ATTR_ENABLE_HF32_IDX) == nullptr ||
        *attrs->GetAttrPointer<bool>(ATTR_TRANS_X1_IDX) || *attrs->GetAttrPointer<bool>(ATTR_TRANS_X2_IDX) ||
        *attrs->GetAttrPointer<bool>(ATTR_ENABLE_HF32_IDX)) {
        return ge::GRAPH_FAILED;
    }

    const auto* compileInfo = reinterpret_cast<const MatmulV3CompileInfo*>(context->GetCompileInfo());
    if (compileInfo == nullptr || compileInfo->npuArch != NpuArch::DAV_3510) {
        return ge::GRAPH_FAILED;
    }

    MatMulV3Args args;
    args.opName = context->GetNodeName();
    args.aType = x1Desc->GetDataType();
    args.bType = x2Desc->GetDataType();
    args.cType = yDesc->GetDataType();
    args.biasType = x3Desc->GetDataType();
    args.aFormat = ge::FORMAT_ND;
    args.bFormat = ge::FORMAT_ND;
    args.outFormat = ge::FORMAT_ND;
    args.aDtypeSize = ge::GetSizeByDataType(args.aType);
    args.bDtypeSize = ge::GetSizeByDataType(args.bType);
    args.mValue = static_cast<uint64_t>(x1.GetDim(1));
    args.kValue = static_cast<uint64_t>(x1.GetDim(2));
    args.nValue = static_cast<uint64_t>(x2.GetDim(2));
    args.mOriValue = args.mValue;
    args.nOriValue = args.nValue;
    args.isATrans = false;
    args.isBTrans = false;
    args.isHf32 = false;
    args.hasBias = false;
    args.hasX3Input = false;
    args.isAvoidTensorApi = true;

    MatMulV3BatchInfo batchInfo;
    batchInfo.batchA = static_cast<uint64_t>(x1.GetDim(0));
    batchInfo.batchB = static_cast<uint64_t>(x2.GetDim(0));
    batchInfo.batchC = static_cast<uint64_t>(y.GetDim(0));
    batchInfo.batchA3 = batchInfo.batchA;
    batchInfo.batchB3 = batchInfo.batchB;
    batchInfo.batchC3 = batchInfo.batchC;
    batchInfo.batchBias = 1;
    args.batchInfo = &batchInfo;

    MatMulTilingCfg tilingCfg(false, context->GetCompileInfo(), &args);
    MuonBmmScaleAddBatchAswBasicTiling tiling(context, tilingCfg);
    return tiling.DoTiling();
}

} // namespace fused_matmul

} // namespace optiling
