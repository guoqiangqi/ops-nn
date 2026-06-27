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
 * \file fused_matmul_batch_asw_al1_full_load_basic_tiling.cpp
 * \brief
 */
#include "fused_matmul_batch_asw_al1_full_load_basic_tiling.h"
#include "fused_matmul_builtin_tiling_strategy.h"
#include "fused_matmul_common.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_tiling_registry.h"
#include "matmul/common/op_host/math_util.h"

namespace optiling {
namespace fused_matmul {
using namespace strategy;
MM_REGISTER_TILING_TEMPLATE(FusedMatMul, FusedMatMulBatchAswAL1FullLoadBasicTiling, DAV_3510,
                            AL1_FULL_LOAD_BASIC_INHERITED_FROM_BMMV3);
MM_REGISTER_TILING_TEMPLATE(FusedMatMul, FusedMatMulBatchAswAL1FullLoadBasicTiling, DAV_RESV,
                            AL1_FULL_LOAD_BASIC_INHERITED_FROM_BMMV3);

namespace {
bool IsAddMulX3BatchBroadcastSupported(const gert::TilingContext* context, const MatMulV3Args& args)
{
    auto x3Desc = context->GetOptionalInputDesc(INPUT_X3_IDX);
    if (x3Desc == nullptr) {
        OP_LOGD(args.opName, "FusedMatMul MatmulAct AL1 FullLoad add/mul requires x3 input");
        return false;
    }
    if (x3Desc->GetStorageFormat() != ge::FORMAT_ND) {
        OP_LOGD(args.opName, "FusedMatMul MatmulAct AL1 FullLoad add/mul only supports ND x3 format");
        return false;
    }
    auto x3ShapePtr = context->GetOptionalInputShape(INPUT_X3_IDX);
    if (x3ShapePtr == nullptr) {
        OP_LOGD(args.opName, "FusedMatMul MatmulAct add/mul requires x3 shape");
        return false;
    }
    const gert::Shape& x3Shape = x3ShapePtr->GetOriginShape();
    if (x3Shape.GetDimNum() == NUM_THREE &&
        x3Shape[0] != 1 && x3Shape[0] != static_cast<int64_t>(args.batchInfo->batchC)) {
        OP_LOGW(
            args.opName, "FusedMatMul MatmulAct AL1 FullLoad add/mul only supports x3 batch [B, M, N] or [1, M, N]");
        return false;
    }
    return true;
}
} // namespace

bool FusedMatMulBatchAswAL1FullLoadBasicTiling::IsCapable()
{
    if (!IsFusedMatMulBmmShape(context_)) {
        return false;
    }
    if (compileInfo_.npuArch == NpuArch::DAV_RESV) {
        return BatchMatMulV3AswAL1FullLoadBasicTiling::IsCapable();
    }
    auto attrs = context_->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    std::string opType = attrs->GetAttrPointer<char>(ATTR_OP_TYPE_IDX);
    if (opType == "add" || opType == "mul") {
        if (compileInfo_.aivNum != (compileInfo_.aicNum * NUM_TWO)) {
            OP_LOGW(args_.opName, "FusedMatMul MatmulAct AL1 FullLoad add/mul only supports aivNum == aicNum * 2");
            return false;
        }
        if (args_.aFormat != ge::FORMAT_ND || args_.bFormat != ge::FORMAT_ND) {
            OP_LOGD(args_.opName, "FusedMatMul MatmulAct AL1 FullLoad add/mul only supports ND format");
            return false;
        }
        if (!IsAddMulX3BatchBroadcastSupported(context_, args_)) {
            return false;
        }
    } else if (opType != "relu" && !opType.empty()) {
        return false;
    }
    return BatchMatMulV3AswAL1FullLoadBasicTiling::IsCapable();
}

uint64_t FusedMatMulBatchAswAL1FullLoadBasicTiling::GetTilingKey() const
{
    MatMulV3TilingKey tmp = MatMulV3TilingKey();
    MatMulV3TilingKey& tilingKey = tilingKeyObj == nullptr ? tmp : *tilingKeyObj;
    return tilingKey.SetTrans(args_.isATrans, args_.isBTrans)
        .SetModel(MatMulV3Model::BASIC)
        .SetBatchModel(MatMulV3BatchModel::FUSED_BATCH_MODEL)
        .SetFullLoad(MatMulV3FullLoad::A_FULL_LOAD)
        .SetL0C2Out(MatMulV3L0C2Out::ON_THE_FLY)
        .SetApiLevel(MatMulV3ApiLevel::BASIC_LEVEL)
        .GetTilingKey();
}

} // namespace fused_matmul
} // namespace optiling
