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
 * \file batch_matmul_v3_asw_basic_tiling.cpp
 * \brief
 */

#include "batch_matmul_v3_asw_basic_tiling.h"
#include "batch_matmul_v3_tiling_strategy.h"
#include "batch_matmul_v3_common_advanced.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_tiling_registry.h"
#include "batch_matmul_v3_tiling_key.h"
#include "matmul/common/op_host/math_util_nn.h"
#include "matmul/common/op_host/log_format_util.h"

namespace optiling {
namespace batch_matmul_v3_advanced {
using namespace strategy;
using StrideIndexPairs = std::vector<std::pair<int64_t, std::pair<int64_t, int64_t>>>;
MM_REGISTER_TILING_TEMPLATE(BatchMatMulV3, BatchMatMulV3AswBasicTiling, DAV_3510, ASW_BASIC);
MM_REGISTER_TILING_TEMPLATE(BatchMatMulV3, BatchMatMulV3AswBasicTiling, DAV_9201, ASW_BASIC);
MM_REGISTER_TILING_TEMPLATE(BatchMatMulV3, BatchMatMulV3AswBasicTiling, DAV_9202, ASW_BASIC);
MM_REGISTER_TILING_TEMPLATE(BatchMatMulV3, BatchMatMulV3AswBasicTiling, DAV_RESV, ASW_BASIC); // supportMmadS8S4平台

bool BatchMatMulV3AswBasicTiling::IsCapable()
{
    bool isATransposeNonContiguous = IsInputNonContiguousTranspose(context_, 0UL);
    bool isBTransposeNonContiguous = IsInputNonContiguousTranspose(context_, 1UL);
    if (isATransposeNonContiguous != isBTransposeNonContiguous) {
        OP_LOGD(args_.opName, "ASW Basic only supports AB non-contiguous transpose.");
        return false;
    }
    bool isEqualBatch = batchInfo_->batchA0 == batchInfo_->batchB0 && batchInfo_->batchA1 == batchInfo_->batchB1 &&
                        batchInfo_->batchA2 == batchInfo_->batchB2 && batchInfo_->batchA3 == batchInfo_->batchB3;
    // 广播场景(batch子维不等)仅能由tensor api的广播模板承接，基础API模板的kernel不支持广播寻址
    bool isBothNonContiguous = isATransposeNonContiguous && isBTransposeNonContiguous;
    bool canTensorApi = !isBothNonContiguous && !args_.isAvoidTensorApi && compileInfo_.npuArch != NpuArch::DAV_RESV;
    if (!isEqualBatch && !canTensorApi) {
        return false;
    }
    isBroadcast_ = !isEqualBatch;
    if (batchInfo_->batchBias > 1UL) {
        return false;
    }
    bool isSupportType = (args_.aType == ge::DT_FLOAT16 || args_.aType == ge::DT_BF16) &&
                         (args_.bType == ge::DT_FLOAT16 || args_.bType == ge::DT_BF16) &&
                         (args_.cType == ge::DT_FLOAT16 || args_.cType == ge::DT_BF16 || args_.cType == ge::DT_FLOAT);
    if ((!isSupportType) && args_.bFormat == ge::FORMAT_FRACTAL_NZ) {
        // IsCapable 为探针层，不掌握最终结论，不做正式首报；仅调试日志并返回不匹配
        OP_LOGD(args_.opName, "mat2 is FRACTAL_NZ while dtype %s is not supported by this strategy",
                Ops::Base::ToString(args_.bType).c_str());
        return false;
    }
    return true;
}

ge::graphStatus BatchMatMulV3AswBasicTiling::DoOpTiling()
{
    MatMulV3TilingHelper::ResetBase(compileInfo_, args_, runInfo_);

    MatMulV3TilingHelper::GetRebalanceBlock(compileInfo_, args_, runInfo_, context_);
    MatMulV3TilingHelper::CalL1Tiling(compileInfo_, args_, runInfo_);

    // l1开2db后依然只使用了一半的空间，则开启4 db。该字段仅在基础api场景生效
    uint64_t abL1TensorSize = runInfo_.baseK * runInfo_.stepKa * (runInfo_.baseM + runInfo_.baseN) * args_.aDtypeSize;
    if (args_.hasBias) {
        abL1TensorSize += runInfo_.baseN * GetSizeByDataType(args_.biasType);
    }
    if (abL1TensorSize * NUM_FOUR <= compileInfo_.l1Size) {
        runInfo_.l1BufferNum = NUM_FOUR;
    } else {
        runInfo_.l1BufferNum = NUM_TWO;
    }

    // 特殊处理3D非连续场景
    if (IsInputNonContiguousTranspose(context_, 0UL) && IsInputNonContiguousTranspose(context_, 1UL)) {
        runInfo_.innerBatch = batchInfo_->batchC;
    }
    if (isBroadcast_) {
        // 广播模板下发ubDB
        runInfo_.mixInfo.ubDB = MatMulV3TilingHelper::CalcUbDB(compileInfo_, runInfo_.baseM, runInfo_.baseN);
    }
    // 确认是否切换tensor api
    CheckTensorApiSupport();
    return ge::GRAPH_SUCCESS;
}

void BatchMatMulV3AswBasicTiling::CheckTensorApiSupport()
{
    bool isBatchMatmul = strcmp(context_->GetNodeType(), "BatchMatMulV3") == 0;
    bool isNonContiguous = IsInputNonContiguousTranspose(context_, 0UL) && IsInputNonContiguousTranspose(context_, 1UL);
    // 连续场景切换tensor api实现
    apiLevel_ = (isBatchMatmul && !isNonContiguous && !args_.isAvoidTensorApi) ? MatMulV3ApiLevel::TENSOR_LEVEL :
                                                                                 MatMulV3ApiLevel::BASIC_LEVEL;
    // 1952当前只支持基础API
    if (compileInfo_.npuArch == NpuArch::DAV_RESV) {
        apiLevel_ = MatMulV3ApiLevel::BASIC_LEVEL;
    }
}

uint64_t BatchMatMulV3AswBasicTiling::GetTilingKey() const
{
    return BatchMatMulV3TilingKey()
        .SetTrans(args_.isATrans, args_.isBTrans)
        .SetModel(MatMulV3Model::BASIC)
        .SetBatchModel(apiLevel_ == MatMulV3ApiLevel::TENSOR_LEVEL ? MatMulV3BatchModel::BROADCAST_BATCH_MODEL :
                                                                     MatMulV3BatchModel::BATCH_MODEL)
        .SetApiLevel(apiLevel_)
        .GetTilingKey();
}

ge::graphStatus BatchMatMulV3AswBasicTiling::GetTilingData(TilingResult& tiling) const
{
    // 广播场景需下发A/B独立batch维，由老结构承接
    if (isBroadcast_) {
        return GetTilingDataImpl<BatchMatMulV3TilingData>(tiling);
    }
    return GetTilingDataImpl<BatchMatMulV3BasicTilingData>(tiling);
}

uint64_t BatchMatMulV3AswBasicTiling::GetNumBlocks() const { return compileInfo_.aicNum; }
} // namespace batch_matmul_v3_advanced
} // namespace optiling
