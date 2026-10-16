/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mlp_gather_backward_tiling.cpp
 * \brief MlpGatherBackward tiling 实现（迁移自 mt_ops_all/training/mlp_gather_backward）
 */
#include "mlp_gather_backward_tiling.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>

// tiling keys
constexpr uint64_t TILING_KEY_BF16 = 0;
constexpr uint64_t TILING_KEY_FP16 = 1;
constexpr uint64_t TILING_KEY_FP32 = 2;

// index
constexpr int TOPK_ATTR_INDEX = 0;

// some constants
constexpr uint32_t SYS_WORKSPACE_SIZE = 16 * 1024 * 1024;
constexpr int MAX_DATA_UB = 150 * 1024;
constexpr int MAX_INDICE_UB = 34 * 1024;
constexpr int ROWS_RESIDENT_IN_UB = 1; // no reduce场景

namespace optiling {
template <typename T1, typename T2>
static T1 CeilDiv(T1 num1, T2 num2)
{
    if (num2 == 0) {
        return 0;
    }
    return (num1 + num2 - 1) / num2;
}

static ge::graphStatus Tiling4MlpGatherBackward(gert::TilingContext* context)
{
    GatherBackwardTilingData tiling;

    const gert::Shape& grady_shape = context->GetInputShape(0)->GetStorageShape();
    const gert::Shape& idx_shape = context->GetInputShape(1)->GetStorageShape();

    // check dim
    if (grady_shape.GetDimNum() != 2 || idx_shape.GetDimNum() != 1) {
        OP_LOGE(context->GetNodeName(), "Dim of inputs not right");
        return ge::GRAPH_FAILED;
    }

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();

    int64_t totalRows = grady_shape.GetDim(0);
    int64_t cols = grady_shape.GetDim(1);
    int64_t topk = *(context->GetAttrs()->GetAttrPointer<int64_t>(TOPK_ATTR_INDEX));
    if (totalRows % topk != 0) {
        OP_LOGE(context->GetNodeName(), "Rows can not be devided by topk %ld, %ld: ", totalRows, topk);
        return ge::GRAPH_FAILED;
    }

    // check shape
    int64_t outRows = totalRows / topk;
    if (outRows == 0) {
        OP_LOGE(context->GetNodeName(), "outRows is 0.");
        return ge::GRAPH_FAILED;
    }
    if (outRows < coreNum) {
        coreNum = static_cast<uint32_t>(outRows);
    }

    // 计算每批能加载的 idx 数量（受 MAX_INDICE_UB 限制）
    int64_t rowSplit = CeilDiv(totalRows, coreNum);
    int64_t maxIdxPerLoad = static_cast<int64_t>(MAX_INDICE_UB / sizeof(int32_t)); // 8704
    int64_t idxChunkSize = std::min(rowSplit, maxIdxPerLoad);
    // idxChunkSize 需要对齐到 topk * BLOCK_IDX_NUM (BLOCK_IDX_NUM = 32/4 = 8)
    int64_t alignUnit = topk * 8;
    idxChunkSize = (idxChunkSize / alignUnit) * alignUnit;
    if (idxChunkSize == 0) {
        idxChunkSize = alignUnit;
    }
    tiling.set_idxChunkSize(static_cast<uint32_t>(idxChunkSize));
    auto inputType = context->GetInputDesc(0)->GetDataType();

    // check dtype
    if (inputType == ge::DT_FLOAT && topk != 1) {
        OP_LOGE(context->GetNodeName(), "Only support topk = 1 on fp32 input case");
        return ge::GRAPH_FAILED;
    }
    // check limit
    if (topk == 1) {
        const int64_t elemSize = (inputType == ge::DT_BF16 || inputType == ge::DT_FLOAT16) ? 2 : 4;
        const int64_t MAX_COLS = MAX_DATA_UB / elemSize / ROWS_RESIDENT_IN_UB;
        if (cols > MAX_COLS) {
            OP_LOGE(context->GetNodeName(), "cols too big: %ld", cols);
            return ge::GRAPH_FAILED;
        }
    }

    tiling.set_cols(static_cast<uint32_t>(cols));
    tiling.set_topk(static_cast<uint32_t>(topk));

    tiling.set_outRowSplit(static_cast<uint32_t>(CeilDiv(outRows, coreNum)));
    tiling.set_outTailRowSplit(tiling.get_outRowSplit() - 1);
    tiling.set_outRemainCoreNum(static_cast<uint32_t>(tiling.get_outRowSplit() * coreNum - outRows));
    tiling.set_outFormerCoreNum(static_cast<uint32_t>(coreNum - tiling.get_outRemainCoreNum()));

    tiling.set_usedCoreNum(coreNum);

    // pure vector op, will launch the same size of vector cores as SetBlockDim does.
    context->SetBlockDim(coreNum);
    context->SetScheduleMode(1); // 1: batchmode模式

    // set workspsces
    size_t* workspaces = context->GetWorkspaceSizes(1);
    workspaces[0] = SYS_WORKSPACE_SIZE + totalRows * sizeof(int32_t);

    // // tiling key
    if (inputType == ge::DT_BF16) {
        context->SetTilingKey(TILING_KEY_BF16);
    } else if (inputType == ge::DT_FLOAT16) {
        context->SetTilingKey(TILING_KEY_FP16);
    } else if (inputType == ge::DT_FLOAT) {
        context->SetTilingKey(TILING_KEY_FP32);
    } else {
        OP_LOGE(context->GetNodeName(), "Dtype of input is not in fp16 / bf16 / fp32.");
        return ge::GRAPH_FAILED;
    }

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MlpGatherBackward).Tiling(Tiling4MlpGatherBackward);
} // namespace optiling
