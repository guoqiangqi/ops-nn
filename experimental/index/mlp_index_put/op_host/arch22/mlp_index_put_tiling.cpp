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
 * \file mlp_index_put_tiling.cpp
 * \brief MlpIndexPut tiling 实现（迁移自 mt_ops_all/training/mlp_index_put）
 */
#include "mlp_index_put_tiling.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

// tiling keys
constexpr uint64_t TILING_KEY_0 = 0;

// param indexs
constexpr uint32_t VALUE_INDEX = 0;
constexpr uint32_t INDICES_INDEX = 1;

// some constants
constexpr int MAX_UB = 180 * 1024;
constexpr uint32_t SYS_WORKSPACE_SIZE = 16 * 1024 * 1024;
constexpr uint32_t BYTES_ALIGN = 32;

namespace optiling {
static ge::graphStatus Tiling4MlpIndexPut(gert::TilingContext* context)
{
    // step 1、get arguments info
    const gert::Shape& value_shape = context->GetInputShape(VALUE_INDEX)->GetStorageShape();
    const gert::Shape& indices_shape = context->GetInputShape(INDICES_INDEX)->GetStorageShape();
    const gert::Shape& out_shape = context->GetOutputShape(0)->GetStorageShape();

    // check dim
    if (value_shape.GetDimNum() != 2 && value_shape.GetDimNum() != 1) {
        OP_LOGE(context->GetNodeName(), "Tensor value's dim must be 1 or 2, but now is %ld.", value_shape.GetDimNum());
        return ge::GRAPH_FAILED;
    }

    if (indices_shape.GetDimNum() != 2 && indices_shape.GetDimNum() != 1) {
        OP_LOGE(context->GetNodeName(), "Tensor indices's dim must be 1 or 2, but now is %ld.",
                indices_shape.GetDimNum());
        return ge::GRAPH_FAILED;
    }

    // check size
    if (value_shape.GetDim(0) != indices_shape.GetDim(0)) {
        OP_LOGE(context->GetNodeName(), "Expect value,indices's dim[0] to be same, but now is [%ld,%ld].",
                value_shape.GetDim(0), indices_shape.GetDim(0));
        return ge::GRAPH_FAILED;
    }

    if (value_shape.GetDimNum() == 2) {
        if (value_shape.GetDim(1) != out_shape.GetDim(1)) {
            OP_LOGE(context->GetNodeName(), "Expect value,out's dim[1] to be same, but now is [%ld,%ld].",
                    value_shape.GetDim(1), out_shape.GetDim(1));
            return ge::GRAPH_FAILED;
        }
    }

    // check dtype
    auto value_dtype = context->GetInputDesc(VALUE_INDEX)->GetDataType();

    // set info
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    // uint32_t coreNum = 1; // debug
    context->SetBlockDim(coreNum);

    context->SetTilingKey(TILING_KEY_0);

    IndexPutTilingData tiling;
    const int total_rows = value_shape.GetDim(0);
    const int bytes_per_ele = (value_dtype == ge::DT_BF16 || value_dtype == ge::DT_FLOAT16) ? 2 : 4;
    int hidden_state = -1;
    if (value_shape.GetDimNum() == 2) {
        // 算子copy时，统一抽象成uint8_t，这样后续可以兼容所有的type，同时只编译一套代码
        hidden_state = value_shape.GetDim(1) * bytes_per_ele;
    } else {
        hidden_state = 1 * bytes_per_ele; // 1维case
    }

    const int64_t bytes_per_row = hidden_state;
    const int copy_times_per_row = (bytes_per_row + MAX_UB - 1) / MAX_UB;

    // printf("copy_times_per_row: %d, bytes_per_ele: %d, value_shape.GetDim(1): %d, MAX_UB: %d, bytes_per_row: %d.\n",
    //     copy_times_per_row, bytes_per_ele, value_shape.GetDim(1), MAX_UB, bytes_per_row);

    tiling.set_totalRows(total_rows);
    tiling.set_hiddenState(hidden_state);
    tiling.set_copyTimesPerRow(copy_times_per_row);
    tiling.set_usedCoreNum(coreNum);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    // set workspace
    size_t* workspaces = context->GetWorkspaceSizes(1);
    workspaces[0] = SYS_WORKSPACE_SIZE + MAX_UB;

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MlpIndexPut).Tiling(Tiling4MlpIndexPut);
} // namespace optiling
