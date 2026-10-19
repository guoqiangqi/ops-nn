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
 * \file mlp_split_dim1_concat_tiling.cpp
 * \brief MlpSplitDim1Concat tiling 实现：按行切分核任务，tilingKey 编码 dtype
 */
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include "mlp_split_dim1_concat_tiling.h"

namespace optiling {
// attr index
constexpr int SPLIT_NUM_INDEX = 0;
constexpr int SPLIT_DIM_INDEX = 1;

// some constants
constexpr int MAX_UB = 180 * 1024;
constexpr int BLOCK_INPUT_NUM = 16;

// tiling keys
constexpr uint64_t TILING_KEY_BF16 = 0;
constexpr uint64_t TILING_KEY_FP16 = 1;

template <typename T>
static inline T CeilDiv(T x, T y)
{
    return (x + y - 1) / y;
}

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    SplitDim1ConcatTilingData tiling;

    // get vec core num
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();

    const gert::Shape& input_shape = context->GetInputShape(0)->GetStorageShape();
    if (input_shape.GetDimNum() != 2) {
        OP_LOGE(context, "Dim of input is not 2");
        return ge::GRAPH_FAILED;
    }
    int64_t inputRows = input_shape.GetDim(0);
    int64_t inputCols = input_shape.GetDim(1);
    if (inputRows == 0) {
        OP_LOGE(context, "input row is 0.");
        return ge::GRAPH_FAILED;
    }
    if (inputRows < static_cast<int64_t>(coreNum)) {
        coreNum = static_cast<uint32_t>(inputRows);
    }
    auto rowSplit = CeilDiv(static_cast<uint32_t>(inputRows), coreNum);

    const gert::Shape& out_shape = context->GetOutputShape(0)->GetStorageShape();
    if (out_shape.GetDimNum() != 2) {
        OP_LOGE(context, "Dim of output is not 2");
        return ge::GRAPH_FAILED;
    }
    int64_t outRows = out_shape.GetDim(0);
    int64_t outCols = out_shape.GetDim(1);

    int64_t splitNum = *(context->GetAttrs()->GetAttrPointer<int64_t>(SPLIT_NUM_INDEX));
    if (splitNum != 2 && splitNum != 4 && splitNum != 8) {
        OP_LOGE(context, "splitNum is not in 2/4/8");
        return ge::GRAPH_FAILED;
    }
    int64_t splitDim = *(context->GetAttrs()->GetAttrPointer<int64_t>(SPLIT_DIM_INDEX));
    if (splitDim != 1) {
        OP_LOGE(context, "splitDim is not 1");
        return ge::GRAPH_FAILED;
    }

    // input & out shape check
    if (inputCols % splitNum != 0) {
        OP_LOGE(context, "inputCols(%ld) can not be divided by splitNum(%ld).", inputCols, splitNum);
        return ge::GRAPH_FAILED;
    }
    auto outColsTmp = inputCols / splitNum;
    if (outColsTmp != outCols) {
        OP_LOGE(context, "outCols not equal: %ld vs %ld.", outColsTmp, outCols);
        return ge::GRAPH_FAILED;
    }
    auto outRowsTmp = inputRows * splitNum;
    if (outRowsTmp != outRows) {
        OP_LOGE(context, "outRows not equal: %ld vs %ld.", outRowsTmp, outRows);
        return ge::GRAPH_FAILED;
    }
    if (outCols % BLOCK_INPUT_NUM != 0) {
        OP_LOGE(context, "outCols not align to 32B: %ld.", outCols);
        return ge::GRAPH_FAILED;
    }

    auto inputDtype = context->GetInputDesc(0)->GetDataType();

    // max cols check
    const int64_t maxCols = MAX_UB / static_cast<int64_t>(sizeof(uint16_t)); // bf16 and fp16 are both 2 bytes
    if (inputCols > maxCols) {
        OP_LOGE(context, "inputCols too big: %ld.", inputCols);
        return ge::GRAPH_FAILED;
    }

    // set tiling value
    tiling.set_splitNum(static_cast<uint32_t>(splitNum));
    tiling.set_splitDim(static_cast<uint32_t>(splitDim));

    tiling.set_usedCoreNum(coreNum);
    tiling.set_rowSplit(rowSplit);
    tiling.set_tailRowSplit(rowSplit - 1);
    tiling.set_remainCoreNum(rowSplit * coreNum - static_cast<uint32_t>(inputRows));
    tiling.set_formerCoreNum(coreNum - tiling.get_remainCoreNum());

    tiling.set_inputRows(static_cast<uint32_t>(inputRows));
    tiling.set_inputCols(static_cast<uint32_t>(inputCols));
    tiling.set_outputRows(static_cast<uint32_t>(outRows));
    tiling.set_outputCols(static_cast<uint32_t>(outCols));

    // tiling key
    if (inputDtype == ge::DT_BF16) {
        context->SetTilingKey(TILING_KEY_BF16);
    } else if (inputDtype == ge::DT_FLOAT16) {
        context->SetTilingKey(TILING_KEY_FP16);
    } else {
        OP_LOGE(context, "Dtype of input is not in fp16 / bf16.");
        return ge::GRAPH_FAILED;
    }

    // pure vector op, will launch the same size of vector cores as SetBlockDim does.
    context->SetBlockDim(coreNum);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MlpSplitDim1Concat).Tiling(TilingFunc);
} // namespace optiling
