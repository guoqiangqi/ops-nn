/**
* Copyright (c) 2026 Huawei Technologies Co., Ltd.
* This program is free software, you can redistribute it and/or modify it under the terms and conditions of
* CANN Open Software License Agreement Version 2.0 (the "License")
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
*/

/*!
* \file scatter_add_with_sorted_simt_tiling.cpp
* \brief scatter_add_with_sorted_simt_tiling
*/

#include "scatter_add_with_sorted_simt_tiling.h"


namespace optiling {

static constexpr int64_t SIMD_INNER_THRES = 128;
static constexpr int64_t BASE_BLOCK_ALIGN = 512;
static constexpr int64_t SINGLE_CORE_THRESHOLD = 4 * 1024;
static constexpr int64_t NUM_FOUR = 4;
static constexpr int64_t COL_TILING_THRES = 8 * 1024;

const static uint64_t SIMD_SCATTER_ADD_WITH_SORTED_KEY = 20001;
constexpr uint64_t BUFFER_NUM = 2;


bool ScatterAddWithSortedSimtTiling::IsCapable() 
{
    bool isFloat = (varDtype_ == ge::DT_FLOAT || varDtype_ == ge::DT_FLOAT16 || varDtype_ == ge::DT_BF16);
    if (context_->GetDeterministic() && !isUpdateScalar_ && isFloat) {
        isDeterminTemplate_ = 1;
    }
    bool isSimt = varShape_[1] * updatesDtypeSize_ < SIMD_INNER_THRES;
    return isSimt ;

}

void ScatterAddWithSortedSimtTiling::SetTilingData()
{
    tilingData_ = context_->GetTilingData<ScatterAddWithSortedSimdTilingData>();
    tilingData_->needCoreNum = needCoreNum_;
    tilingData_->indicesNum = indicesNum_;
    tilingData_->updatesInner = varShape_[1];

    tilingData_->updatesBufferSize = updatesBufferSize_;
    tilingData_->outBufferSize = outBufferSize_;
    tilingData_->indicesBufferSize = indicesBufferSize_;
    tilingData_->posBufferSize = posBufferSize_;

    tilingData_->coreNumInRow = coreNumInRow_;
    tilingData_->coreNumInCol = coreNumInCol_;

    tilingData_->normalCoreColNum = normalCoreColNum_;
    tilingData_->tailCoreColNum = tailCoreColNum_;
    tilingData_->normalCoreRowNum = normalCoreRowNum_;
    tilingData_->tailCoreRowNum = tailCoreRowNum_;

    tilingData_->normalCoreRowUbLoop = normalCoreRowUbLoop_;
    tilingData_->normalCoreNormalLoopRows = normalCoreNormalLoopRows_;
    tilingData_->normalCoreTailLoopRows = normalCoreTailLoopRows_;
    tilingData_->tailCoreRowUbLoop = tailCoreRowUbLoop_;
    tilingData_->tailCoreNormalLoopRows = tailCoreNormalLoopRows_;
    tilingData_->tailCoreTailLoopRows = tailCoreTailLoopRows_;

    tilingData_->normalCoreColUbLoop = normalCoreColUbLoop_;
    tilingData_->normalCoreNormalLoopCols = normalCoreNormalLoopCols_;
    tilingData_->normalCoreTailLoopCols = normalCoreTailLoopCols_;
    tilingData_->tailCoreColUbLoop = tailCoreColUbLoop_;
    tilingData_->tailCoreNormalLoopCols = tailCoreNormalLoopCols_;
    tilingData_->tailCoreTailLoopCols = tailCoreTailLoopCols_;

    return;
}


ge::graphStatus ScatterAddWithSortedSimtTiling::DoOpTiling()

{
    // if (isDeterminTemplate_) {
    // // OP_CHECK_IF(ScatterAddDeterministicTiling() != ge::GRAPH_SUCCESS,
    // //             OP_LOGE(opName, "ScatterAddDeterministicTiling fail."), return ge::GRAPH_FAILED);
    // // // SetTilingData();
    // // return ge::GRAPH_SUCCESS;
    // }

    DoBlockTiling();
    DoUBTiling();

    SetTilingData();

    return ge::GRAPH_SUCCESS;
}


uint64_t ScatterAddWithSortedSimtTiling::GetTilingKey() const
{
    return SIMD_SCATTER_ADD_WITH_SORTED_KEY;
}

ge::graphStatus ScatterAddWithSortedSimtTiling::GetWorkspaceSize()
{
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ScatterAddWithSortedSimtTiling::PostTiling()
{
    OP_LOGD(context_->GetNodeName(), "ScatterAddWithSortedSimtTiling simt PostTiling enter.");
    context_->SetBlockDim(needCoreNum_);
    context_->SetScheduleMode(1);
    return ge::GRAPH_SUCCESS;
}

void ScatterAddWithSortedSimtTiling::DumpTilingInfo()
{
    std::ostringstream info;
    info << "tilingKey: " << GetTilingKey();
    info << ", UB Size: " << ubSize_;
    info << ", needCoreNum: " << tilingData_->needCoreNum;
    info << ", indicesNum: " << tilingData_->indicesNum;
    info << ", updatesInner: " << tilingData_->updatesInner;

    info << ", updatesBufferSize: " << tilingData_->updatesBufferSize;
    info << ", outBufferSize: " << tilingData_->outBufferSize;
    info << ", indicesBufferSize: " << tilingData_->indicesBufferSize;
    info << ", posBufferSize: " << tilingData_->posBufferSize;

    info << ", coreNumInRow: " << tilingData_->coreNumInRow;
    info << ", coreNumInCol: " << tilingData_->coreNumInCol;

    info << ", normalCoreColNum: " << tilingData_->normalCoreColNum;
    info << ", normalCoreRowNum: " << tilingData_->normalCoreRowNum;
    info << ", tailCoreRowNum: " << tilingData_->tailCoreRowNum;
    
    info << ", normalCoreRowUbLoop: " << tilingData_->normalCoreRowUbLoop;
    info << ", tailCoreColNum: " << tilingData_->tailCoreColNum;
    info << ", normalCoreTailLoopRows: " << tilingData_->normalCoreTailLoopRows;
    info << ", tailCoreRowUbLoop: " << tilingData_->tailCoreRowUbLoop;
    info << ", tailCoreNormalLoopRows: " << tilingData_->tailCoreNormalLoopRows;
    info << ", tailCoreTailLoopRows: " << tilingData_->tailCoreTailLoopRows;

    info << ", normalCoreColUbLoop: " << tilingData_->normalCoreColUbLoop;
    info << ", normalCoreNormalLoopCols: " << tilingData_->normalCoreNormalLoopCols;
    info << ", normalCoreTailLoopCols: " << tilingData_->normalCoreTailLoopCols;
    info << ", tailCoreColUbLoop: " << tilingData_->tailCoreColUbLoop;
    info << ", tailCoreNormalLoopCols: " << tilingData_->tailCoreNormalLoopCols;
    info << ", tailCoreTailLoopCols: " << tilingData_->tailCoreTailLoopCols;

    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

REGISTER_TILING_TEMPLATE("ScatterAddWithSorted", ScatterAddWithSortedSimtTiling, 1);
}