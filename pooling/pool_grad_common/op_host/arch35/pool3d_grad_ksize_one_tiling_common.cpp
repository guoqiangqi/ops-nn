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
 * \file pool3d_grad_ksize_one_tiling_common.cpp
 * \brief MaxPool3DGrad ksize=1 公共 tiling 实现 (NCDHW)。
 */

#include "pool3d_grad_ksize_one_tiling_common.h"

#include <algorithm>

#include "op_common/op_host/util/platform_util.h"
#include "util/math_util.h"

namespace optiling {
using namespace Pool3DGradNameSpace;

static constexpr int64_t UB_RESVERVED_SIZE = 1024;
static constexpr int64_t DOUBLE_BUFFER = 2;
static constexpr int64_t FLOAT32_SIZE = 4;
static constexpr int64_t FLOAT16_SIZE = 2;
static constexpr int64_t MIN_BYTES_PER_CORE = 2048;

static int64_t GetDtypeSize(ge::DataType dtype) { return dtype == ge::DT_FLOAT ? FLOAT32_SIZE : FLOAT16_SIZE; }

uint64_t Pool3DGradKsizeOneCommonTiling::GetTilingKey() const
{
    uint32_t idxDtype = TPL_INT32;
    uint32_t isSimt = 0;
    uint32_t isChannelLast = 0;
    uint32_t isCheckRange = 0;
    uint32_t useINT64Index = 0;
    uint32_t isKsizeOne = 1;
    return GET_TPL_TILING_KEY(idxDtype, isSimt, isChannelLast, isCheckRange, useINT64Index, isKsizeOne);
}

ge::graphStatus Pool3DGradKsizeOneCommonTiling::DoOpTiling(gert::TilingContext* context, int64_t ubSize,
                                                           int64_t coreNum)
{
    Pool3DGradNameSpace::MaxPool3DGradKsizeOneTilingData*
        tilingData = context->GetTilingData<Pool3DGradNameSpace::MaxPool3DGradKsizeOneTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tilingData);

    int64_t dtypeSize = GetDtypeSize(inputData_->inputDtype);
    int64_t ubBlockSize = Ops::Base::GetUbBlockSize(context);
    int64_t ubBlockElems = ubBlockSize / dtypeSize;

    bool isIdentity = (inputData_->dStride == 1 && inputData_->hStride == 1 && inputData_->wStride == 1);

    tilingData->isIdentity = isIdentity ? 1 : 0;
    tilingData->ncTotal = inputData_->nX * inputData_->cX;
    tilingData->dOut = inputData_->dGrad;
    tilingData->hOut = inputData_->hGrad;
    tilingData->wOut = inputData_->wGrad;
    tilingData->dIn = inputData_->dX;
    tilingData->hIn = inputData_->hX;
    tilingData->wIn = inputData_->wX;
    tilingData->sD = inputData_->dStride;
    tilingData->sH = inputData_->hStride;
    tilingData->sW = inputData_->wStride;

    if (isIdentity) {
        int64_t totalElements = inputData_->gradShapeSize;
        // 单队列(inQue)双缓冲, 共 2 份 ubBufferSize
        int64_t availableUbElems = (ubSize - UB_RESVERVED_SIZE) / dtypeSize / DOUBLE_BUFFER;
        availableUbElems -= ubBlockElems;
        int64_t minElemsPerCore = MIN_BYTES_PER_CORE / dtypeSize;
        minElemsPerCore = std::max(int64_t(1), minElemsPerCore);
        usedCoreNum_ = std::min(coreNum, std::max(int64_t(1), totalElements / minElemsPerCore));
        int64_t elementsPerCore = totalElements / usedCoreNum_;
        int64_t tailCoreElements = totalElements - elementsPerCore * usedCoreNum_;
        int64_t ubElements = std::min(elementsPerCore + 1, availableUbElems);
        int64_t ubBufferSize = Ops::Base::CeilAlign(std::max(ubElements, minElemsPerCore), ubBlockElems);

        tilingData->usedCoreNum = usedCoreNum_;
        tilingData->ubBufferSize = ubBufferSize;
        tilingData->elementsPerCore = elementsPerCore;
        tilingData->tailCoreElements = tailCoreElements;
        tilingData->totalElements = totalElements;
    } else {
        // 遍历 y 的所有输入行(含 stride 间隙行), 保证非网格位置被正确置零
        int64_t rowTaskTotal = inputData_->nX * inputData_->cX * inputData_->dX * inputData_->hX;
        // grad 缓冲填满 UB(与 y 块各占一半, 双缓冲), w 过大时拆 w 分多次读
        int64_t vlT1 = Ops::Base::GetVRegSize(context) / dtypeSize;
        int64_t availableUbBytes = ubSize - UB_RESVERVED_SIZE;

        int64_t gradRowBufElems = availableUbBytes / (dtypeSize * DOUBLE_BUFFER) / 2;
        gradRowBufElems = std::max(vlT1, gradRowBufElems);
        gradRowBufElems = Ops::Base::CeilAlign(gradRowBufElems, ubBlockElems);

        // y 块占另一半 UB: rowsPerBlock 行 × wInner 列(W 切片, 对齐 stride)
        int64_t yBufElems = gradRowBufElems;
        int64_t wInner = std::min(inputData_->wX, yBufElems);
        if (wInner >= inputData_->wStride) {
            wInner = (wInner / inputData_->wStride) * inputData_->wStride;
        }
        // 输出列数 wOutSlice = wInner/wStride 需为 ubBlockElems(32字节)的倍数,
        // 否则 LoadGrad2D 逐行读时 DataCopyPad 会把每行补齐到 32 字节, grad 数据带 padding 导致 scatter 错位
        int64_t wAlign = inputData_->wStride * ubBlockElems;
        if (wInner >= wAlign) {
            wInner = (wInner / wAlign) * wAlign;
        }
        int64_t outRowBufElems = Ops::Base::CeilAlign(wInner, ubBlockElems);
        // 一个 y 块受 UB 预算约束, 最多容纳 maxRowsPerBlock 行
        int64_t maxRowsPerBlock = std::max(int64_t(1), yBufElems / outRowBufElems);

        // 打包维度: W 拆 / H·W / D·H·W / NC·D·H·W, 据此对齐 block 边界
        int64_t alignRows = 1;
        if (inputData_->wGrad < vlT1) {
            if (inputData_->hGrad * inputData_->wGrad >= vlT1) {
                alignRows = 1; // H·W 打包, 无需对齐
            } else if (inputData_->dGrad > 1) {
                alignRows = inputData_->hX; // D·H·W 打包, 对齐 d-slice
            } else if (inputData_->nX * inputData_->cX > 1) {
                alignRows = inputData_->dX * inputData_->hX; // NC·D·H·W 打包, 对齐 nc
            }
        }
        // 一个 y 块若连一个打包组都放不下, 退化为逐行(不打包)
        if (alignRows > maxRowsPerBlock) {
            alignRows = 1;
        }

        // 按打包组(alignRows 行)为单位分核, 保证每核区间与 block 边界都对齐且总和等于 rowTaskTotal
        int64_t totalGroups = rowTaskTotal / alignRows;
        usedCoreNum_ = std::max(int64_t(1), std::min(coreNum, totalGroups));
        int64_t groupsPerCore = totalGroups / usedCoreNum_;
        int64_t tailGroups = totalGroups - groupsPerCore * usedCoreNum_;
        int64_t rowTaskPerCore = groupsPerCore * alignRows;
        int64_t rowTaskTail = tailGroups; // 前 tailGroups 个核各多处理 alignRows 行

        // 每块行数对齐到打包组, 且不超过 UB 预算与每核任务量
        int64_t rowsPerBlock = (maxRowsPerBlock / alignRows) * alignRows;
        rowsPerBlock = std::max(alignRows, rowsPerBlock);
        rowsPerBlock = std::min(rowsPerBlock, rowTaskPerCore);

        // fp16 索引为 uint16(int16 中间量), 块内元素数需 < 32768 避免溢出
        if (dtypeSize == FLOAT16_SIZE) {
            int64_t maxElems = 32767 / outRowBufElems;
            rowsPerBlock = std::min(rowsPerBlock, maxElems);
            rowsPerBlock = std::max(int64_t(1), rowsPerBlock);
        }

        tilingData->usedCoreNum = usedCoreNum_;
        tilingData->rowTaskTotal = rowTaskTotal;
        tilingData->rowTaskPerCore = rowTaskPerCore;
        tilingData->rowTaskTail = rowTaskTail;
        tilingData->alignRows = alignRows;
        tilingData->gradRowBufElems = gradRowBufElems;
        tilingData->outRowBufElems = outRowBufElems;
        tilingData->rowsPerBlock = rowsPerBlock;
        tilingData->wInner = wInner;
    }

    OP_LOGD(context, "MaxPool3DGradKsizeOne tiling: isIdentity=%ld usedCoreNum=%ld", tilingData->isIdentity,
            tilingData->usedCoreNum);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Pool3DGradKsizeOneCommonTiling::PostTiling(gert::TilingContext* context)
{
    context->SetBlockDim(usedCoreNum_);
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling
