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
 * \file normalize_bbox_regbase_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "tiling/tiling_api.h"
#include "register/tilingdata_base.h"
#include "util/math_util.h"
#include "op_host/tiling_base.h"
#include "op_host/tiling_key.h"
#include "normalize_bbox_tiling.h"
#include "normalize_bbox_regbase_tiling.h"

namespace optiling {
static constexpr uint64_t BLOCK_SIZE = 32;
static constexpr uint64_t VREPEAT_SIZE = 256;
static constexpr uint64_t UB_RESERVE = 32 * 1024; // Div reserved UB + queue metadata margin
static constexpr uint64_t MAX_TILE_LEN = 8192;
static constexpr uint64_t INPUT_BOXES = 0;
static constexpr uint64_t INPUT_SHAPE_HW = 1;
static constexpr uint64_t ATTR_REVERSED_BOX = 0;
static constexpr uint64_t BOXES_RANK_MIN = 2; // dim0=batch, coord=4; 中间维可空(num=1)
static constexpr uint64_t BOXES_RANK_MAX = 8; // ND 上限
static constexpr uint64_t SHAPE_HW_RANK = 2;
static constexpr int64_t SHAPE_HW_DIM1 = 3;
static constexpr int64_t COORD_NUM = 4;

bool NormalizeBBoxTilingForRegbase::IsCapable() { return true; }

// 1. platform info
ge::graphStatus NormalizeBBoxTilingForRegbase::GetPlatformInfo()
{
    OP_LOGD(opName_, "NormalizeBBoxTilingForRegbase GetPlatformInfo.");
    auto compileInfo = static_cast<const NormalizeBBoxCompileInfo*>(context_->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context_, compileInfo);
    totalCoreNum_ = static_cast<uint64_t>(compileInfo->totalCoreNum);
    ubSize_ = compileInfo->ubSizePlatForm;
    OP_CHECK_IF((totalCoreNum_ == 0 || ubSize_ == 0),
                OP_LOGE(opName_, "invalid platform info: coreNum=%lu ubSize=%lu.", totalCoreNum_, ubSize_),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 2. shape / attr info + validation
ge::graphStatus NormalizeBBoxTilingForRegbase::GetShapeAttrsInfo()
{
    OP_LOGD(opName_, "NormalizeBBoxTilingForRegbase GetShapeAttrsInfo.");
    const gert::StorageShape* boxesShape = context_->GetInputShape(INPUT_BOXES);
    OP_CHECK_NULL_WITH_CONTEXT(context_, boxesShape);
    const gert::StorageShape* shapeHwShape = context_->GetInputShape(INPUT_SHAPE_HW);
    OP_CHECK_NULL_WITH_CONTEXT(context_, shapeHwShape);
    auto boxesDesc = context_->GetInputDesc(INPUT_BOXES);
    OP_CHECK_NULL_WITH_CONTEXT(context_, boxesDesc);

    boxesDType_ = boxesDesc->GetDataType();
    OP_CHECK_IF((boxesDType_ != ge::DT_FLOAT16 && boxesDType_ != ge::DT_FLOAT && boxesDType_ != ge::DT_BF16),
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(opName_, "boxes", Ops::Base::ToString(boxesDType_),
                                                      "only fp16/fp32/bf16 supported"),
                return ge::GRAPH_FAILED);
    boxesDtypeSize_ = ge::GetSizeByDataType(boxesDType_);

    // reversed_box attribute (optional, default false)
    auto attrs = context_->GetAttrs();
    reversedBox_ = false;
    if (attrs != nullptr) {
        const bool* reversedPtr = attrs->GetAttrPointer<bool>(ATTR_REVERSED_BOX);
        if (reversedPtr != nullptr) {
            reversedBox_ = *reversedPtr;
        }
    }

    const gert::Shape& boxesGeShape = boxesShape->GetStorageShape();
    const gert::Shape& shapeHwGeShape = shapeHwShape->GetStorageShape();

    // rank(boxes) in [2, 8]: dim0=batch, coord=4 anchored at last dim (normal) / dim1 (reversed),
    // all remaining middle dims flatten into num. rank==3 is the special case (num = single dim).
    const uint64_t boxesRank = static_cast<uint64_t>(boxesGeShape.GetDimNum());
    OP_CHECK_IF((boxesRank < BOXES_RANK_MIN || boxesRank > BOXES_RANK_MAX),
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(opName_, "boxes", std::to_string(boxesRank) + "D",
                                                         "rank must be in [2, 8]"),
                return ge::GRAPH_FAILED);
    // rank(shape_hw) == 2 && shape_hw[1] == 3
    OP_CHECK_IF((shapeHwGeShape.GetDimNum() != SHAPE_HW_RANK || shapeHwGeShape.GetDim(1) != SHAPE_HW_DIM1),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    opName_, "shape_hw",
                    std::to_string(shapeHwGeShape.GetDimNum()) + "D, dim1=" + std::to_string(shapeHwGeShape.GetDim(1)),
                    "shape_hw must be 2-D and dim1 must be 3"),
                return ge::GRAPH_FAILED);
    // batch consistency
    OP_CHECK_IF(
        (boxesGeShape.GetDim(0) != shapeHwGeShape.GetDim(0)),
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(opName_, "boxes, shape_hw",
                                               "boxes.batch=" + std::to_string(boxesGeShape.GetDim(0)) +
                                                   ", shape_hw.batch=" + std::to_string(shapeHwGeShape.GetDim(0)),
                                               "boxes.batch must equal shape_hw.batch"),
        return ge::GRAPH_FAILED);
    // batch must be non-negative (guard against UNKNOWN_DIM = -1 passing the equality check)
    OP_CHECK_IF(
        (boxesGeShape.GetDim(0) < 0),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName_, "boxes", "dim0=" + std::to_string(boxesGeShape.GetDim(0)),
                                              "boxes dim0 (batch) must be non-negative"),
        return ge::GRAPH_FAILED);
    // coordinate dim == 4 + num = product of middle dims (layout-dependent)
    uint64_t num = 1;
    if (reversedBox_) {
        // (batch, 4, d2, ..., d(rank-1)): coord at dim1, num = product of dim2..rank-1
        OP_CHECK_IF(
            (boxesGeShape.GetDim(1) != COORD_NUM),
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName_, "boxes", "dim1=" + std::to_string(boxesGeShape.GetDim(1)),
                                                  "boxes dim1 must be 4 when reversedBox=true"),
            return ge::GRAPH_FAILED);
        for (uint64_t i = 2; i < boxesRank; i++) {
            int64_t dimVal = boxesGeShape.GetDim(i);
            OP_CHECK_IF(dimVal < 0,
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                            opName_, "boxes", "dim[" + std::to_string(i) + "]=" + std::to_string(dimVal),
                            "boxes dims must be non-negative"),
                        return ge::GRAPH_FAILED);
            num *= static_cast<uint64_t>(dimVal);
        }
    } else {
        // (batch, d1, ..., d(rank-2), 4): coord at last dim, num = product of dim1..rank-2
        OP_CHECK_IF((boxesGeShape.GetDim(boxesRank - 1) != COORD_NUM),
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        opName_, "boxes", "last_dim=" + std::to_string(boxesGeShape.GetDim(boxesRank - 1)),
                        "boxes last dimension must be 4"),
                    return ge::GRAPH_FAILED);
        for (uint64_t i = 1; i + 1 < boxesRank; i++) {
            int64_t dimVal = boxesGeShape.GetDim(i);
            OP_CHECK_IF(dimVal < 0,
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                            opName_, "boxes", "dim[" + std::to_string(i) + "]=" + std::to_string(dimVal),
                            "boxes dims must be non-negative"),
                        return ge::GRAPH_FAILED);
            num *= static_cast<uint64_t>(dimVal);
        }
    }

    tilingData_.batch = static_cast<uint64_t>(boxesGeShape.GetDim(0));
    tilingData_.coordNum = COORD_NUM;
    tilingData_.num = num;
    return ge::GRAPH_SUCCESS;
}

// 3. data split
ge::graphStatus NormalizeBBoxTilingForRegbase::DoOpTiling()
{
    OP_LOGD(opName_, "NormalizeBBoxTilingForRegbase DoOpTiling.");
    uint64_t batch = tilingData_.batch;
    uint64_t num = tilingData_.num;

    // tileLen from UB budget, aligned to a vector repeat (divisor mask consistency), capped.
    // UB buffer factor (in units of sizeof(T)):
    //   in(2) + out(2) + divisor + compute
    //   fp16/fp32 (CompT==T):      normal=5, reversed=6
    //   bf16     (CompT==float,2xT): normal=8, reversed=10
    bool isBf16 = (boxesDType_ == ge::DT_BF16);
    uint64_t compRatio = isBf16 ? 2 : 1;
    uint64_t divisorBlocks = reversedBox_ ? 2 : 1;
    uint64_t ubBufFactor = 2 + 2 + divisorBlocks * compRatio + (isBf16 ? compRatio : 0);
    uint64_t blockAlignElems = VREPEAT_SIZE / boxesDtypeSize_; // 128(fp16)/64(fp32)
    uint64_t tileLen = 0;
    if (ubSize_ > UB_RESERVE) {
        tileLen = (ubSize_ - UB_RESERVE) / (ubBufFactor * boxesDtypeSize_);
    }
    tileLen = tileLen / blockAlignElems * blockAlignElems; // floor-align to repeat
    if (tileLen > MAX_TILE_LEN) {
        tileLen = MAX_TILE_LEN;
    }
    if (tileLen < blockAlignElems) {
        tileLen = blockAlignElems;
    }
    tilingData_.tileLen = tileLen;

    // defaults
    tilingData_.splitMode = 0;
    tilingData_.usedCoreNum = 1;
    tilingData_.batchPerCore = 0;
    tilingData_.tailBatchNum = 0;
    tilingData_.bigCoreNum = 0;
    tilingData_.numPerCore = 0;
    tilingData_.tailNumCore = 0;
    tilingData_.numBigCore = 0;

    if (batch == 0 || num == 0) {
        // empty tensor: fast return path (kernel processes 0 elements)
        blockDim_ = 1;
        tilingData_.usedCoreNum = 1;
        tilingData_.splitMode = (batch > 1) ? 1 : 0;
        return ge::GRAPH_SUCCESS;
    }

    if (batch > 1) {
        // split by batch
        tilingData_.splitMode = 1;
        uint64_t usedCoreNum = std::min(batch, totalCoreNum_);
        uint64_t batchPerCore = Ops::Base::CeilDiv(batch, usedCoreNum);
        // front bigCoreNum cores handle batchPerCore, rest handle (batchPerCore-1)
        uint64_t bigCoreNum = batch - usedCoreNum * (batchPerCore - 1);
        tilingData_.usedCoreNum = usedCoreNum;
        tilingData_.batchPerCore = batchPerCore;
        tilingData_.tailBatchNum = batchPerCore - 1;
        tilingData_.bigCoreNum = bigCoreNum;
        blockDim_ = usedCoreNum;
    } else {
        // batch == 1: split by num.
        // Segment boundaries are aligned to blockAlign (32B, design §5.4) so every core's
        // DataCopyPad start offset is 32B-aligned. front-full / tail-last model: all cores
        // handle numPerCore frames; the last core's count is clamped in-kernel (numStart+cnt>num).
        tilingData_.splitMode = 0;
        // frames per 32B block: normal -> 32/(coordNum*dsize); reversed row -> 32/dsize
        uint64_t alignFrames = reversedBox_ ? (BLOCK_SIZE / boxesDtypeSize_) :
                                              (BLOCK_SIZE / (COORD_NUM * boxesDtypeSize_));
        if (alignFrames == 0) {
            alignFrames = 1;
        }
        uint64_t perCoreRaw = Ops::Base::CeilDiv(num, totalCoreNum_);
        uint64_t numPerCore = Ops::Base::CeilDiv(perCoreRaw, alignFrames) * alignFrames; // align up
        uint64_t usedCoreNum = Ops::Base::CeilDiv(num, numPerCore);
        tilingData_.usedCoreNum = usedCoreNum;
        tilingData_.numPerCore = numPerCore;
        tilingData_.tailNumCore = numPerCore; // unused in front-full model; last core clamped in-kernel
        tilingData_.numBigCore = usedCoreNum; // all cores are "big"; last core count clamped in-kernel
        blockDim_ = usedCoreNum;
    }
    return ge::GRAPH_SUCCESS;
}

// 4. high-level api tiling (none)
ge::graphStatus NormalizeBBoxTilingForRegbase::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

// 5. tiling key (dtype driven by DTYPE_BOXES compile axis; reversedBox via TPL)
uint64_t NormalizeBBoxTilingForRegbase::GetTilingKey() const
{
    uint64_t tilingKey = GET_TPL_TILING_KEY(reversedBox_);
    OP_LOGD(opName_, "tilingKey=%lu reversedBox=%d.", tilingKey, static_cast<int>(reversedBox_));
    return tilingKey;
}

// 6. workspace
ge::graphStatus NormalizeBBoxTilingForRegbase::GetWorkspaceSize()
{
    workspaceSize_ = 0;
    return ge::GRAPH_SUCCESS;
}

// 7. save tiling data
ge::graphStatus NormalizeBBoxTilingForRegbase::PostTiling()
{
    OP_LOGD(opName_, "NormalizeBBoxTilingForRegbase PostTiling.");
    PrintTilingData();

    auto workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = workspaceSize_;

    auto res = context_->SetBlockDim(static_cast<uint32_t>(blockDim_));
    OP_CHECK_IF((res != ge::GRAPH_SUCCESS), OP_LOGE(opName_, "SetBlockDim failed."), return ge::GRAPH_FAILED);
    res = context_->SetLocalMemorySize(ubSize_);
    OP_CHECK_IF((res != ge::GRAPH_SUCCESS), OP_LOGE(opName_, "SetLocalMemorySize failed."), return ge::GRAPH_FAILED);

    errno_t ret = memcpy_s(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity(),
                           &tilingData_, sizeof(::NormalizeBBoxTilingData));
    OP_CHECK_IF((ret != EOK), OP_LOGE(opName_, "memcpy_s tiling data failed, ret=%d.", ret), return ge::GRAPH_FAILED);
    context_->GetRawTilingData()->SetDataSize(sizeof(::NormalizeBBoxTilingData));
    return ge::GRAPH_SUCCESS;
}

void NormalizeBBoxTilingForRegbase::PrintTilingData()
{
    OP_LOGD(opName_, "batch=%lu num=%lu coordNum=%lu splitMode=%lu usedCoreNum=%lu.", tilingData_.batch,
            tilingData_.num, tilingData_.coordNum, tilingData_.splitMode, tilingData_.usedCoreNum);
    OP_LOGD(opName_, "batchPerCore=%lu tailBatchNum=%lu bigCoreNum=%lu.", tilingData_.batchPerCore,
            tilingData_.tailBatchNum, tilingData_.bigCoreNum);
    OP_LOGD(opName_, "numPerCore=%lu tailNumCore=%lu numBigCore=%lu tileLen=%lu.", tilingData_.numPerCore,
            tilingData_.tailNumCore, tilingData_.numBigCore, tilingData_.tileLen);
}

} // namespace optiling
