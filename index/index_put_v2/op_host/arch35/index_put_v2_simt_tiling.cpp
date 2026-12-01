/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include "op_common/op_host/util/const_util.h"
#include "op_host/tiling_templates_registry.h"
#include "util/math_util.h"
#include "../../../index/op_host/arch35/index_tiling.h"
#include "../../op_kernel/arch35/index_put_v2_tiling_key.h"
#include "index_put_v2_tiling_common.h"

namespace optiling {
namespace {
constexpr size_t INDEXED_SIZES_IDX = 2;
constexpr size_t INDICES_IDX = 4;
constexpr size_t MAX_DIM = 8;
constexpr uint64_t DCACHE_SIZE = 128 * 1024;
#ifdef DAVID_FPGA
constexpr uint64_t MAX_THREAD = 128;
#else
constexpr uint64_t MAX_THREAD = 512;
#endif

// IndexPutV2 reads values and writes self. Both element offsets must align to
// the promoted width; modulo in element units also avoids byte-count overflow.
uint64_t GetPromotionFactor(uint64_t lastDim, uint64_t elementBytes, uint64_t selfOffset, uint64_t valuesOffset)
{
    for (uint64_t width : {16UL, 8UL, 4UL, 2UL}) {
        if (elementBytes >= width) {
            continue;
        }
        const uint64_t factor = width / elementBytes;
        if (lastDim % factor == 0 && selfOffset % factor == 0 && valuesOffset % factor == 0) {
            return factor;
        }
    }
    return 1;
}
} // namespace

// Keep IndexPutV2's view/alignment policy local while reusing Index's kernel ABI.
class IndexPutV2SimtTiling : public IndexTilingCommon {
public:
    explicit IndexPutV2SimtTiling(gert::TilingContext* context) : IndexTilingCommon(context) {}

protected:
    ge::graphStatus GetShapeAttrsInfo() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus PostTiling() override;

private:
    Index::IndexSimtTilingData* tilingData_{nullptr};
    uint64_t xDtype_ = 0;
};

ge::graphStatus IndexPutV2SimtTiling::GetShapeAttrsInfo()
{
    gert::Shape selfShape, valuesShape, indicesShape, indexFlag;
    uint64_t selfOffset = 0;
    uint64_t valuesOffset = 0;
    if (GetIndexPutInputShape(context_, 0, "self_offset", selfShape, &selfOffset) != ge::GRAPH_SUCCESS ||
        GetIndexPutInputShape(context_, 1, "values_offset", valuesShape, &valuesOffset) != ge::GRAPH_SUCCESS ||
        GetIndexPutInputShape(context_, INDICES_IDX, "indices_offset", indicesShape) != ge::GRAPH_SUCCESS ||
        !Ops::Base::GetConstIntToShape(context_, INDEXED_SIZES_IDX, indexFlag)) {
        return ge::GRAPH_FAILED;
    }
    const size_t rank = selfShape.GetDimNum();
    OP_CHECK_IF(rank == 0 || rank > MAX_DIM,
                OP_LOGE_FOR_INVALID_VALUE(context_->GetNodeName(), "self_rank", std::to_string(rank).c_str(), "[1, 8]"),
                return ge::GRAPH_FAILED);
    const auto* attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    const auto* accumulate = attrs->GetAttrPointer<bool>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, accumulate);
    xDtype_ = GenXDtype();
    if (xDtype_ == 0) {
        return ge::GRAPH_FAILED;
    }
    const bool nonTailIndex = indexFlag.GetDimNum() < rank || indexFlag[rank - 1] == 0;
    const uint64_t factor = *accumulate || !nonTailIndex ?
                                1 :
                                GetPromotionFactor(selfShape.GetDim(rank - 1), xDtype_, selfOffset, valuesOffset);
    xDtype_ *= factor;

    tilingData_ = context_->GetTilingData<Index::IndexSimtTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context_, tilingData_);
    OP_CHECK_IF(memset_s(tilingData_, sizeof(*tilingData_), 0, sizeof(*tilingData_)) != EOK,
                OP_LOGE(context_->GetNodeName(), "set tiling data error"), return ge::GRAPH_FAILED);
    for (size_t i = 0; i < rank; ++i) {
        tilingData_->inputShape[i] = selfShape.GetDim(i);
    }
    tilingData_->inputShape[rank - 1] /= factor;
    tilingData_->inputLength = selfShape.GetShapeSize() / factor;
    tilingData_->outputLength = valuesShape.GetShapeSize() / factor;
    tilingData_->inputDimNum = rank;
    tilingData_->indexedSizesNum = indexFlag.GetDimNum();
    for (size_t i = 0; i < MAX_DIM && context_->GetDynamicInputTensor(INDICES_IDX, i) != nullptr; ++i) {
        ++tilingData_->indexedDimNum;
    }
    tilingData_->indexSize = indicesShape.GetShapeSize();
    tilingData_->accumulateMode = *accumulate ? 1 : 0;
    return ge::GRAPH_SUCCESS;
}

uint64_t IndexPutV2SimtTiling::GetTilingKey() const
{
    using namespace IndexPutV2;
    const uint32_t isOverlength = tilingData_->inputLength > UINT32_MAX || tilingData_->outputLength > UINT32_MAX;
    return GET_TPL_TILING_KEY(xDtype_, 0, 0, 0, 0, tilingData_->accumulateMode, isOverlength);
}

ge::graphStatus IndexPutV2SimtTiling::PostTiling()
{
    context_->SetBlockDim(std::min(Ops::Base::CeilDiv(tilingData_->outputLength, MAX_THREAD), coreNum_));
    context_->SetLocalMemorySize(ubSize_ - DCACHE_SIZE);
    return ge::GRAPH_SUCCESS;
}

// After non-contiguous/SIMD/DMA, before the legacy shared SIMT registration (30).
REGISTER_OPS_TILING_TEMPLATE(IndexPutV2, IndexPutV2SimtTiling, 20);
} // namespace optiling
