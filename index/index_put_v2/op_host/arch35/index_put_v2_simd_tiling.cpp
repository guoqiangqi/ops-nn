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
 * \file index_put_v2_simd_tiling.cpp
 * \brief
 */
#include "util/platform_util.h"
#include "op_host/tiling_util.h"
#include "index_put_v2_simd_tiling.h"
#include "../op_kernel/arch35/index_put_v2_struct.h"

using namespace AscendC; 

namespace optiling {

constexpr size_t INDICES_IDX = 4;   // indices_list是第四个输入，从0开始
constexpr size_t DCACHE_SIZE = 32 * 1024; 
constexpr size_t MAX_DIM = 8;
constexpr size_t INDEXED_SIZES_IDX = 2;

const std::set<ge::DataType> SUPPORT_DTYPE = {ge::DT_BOOL};

bool IndexPutV2SimdTiling::IsCapable()
{
    return true;
}

ge::graphStatus IndexPutV2SimdTiling::GetPlatformInfo()
{
    auto platformPtr = context_->GetPlatformInfo();
    if (platformPtr == nullptr) {
        auto compileInfoPtr =
            reinterpret_cast<const IndexPutV2SimdCompileInfo*>(context_->GetCompileInfo());
        OP_CHECK_IF(compileInfoPtr == nullptr, OP_LOGE(context_, "compile info is null"), return ge::GRAPH_FAILED);
        coreNum_ = compileInfoPtr->coreNum;
        ubSize_ = compileInfoPtr->ubSize;
    } else {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformPtr);
        coreNum_ = ascendcPlatform.GetCoreNumAiv();

        uint64_t ubSizePlatform;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatform);
        ubSize_ = static_cast<uint64_t>(ubSizePlatform);
    }
    ubSize_ = ubSize_ - DCACHE_SIZE;
    OP_CHECK_IF(
        (coreNum_ <= 0 || ubSize_ <= 0),
        OP_LOGE(
            context_, "coreNum and ubSize should not be samller than 0, but got coreNum [%ld] and ubSize [%ld]",
            coreNum_, ubSize_),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IndexPutV2SimdTiling::GetShapeAttrsInfo()
{
    OP_LOGD("IndexPutV2", "IndexPutV2SimdTiling is running")

    // get input shape & input shape's dim num
    auto const inShape = context_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inShape);
    auto const inShapeVal = inShape->GetStorageShape();
    inputLength_ = inShapeVal.GetShapeSize();
    const size_t inputRank = inShapeVal.GetDimNum();
    inputDimNum_ = inputRank;
    for (size_t i = 0; i < inputRank; ++i) {
        inputShapes_[i] = inShapeVal.GetDim(i);
    }
    OP_LOGD("IndexPutV2Simd", "input dim Num: %u", inputDimNum_);

    // get value size（这里后续还得改）
    auto const outputSize = context_->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outputSize);
    auto const outputSizeSal = outputSize->GetStorageShape();
    outputLength_ = outputSizeSal.GetShapeSize();
    OP_LOGD("IndexPutV2Simd", "valueLength_: %lu", outputLength_);

    // get the size of indices of indexed dim
    auto paramIndicesIdx = INDICES_IDX;
    int32_t indicesNum = 0;
    for (size_t i = 0; i < MAX_DIM; ++i) {
        auto curTensor = context_->GetDynamicInputTensor(paramIndicesIdx, i);
        if (curTensor == nullptr) {
            // the num of dims that are indexed
            indicesNum = i;
            break;
        }
    }
    if (context_->GetDynamicInputTensor(paramIndicesIdx, 0) != nullptr && indicesNum == 0) {
        indicesNum = MAX_DIM;
    }

    const int64_t paramIndexedSizesIdx = INDEXED_SIZES_IDX;
    auto const indexedSizes = context_->GetInputShape(paramIndexedSizesIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context_, indexedSizes);
    auto const indexedSizesShape = indexedSizes->GetStorageShape();
    auto const indexedSizesNum = indexedSizesShape.GetDim(0);
    OP_LOGI("IndexPutV2Simd", "input indexed_sizes size: %ld", indexedSizesNum);
    tilingData_.set_indexedSizesNum(indexedSizesNum);
    tilingData_.set_indexedDimNum(indicesNum);
    auto curIndexShape = context_->GetDynamicInputShape(paramIndicesIdx, 0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, curIndexShape);
    auto const indexSizeVal = curIndexShape->GetStorageShape();
    uint64_t indexLength = indexSizeVal.GetShapeSize();

    // the length of index tensor since they shoud be the same for every dim
    tilingData_.set_indexSize(indexLength);
    OP_LOGD("IndexSimt", "indices number: %d, index length: %lu", indicesNum, indexLength);
    return ge::GRAPH_SUCCESS;
}



ge::graphStatus IndexPutV2SimdTiling::SetTilingData()
{
    IndexPutV2SimdTiling* tilingData = context_->GetTilingData<IndexPutV2SimdTiling>();

    tilingData->inputLength = inputLength_;
    tilingData->outputLength = outputLength_;
    tilingData->indexSize = indexSize_;
    tilingData->inputDimNum = inputDimNum_;
    tilingData->indexedDimNum = indexedDimNum_;
    tilingData->indexedSizesNum = indexedSizesNum_;
    tilingData->accumulateMode = static_cast<int64_t>(accumulateMode_);
    tilingData->inputShape = inputShape_;   // 这里得改
    tilingData->isSimd = isSimd_;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IndexPutV2SimdTiling::DoOpTiling()
{

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IndexPutV2SimdTiling::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

uint64_t IndexPutV2SimdTiling::GetTilingKey() const
{
    uint64_t tilingKey = GET_TPL_TILING_KEY(accumulate_, nonIndexedDimSize_, 1);
    return tilingKey;
}

ge::graphStatus IndexPutV2SimdTiling::GetWorkspaceSize()
{
    size_t* workspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspace);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
    workspace[0] = noZeroWorkspaceSize_ * INT64_SIZE + randomWorkspaceSize_ * TWO * INT32_SIZE +
                   ascendcPlatform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IndexPutV2SimdTiling::PostTiling()
{
    blockNum_ = !blockNum_ ? 1 : blockNum_;
    context_->SetBlockDim(blockNum_);
    context_->SetTilingKey(GetTilingKey());
    context_->SetScheduleMode(1);
    return ge::GRAPH_SUCCESS;
}

void IndexPutV2SimdTiling::DumpTilingInfo()
{
    std::ostringstream info;
    info << "inputLength: " << inputLength_;
    info << "outputLength: " << outputLength_;
    info << "indexSize: " << indexSize_;
    info << "inputDimNum: " << inputDimNum_;
    info << "indexedDimNum: " << indexedDimNum_;
    info << "indexedSizesNum: " << indexedSizesNum_;
    info << "accumulateMode: " << accumulateMode_;
    info << "inputShape: " << inputShape_;  // 需改
    info << "isSimd: " << isSimd_;
    info << "ubSize: " << ubSize_;

    OP_LOGI(opName_, "%s", info.str().c_str());
}

REGISTER_OPS_TILING_TEMPLATE(IndexPutV2Simd, IndexPutV2SimdTiling, 0);

} // namespace optiling