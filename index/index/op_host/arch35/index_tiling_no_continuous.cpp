/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file index_tiling_no_continuous.cpp
 * \brief Non-continuous tiling implementation for Index/IndexPutV2 operators
 */

#include <algorithm>
#include <string>
#include <string_view>
#include "log/log.h"
#include "op_common/op_host/util/const_util.h"
#include "op_host/tiling_templates_registry.h"
#include "platform/platform_info.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "util/math_util.h"
#include "../../op_kernel/arch35/index_tiling_key.h"
#include "index_tiling.h"
#include "index_tiling_no_continuous.h"

using namespace Index;
namespace optiling {
#ifdef DAVID_FPGA
constexpr uint32_t MAX_THREAD = 128;
constexpr uint32_t LIMIT_THREAD = 64;
#else
constexpr uint32_t MAX_THREAD = 512;
constexpr uint32_t LIMIT_THREAD = 256;
#endif
constexpr int32_t DIM_0 = 0;
constexpr int32_t DIM_1 = 1;
constexpr int32_t DIM_2 = 2;
constexpr int32_t DIM_3 = 3;
constexpr uint32_t DCACHE_SIZE = 32 * 1024;
constexpr uint32_t MAX_SUPPORT_DIM_NUM = 4;
static constexpr int64_t IN_X_IDX = 0;
static constexpr int64_t IN_INDEXSIZE_IDX = 1;
static constexpr int64_t IN_INDEX_IDX = 3;
static constexpr int64_t OUT_Y_IDX = 0;
static constexpr int64_t INDEXPUT_VALUE_IDX = 1;
static constexpr int64_t INDEXPUT_INDEXSIZE_IDX = 2;
static constexpr int64_t INDEXPUT_INDEX_IDX = 4;
static constexpr int32_t NUM_FOUR = 4;
static constexpr int32_t NUM_EIGHT = 8;

inline bool IndexNonContinuousTiling::ParamTypeIsInvalid(ge::DataType& x)
{
    std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16,  ge::DT_BOOL,     ge::DT_INT8,
                                             ge::DT_UINT8, ge::DT_INT32,   ge::DT_INT64, ge::DT_COMPLEX64};
    return supportedDtype.count(x) == 0;
}

bool IndexNonContinuousTiling::IsCapable()
{
    if (indexShape_.GetDimNum() > MAX_SUPPORT_DIM_NUM || xShape_.GetDimNum() > MAX_SUPPORT_DIM_NUM) {
        return false;
    }
    // broadcast 场景（indices shape 不一致）：仅本模板的 per-index stride 表支持 stride=0 广播语义，
    // 即使所有输入连续也由本模板承接，避免落入假设同 shape 的其他模板
    if (isBroadcast_) {
        return true;
    }
    {
        for (int64_t i = 0; i < tensorNum_ && i < MAX_SUPPORT_DIM_NUM; ++i) {
            if (!IsContinuous(indexShape_, indexstrideList[i])) {
                return true;
            }
        }
        if (!IsContinuous(xShape_, xStride_)) {
            return true;
        }

        if (isIndexPut_ == true && !IsContinuous(valueShape_, valueStride_)) {
            return true;
        }
    }

    return false;
}

inline bool IndexNonContinuousTiling::IsContinuous(const gert::Shape& xShape, const gert::Stride& xStride)
{
    int64_t validStride = 1;
    for (int64_t i = static_cast<int64_t>(xShape.GetDimNum()) - 1; i >= 0; i--) {
        if (xShape[i] == 1) {
            continue;
        }
        if (validStride != xStride[i]) {
            return false;
        }
        validStride *= xShape[i];
    }
    return true;
}

ge::graphStatus IndexNonContinuousTiling::GetContinuousTensorInfo(gert::Shape& shape, gert::Stride& stride, size_t idx,
                                                                  bool isOut)
{
    auto xStorageShape = isOut ? context_->GetOutputShape(idx) : context_->GetInputShape(idx);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xStorageShape);
    if (shape.GetDimNum() == 0) {
        shape = xStorageShape->GetStorageShape();
    }
    stride.SetDimNum(shape.GetDimNum());
    int32_t maxDim = static_cast<int32_t>(shape.GetDimNum()) - 1;
    int64_t xStride = 1;
    for (int32_t j = maxDim; j >= 0; --j) {
        stride.SetStride(j, xStride);
        xStride *= shape.GetDim(j);
    }
    return ge::GRAPH_SUCCESS;
}

void IndexNonContinuousTiling::GetContinuousStrideInfo(gert::Shape& shape, gert::Stride& stride)
{
    stride.SetDimNum(shape.GetDimNum());
    int32_t maxDim = static_cast<int32_t>(shape.GetDimNum()) - 1;
    int64_t xStride = 1;
    for (int32_t j = maxDim; j >= 0; --j) {
        stride.SetStride(j, xStride);
        xStride *= shape.GetDim(j);
    }
}

ge::graphStatus IndexNonContinuousTiling::GetTensorInfo(gert::Shape& shape, gert::Stride& stride, size_t idx,
                                                        bool isOut)
{
    if (isOut) {
        GetContinuousTensorInfo(shape, stride, idx, isOut);
    } else {
        bool isView = context_->InputIsView(idx);
        if (isView) {
            auto* inputStride = context_->GetInputStride(idx);
            if (inputStride == nullptr || inputStride->GetDimNum() == 0) {
                GetContinuousTensorInfo(shape, stride, idx, isOut);
            } else {
                stride = *inputStride;
                shape = context_->GetInputShape(idx)->GetShape();
            }
        } else {
            GetContinuousTensorInfo(shape, stride, idx, isOut);
        }
    }
    std::string info = isOut ? "output" : "input";
    OP_CHECK_IF(shape.GetDimNum() != stride.GetDimNum(),
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    context_->GetNodeName(), info.c_str(), std::to_string(shape.GetDimNum()).c_str(),
                    ("should be equal to stride's dimNum " + std::to_string(stride.GetDimNum())).c_str()),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

void IndexNonContinuousTiling::GetIndexStrideInfo(gert::Shape& shape, gert::Stride& stride, size_t idx, int64_t i)
{
    bool isView = context_->InputIsView(idx);
    if (isView) {
        auto* inputStride = context_->GetDynamicInputStride(paramIndicesIdx_, i);
        if (inputStride == nullptr || inputStride->GetDimNum() == 0) {
            GetContinuousStrideInfo(shape, stride);
        } else {
            stride = *inputStride;
        }
    } else {
        GetContinuousStrideInfo(shape, stride);
    }
}

bool IndexNonContinuousTiling::IsAllIndexShapeSame(int64_t shapeCount) const
{
    for (int64_t i = 1; i < shapeCount; ++i) {
        const gert::Shape& curShape = indexShapeList_[i];
        const gert::Shape& baseShape = indexShapeList_[0];
        if (curShape.GetDimNum() != baseShape.GetDimNum()) {
            return false;
        }
        for (size_t d = 0; d < baseShape.GetDimNum(); ++d) {
            if (curShape.GetDim(d) != baseShape.GetDim(d)) {
                return false;
            }
        }
    }
    return true;
}

ge::graphStatus IndexNonContinuousTiling::BuildBroadcastStrides(int64_t shapeCount)
{
    // 计算公共形状 B（右对齐合并，广播维取非 1 的值）
    size_t maxRank = 0;
    for (int64_t i = 0; i < shapeCount; ++i) {
        maxRank = std::max(maxRank, indexShapeList_[i].GetDimNum());
    }
    OP_CHECK_IF(maxRank > MAX_SUPPORT_DIM_NUM,
                OP_LOGE(context_->GetNodeName(),
                        "broadcast shape rank %zu exceeds max support dim num %u, not supported by Index",
                        maxRank, MAX_SUPPORT_DIM_NUM),
                return ge::GRAPH_FAILED);
    std::vector<int64_t> broadcastDims(maxRank, 1);
    for (size_t d = 0; d < maxRank; ++d) {
        int64_t target = 1;
        for (int64_t i = 0; i < shapeCount; ++i) {
            int64_t rank = static_cast<int64_t>(indexShapeList_[i].GetDimNum());
            int64_t alignedDim = static_cast<int64_t>(d) + rank - static_cast<int64_t>(maxRank);
            int64_t dim = (alignedDim < 0) ? 1 : indexShapeList_[i].GetDim(alignedDim);
            if (dim == 1) {
                continue;
            }
            OP_CHECK_IF(target != 1 && dim != target,
                        OP_LOGE(context_->GetNodeName(),
                                "indices are not broadcastable at aligned dim %zu: %ld vs %ld", d, dim, target),
                        return ge::GRAPH_FAILED);
            target = dim;
        }
        broadcastDims[d] = target;
    }
    // indexShape_ 替换为公共形状 B，kernel 侧按 B 做坐标分解
    indexShape_.SetDimNum(maxRank);
    for (size_t d = 0; d < maxRank; ++d) {
        indexShape_[d] = broadcastDims[d];
    }
    // 为每个 index 构造 broadcast stride 表（右对齐，缺失前导维与尺寸为 1 的维 stride=0）
    gert::Stride* strideArr[MAX_SUPPORT_DIM_NUM] = {&indexStride1_, &indexStride2_, &indexStride3_, &indexStride4_};
    for (int64_t i = 0; i < shapeCount; ++i) {
        gert::Stride actualStride = *strideArr[i];
        int64_t rank = static_cast<int64_t>(indexShapeList_[i].GetDimNum());
        int64_t offset = static_cast<int64_t>(maxRank) - rank;
        gert::Stride broadcastStride;
        broadcastStride.SetDimNum(maxRank);
        for (size_t d = 0; d < maxRank; ++d) {
            int64_t alignedDim = static_cast<int64_t>(d) - offset;
            int64_t strideVal = 0;
            if (alignedDim >= 0 && indexShapeList_[i].GetDim(alignedDim) != 1) {
                strideVal = actualStride[alignedDim];
            }
            broadcastStride.SetStride(d, strideVal);
        }
        *strideArr[i] = broadcastStride;
    }
    // 补齐未使用的 stride 表项，保持 indexstrideList 语义一致
    for (int64_t i = shapeCount; i < static_cast<int64_t>(MAX_SUPPORT_DIM_NUM); ++i) {
        *strideArr[i] = indexStride1_;
    }
    OP_LOGI(context_->GetNodeName(), "Index broadcast detected: broadcast rank %zu, index num %ld", maxRank,
            shapeCount);
    return ge::GRAPH_SUCCESS;
}

bool IndexNonContinuousTiling::IsAllIndexStrideEqual()
{
    bool canMerge = true;
    if (indexstrideList.empty()) {
        return true;
    }
    const gert::Stride& goldenStride = indexstrideList[0];
    int64_t shapeDimNum = static_cast<int64_t>(goldenStride.GetDimNum());

    for (int64_t i = 0; i < shapeDimNum; ++i) {
        for (int64_t j = 0; j < tensorNum_; ++j) {
            const auto& curStride = indexstrideList[j];
            if (i >= static_cast<int64_t>(curStride.GetDimNum())) {
                canMerge = false;
                break;
            }
            if (goldenStride[i] != curStride[i]) {
                canMerge = false;
                break;
            }
        }
        if (!canMerge) {
            break;
        }
    }
    return canMerge;
}

bool IndexNonContinuousTiling::isDimCanKeep(int64_t dim_idx, const TensorMeta& tensor)
{
    if (dim_idx == static_cast<int64_t>(tensor.stride.size()) - 1) {
        return true;
    }
    int64_t expected_stride = tensor.shape[dim_idx + 1] * tensor.stride[dim_idx + 1];
    return tensor.stride[dim_idx] != expected_stride;
}

void IndexNonContinuousTiling::InitVector(std::vector<int64_t>& tempIndexShape, std::vector<int64_t>& tempIndexStride)
{
    tempIndexShape.resize(indexShape_.GetDimNum());
    tempIndexStride.resize(indexStride1_.GetDimNum());
    for (int64_t i = 0; i < static_cast<int64_t>(indexShape_.GetDimNum()); i++) {
        tempIndexShape[i] = indexShape_.GetDim(i);
        tempIndexStride[i] = indexStride1_[i];
    }
}

void IndexNonContinuousTiling::mergeIndexAxis(std::vector<int64_t>& tempIndexShape,
                                              std::vector<int64_t>& tempIndexStride)
{
    TensorMeta indexTensor = {tempIndexShape, tempIndexStride};
    std::vector<bool> canKeepIndex;
    int64_t shapeDimNum = static_cast<int64_t>(indexTensor.shape.size());

    for (int64_t i = 0; i < shapeDimNum; ++i) {
        if (isDimCanKeep(i, indexTensor)) {
            canKeepIndex.push_back(true);
        } else {
            canKeepIndex.push_back(false);
        }
    }
    std::vector<int64_t> tmpIndexShape, tmpIndexStride;
    for (int64_t j = 0; j < shapeDimNum; ++j) {
        if (canKeepIndex[j]) {
            tmpIndexShape.push_back(indexTensor.shape[j]);
            tmpIndexStride.push_back(indexTensor.stride[j]);
        } else {
            if (j + 1 >= shapeDimNum) {
                OP_LOGD(context_->GetNodeName(), "Merge index tensor failed: j=%ld is the last dimension", j);
                isCoalesced_ = false;
                return;
            }
            indexTensor.shape[j + 1] = indexTensor.shape[j] * indexTensor.shape[j + 1];
        }
    }
    tempIndexShape = tmpIndexShape;
    tempIndexStride = tmpIndexStride;

    isCoalesced_ = true;
}

void IndexNonContinuousTiling::UpdateResultFromVector(std::vector<int64_t>& tempIndexShape,
                                                      std::vector<int64_t>& tempIndexStride)
{
    indexShape_.SetDimNum(tempIndexShape.size());
    indexStride1_.SetDimNum(tempIndexStride.size());
    for (size_t i = 0; i < tempIndexShape.size(); i++) {
        indexShape_[i] = tempIndexShape[i];
        indexStride1_[i] = tempIndexStride[i];
    }
}

void IndexNonContinuousTiling::CoalesceIndex()
{
    std::vector<int64_t> tempIndexShape, tempIndexStride;
    InitVector(tempIndexShape, tempIndexStride);
    bool canMerge = IsAllIndexStrideEqual();
    if (!canMerge) {
        isCoalesced_ = false;
        OP_LOGW(context_->GetNodeName(),
                "CoalesceIndex failed: All index tensors' stride are inconsistent, skip merge.");
        return;
    }
    mergeIndexAxis(tempIndexShape, tempIndexStride);
    UpdateResultFromVector(tempIndexShape, tempIndexStride);
}

void IndexNonContinuousTiling::SetTilingData()
{
    int64_t xShape[ARRAY_LEN_FOUR] = {0, 0, 0, 0};
    int64_t indexShape[ARRAY_LEN_FOUR] = {0, 0, 0, 0};
    int64_t valueShape[ARRAY_LEN_EIGHT] = {0, 0, 0, 0, 0, 0, 0, 0};
    int64_t xStride[ARRAY_LEN_FOUR] = {0, 0, 0, 0};
    int64_t indexStride1[ARRAY_LEN_FOUR] = {0, 0, 0, 0};
    int64_t indexStride2[ARRAY_LEN_FOUR] = {0, 0, 0, 0};
    int64_t indexStride3[ARRAY_LEN_FOUR] = {0, 0, 0, 0};
    int64_t indexStride4[ARRAY_LEN_FOUR] = {0, 0, 0, 0};
    int64_t valueStride[ARRAY_LEN_EIGHT] = {0, 0, 0, 0, 0, 0, 0, 0};
    int64_t yStride[ARRAY_LEN_FOUR] = {0, 0, 0, 0};
    indexedDimNum_ = static_cast<int64_t>(indexShape_.GetDimNum());

    for (int64_t i = 0; i < indexedDimNum_; i++) {
        indexShape[i] = indexShape_.GetDim(i);
        indexStride1[i] = indexStride1_[i];
        indexStride2[i] = indexStride2_[i];
        indexStride3[i] = indexStride3_[i];
        indexStride4[i] = indexStride4_[i];
        yStride[i] = yStride_[i];
    }

    for (int64_t i = 0; i < static_cast<int64_t>(xShape_.GetDimNum()); i++) {
        xStride[i] = xStride_[i];
        xShape[i] = xShape_[i];
    }

    if (isCoalesced_) {
        for (int64_t i = 0; i < indexedDimNum_; i++) {
            indexStride2[i] = indexStride1[i];
            indexStride3[i] = indexStride1[i];
            indexStride4[i] = indexStride1[i];
        }
    }

    for (int64_t i = 0; i < valueDimNum_; i++) {
        valueStride[i] = valueStride_[i];
        valueShape[i] = valueShape_[i];
    }

    // m_tilingData_ 已经在 GetShapeAttrsInfo 中初始化

    for (int i = 0; i < NUM_FOUR; i++) {
        m_tilingData_->xShape[i] = xShape[i];
        m_tilingData_->indexShape[i] = indexShape[i];
        m_tilingData_->xStride[i] = xStride[i];
        m_tilingData_->indexStride1[i] = indexStride1[i];
        m_tilingData_->indexStride2[i] = indexStride2[i];
        m_tilingData_->indexStride3[i] = indexStride3[i];
        m_tilingData_->indexStride4[i] = indexStride4[i];
        m_tilingData_->yStride[i] = yStride[i];
    }
    for (int i = 0; i < NUM_EIGHT; i++) {
        m_tilingData_->valueShape[i] = valueShape[i];
        m_tilingData_->valueStride[i] = valueStride[i];
    }

    m_tilingData_->indexSize = tensorNum_;
    m_tilingData_->indexedDimNum = indexedDimNum_;
    m_tilingData_->indexedSizesNum = indexedSizesNum_;
    m_tilingData_->inputDimNum = inputDimNum_;
    m_tilingData_->inputLength = inputLength_;
    m_tilingData_->outputLength = outputLength_;
    m_tilingData_->valueDimNum = valueDimNum_;
    m_tilingData_->accumulateMode = isAccumulate;
}

void IndexNonContinuousTiling::PrintTilingData()
{
    // m_tilingData_ 已经在 GetShapeAttrsInfo 中初始化
    OP_LOGI(context_->GetNodeName(),
            "indexSize = %ld, indexedDimNum = %ld, indexedSizesNum = %ld, "
            "inputDimNum = %ld, inputLength = %ld, outputLength = %ld, "
            "accumulateMode = %ld, valueDimNum=%ld",
            m_tilingData_->indexSize, m_tilingData_->indexedDimNum, m_tilingData_->indexedSizesNum,
            m_tilingData_->inputDimNum, m_tilingData_->inputLength, m_tilingData_->outputLength,
            m_tilingData_->accumulateMode, m_tilingData_->valueDimNum);

    for (int64_t i = 0; i < ARRAY_LEN_FOUR; i++) {
        OP_LOGI(context_->GetNodeName(),
                "index%ld: xShape[%ld] = %ld, indexShape[%ld] = %ld, valueShape[%ld] = %ld, xStride[%ld] = %ld, "
                "indexStride1[%ld] = %ld, indexStride2[%ld] = %ld, indexStride3[%ld] = %ld, "
                "indexStride4[%ld] = %ld, valueStride[%ld] = %ld, yStride[%ld] = %ld",
                i, i, m_tilingData_->xShape[i], i, m_tilingData_->indexShape[i], i, m_tilingData_->valueShape[i], i,
                m_tilingData_->xStride[i], i, m_tilingData_->indexStride1[i], i, m_tilingData_->indexStride2[i], i,
                m_tilingData_->indexStride3[i], i, m_tilingData_->indexStride4[i], i, m_tilingData_->valueStride[i], i,
                m_tilingData_->yStride[i]);
    }
}

ge::graphStatus IndexNonContinuousTiling::GetShapeAttrsInfo()
{
    const char* op_type = context_->GetNodeType();
    OP_CHECK_NULL_WITH_CONTEXT(context_, op_type);
    OP_LOGD("IndexNonContinuousTiling", "tiling for %s", op_type);
    isIndexPut_ = std::string_view(op_type) == "IndexPutV2";
    // 获取 tiling 数据
    m_tilingData_ = context_->GetTilingData<IndexNonContinuousTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context_, m_tilingData_);
    OP_CHECK_IF(
        memset_s(m_tilingData_, sizeof(IndexNonContinuousTilingData), 0, sizeof(IndexNonContinuousTilingData)) != EOK,
        OP_LOGE(context_->GetNodeName(), "set tiling data error"), return ge::GRAPH_FAILED);

    paramIndexedSizesIdx_ = isIndexPut_ ? INDEXPUT_INDEXSIZE_IDX : IN_INDEXSIZE_IDX;
    paramIndicesIdx_ = isIndexPut_ ? INDEXPUT_INDEX_IDX : IN_INDEX_IDX;
    auto xDesc = context_->GetRequiredInputDesc(IN_X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xDesc);
    xDtype_ = xDesc->GetDataType();
    OP_CHECK_IF(ParamTypeIsInvalid(xDtype_),
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                    context_->GetNodeName(), "x", Ops::Base::ToString(xDtype_).c_str(),
                    "should be in [DT_FLOAT, DT_FLOAT16, DT_BF16, DT_BOOL, DT_INT8, DT_UINT8, DT_INT32, DT_INT64]"),
                return ge::GRAPH_FAILED);
    const std::set<ge::DataType> supportedIndexDtypes = {ge::DT_INT32, ge::DT_INT64};
    auto computeNodeInfo = context_->GetComputeNodeInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, computeNodeInfo);
    auto indiceInstanceInfo = computeNodeInfo->GetInputInstanceInfo(paramIndicesIdx_);
    OP_CHECK_NULL_WITH_CONTEXT(context_, indiceInstanceInfo);
    tensorNum_ = indiceInstanceInfo->GetInstanceNum();
    OP_LOGI("IndexNonContinuous", "tensor Num: %u", tensorNum_);
    for (int64_t i = 0; i < tensorNum_ && i < MAX_SUPPORT_DIM_NUM; ++i) {
        auto indexDesc = context_->GetDynamicInputDesc(paramIndicesIdx_, i);
        OP_CHECK_NULL_WITH_CONTEXT(context_, indexDesc);
        ge::DataType curIndexDtype = indexDesc->GetDataType();
        OP_CHECK_IF(supportedIndexDtypes.count(curIndexDtype) == 0,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "index",
                                                          Ops::Base::ToString(curIndexDtype).c_str(),
                                                          "should be in [DT_INT32, DT_INT64]"),
                    return ge::GRAPH_FAILED;);
    }
    auto yDesc = context_->GetOutputDesc(OUT_Y_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, yDesc);
    auto yDtype = yDesc->GetDataType();
    OP_CHECK_IF(
        yDtype != xDtype_,
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            context_->GetNodeName(), "x, y",
            (Ops::Base::ToString(xDtype_) + ", " + Ops::Base::ToString(yDtype)).c_str(), "should have same dtype"),
        return ge::GRAPH_FAILED);

    GetTensorInfo(xShape_, xStride_, IN_X_IDX, false);
    inputDimNum_ = xShape_.GetDimNum();
    OP_LOGI("IndexNonContinuous", "input dim Num: %u", inputDimNum_);
    auto const inShape = context_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inShape);
    auto const inShapeVal = inShape->GetShape();
    inputLength_ = inShapeVal.GetShapeSize();
    OP_LOGI("IndexNonContinuous", "input length: %ld", inputLength_);
    auto const indexedSizes = context_->GetInputShape(paramIndexedSizesIdx_);
    OP_CHECK_NULL_WITH_CONTEXT(context_, indexedSizes);
    auto const indexedSizesShape = indexedSizes->GetShape();
    indexedSizesNum_ = indexedSizesShape.GetDim(0);
    OP_LOGI("IndexNonContinuous", "index Size Num: %ld", indexedSizesNum_);
    // 逐个收集 dynamic indices 的 shape（broadcast 场景各 index shape 可能不同），不足 4 项以首个补齐
    indexShapeList_.clear();
    int64_t shapeCount = std::min(tensorNum_, static_cast<int64_t>(MAX_SUPPORT_DIM_NUM));
    for (int64_t i = 0; i < shapeCount; ++i) {
        auto curIndexShape = context_->GetDynamicInputShape(paramIndicesIdx_, i);
        OP_CHECK_NULL_WITH_CONTEXT(context_, curIndexShape);
        indexShapeList_.push_back(curIndexShape->GetShape());
    }
    OP_CHECK_IF(indexShapeList_.empty(),
                OP_LOGE(context_->GetNodeName(), "no valid index input shape"), return ge::GRAPH_FAILED);
    for (int64_t i = shapeCount; i < static_cast<int64_t>(MAX_SUPPORT_DIM_NUM); ++i) {
        indexShapeList_.push_back(indexShapeList_[0]);
    }
    indexShape_ = indexShapeList_[DIM_0];
    GetIndexStrideInfo(indexShapeList_[DIM_0], indexStride1_, paramIndicesIdx_, DIM_0);
    GetIndexStrideInfo(indexShapeList_[DIM_1], indexStride2_, paramIndicesIdx_, DIM_1);
    GetIndexStrideInfo(indexShapeList_[DIM_2], indexStride3_, paramIndicesIdx_, DIM_2);
    GetIndexStrideInfo(indexShapeList_[DIM_3], indexStride4_, paramIndicesIdx_, DIM_3);
    // broadcast 场景：计算公共形状 B 并构造各 index 的 broadcast stride 表（广播维 stride=0）
    isBroadcast_ = !IsAllIndexShapeSame(shapeCount);
    if (isBroadcast_) {
        OP_CHECK_IF(BuildBroadcastStrides(shapeCount) != ge::GRAPH_SUCCESS,
                    OP_LOGE(context_->GetNodeName(), "build broadcast strides failed"), return ge::GRAPH_FAILED);
    }
    indexstrideList.push_back(indexStride1_);
    indexstrideList.push_back(indexStride2_);
    indexstrideList.push_back(indexStride3_);
    indexstrideList.push_back(indexStride4_);

    if (isIndexPut_ == false) {
        GetTensorInfo(yShape_, yStride_, OUT_Y_IDX, true);
        auto yDimNum = yShape_.GetDimNum();
        OP_LOGI("IndexNonContinuous", "y dim Num: %u", yDimNum);
        auto const outputSize = context_->GetOutputShape(0);
        OP_CHECK_NULL_WITH_CONTEXT(context_, outputSize);
        auto const outputSizeSal = outputSize->GetStorageShape();
        outputLength_ = outputSizeSal.GetShapeSize();
    } else {
        // attr
        auto const attrs = context_->GetAttrs();
        auto* accumuMode = attrs->GetAttrPointer<bool>(0);
        if (accumuMode != nullptr && *accumuMode) {
            isAccumulate = 1;
            OP_LOGD("IndexPutV2", "accumulate mode enabled.");
        }
        GetTensorInfo(valueShape_, valueStride_, INDEXPUT_VALUE_IDX, false);
        valueDimNum_ = valueShape_.GetDimNum();
        OP_LOGI("IndexNonContinuous", "value dim Num: %u", valueDimNum_);
        auto const valueShape = context_->GetInputShape(INDEXPUT_VALUE_IDX);
        OP_CHECK_NULL_WITH_CONTEXT(context_, valueShape);
        auto const valueShapeVal = valueShape->GetShape();
        outputLength_ = valueShapeVal.GetShapeSize();
    }
    OP_LOGI("IndexNonContinuous", "outputLength_: %lu", outputLength_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IndexNonContinuousTiling::DoOpTiling()
{
    CoalesceIndex();
    SetTilingData();
    PrintTilingData();
    return ge::GRAPH_SUCCESS;
}

uint64_t IndexNonContinuousTiling::GetTilingKey() const
{
    uint32_t isOverlength = 0;
    uint32_t isPerf = 0;
    uint32_t xDtype = 0;
    if (isIndexPut_) { // IndexPutV2
        isOverlength = inputLength_ > UINT32_MAX || outputLength_ > UINT32_MAX;
    } else { // Index
        auto idxDtype = context_->GetInputDesc(paramIndicesIdx_)->GetDataType();
        isOverlength = inputLength_ > UINT32_MAX || outputLength_ > UINT32_MAX || idxDtype == ge::DT_INT64;
        isPerf = inputDimNum_ == tensorNum_ && inputDimNum_ != 1;
        xDtype = GenXDtype();
    }
    return GET_TPL_TILING_KEY(xDtype, 0, isPerf, 0, 1, isAccumulate, isOverlength);
}

ge::graphStatus IndexNonContinuousTiling::PostTiling()
{
    uint64_t usedThread = tensorNum_ >= MAX_SUPPORT_DIM_NUM ? LIMIT_THREAD : MAX_THREAD;
    context_->SetBlockDim(std::min(Ops::Base::CeilDiv(outputLength_, usedThread), coreNum_));
    context_->SetLocalMemorySize(DCACHE_SIZE);
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(Index, IndexNonContinuousTiling, 0);
REGISTER_OPS_TILING_TEMPLATE(IndexPutV2, IndexNonContinuousTiling, 0);
} // namespace optiling
