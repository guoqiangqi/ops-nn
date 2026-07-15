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
    } else {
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
                OP_LOGE(context_->GetNodeName(), "Merge index tensor failed: j=%ld is the last dimension", j);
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
    auto const indexShape = context_->GetInputShape(paramIndicesIdx_);
    OP_CHECK_NULL_WITH_CONTEXT(context_, indexShape);
    indexShape_ = indexShape->GetShape();
    GetIndexStrideInfo(indexShape_, indexStride1_, paramIndicesIdx_, DIM_0);
    GetIndexStrideInfo(indexShape_, indexStride2_, paramIndicesIdx_, DIM_1);
    GetIndexStrideInfo(indexShape_, indexStride3_, paramIndicesIdx_, DIM_2);
    GetIndexStrideInfo(indexShape_, indexStride4_, paramIndicesIdx_, DIM_3);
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

uint32_t IndexNonContinuousTiling::ComputeMergeFactor()
{
    // DV121 SIMT带宽提升: 将低数据类型合并到高数据类型访问(b128性能最优)
    // 参考SIMT连续模板的ParamsDtypeImprove逻辑

    // 步骤1: 读取mask(indexedSizes), 判断最后一维是否被索引
    // 如果最后一维被索引, 则不能提升(合并会破坏索引语义)

    // indexFlag: 从输入indexedSizes读出的mask数组, 标记哪些维度被索引
    // 例: x=(10,20,16) 索引dim0 → indexFlag=[1,0,0], 表示dim0被索引, dim1/dim2没被索引
    gert::Shape indexFlag;
    // GetConstIntToShape: 从tiling context的第paramIndexedSizesIdx_个输入读取常量到indexFlag
    // paramIndexedSizesIdx_: indexedSizes输入的索引号(Index=1, IndexPutV2=2)
    if (!Ops::Base::GetConstIntToShape(context_, paramIndexedSizesIdx_, indexFlag)) {
        return 0; // 读取失败, 不提升
    }
    // nonTailIndex: true表示最后一维不是索引维, 可以安全提升
    // inputDimNum_: 输入x的维度数, 例: x=(10,20,16) → inputDimNum_=3

    // 情况1: mask的维度数 < 输入维度数
    // 说明mask没有覆盖最后一维, 最后一维自然不是索引维
    // 例: indexFlag=[1] (只mask了dim0), inputDimNum_=3 → 1<3 → nonTailIndex=true
    bool nonTailIndex = indexFlag.GetDimNum() < static_cast<size_t>(inputDimNum_);
    // 情况2: mask的维度数 == 输入维度数, 检查最后一维的mask值
    // indexFlag[inputDimNum_-1]: 最后一维的mask值, 0=非索引维, 1=索引维
    // !indexFlag[...]: 取反, mask=0时为true(非索引维)
    if (!nonTailIndex) {
        nonTailIndex = nonTailIndex || (!indexFlag[inputDimNum_ - 1]);
    }
    if (!nonTailIndex) {
        return 0; // 最后一维是索引维, 不提升
    }

    // 检查尾维stride是否连续(stride==1)
    // xStride_: 输入x的stride数组, 每个元素表示该维度相邻元素的内存间隔(以元素为单位)
    // 例: x=(10,20,16), stride=[320,16,1] → xStride_[2]=1 表示尾维元素紧挨着
    // 只有尾维元素在内存中紧挨着, 合并才不会跨不连续的边界
    int64_t lastDimIdx = static_cast<int64_t>(xShape_.GetDimNum()) - 1;
    if (xStride_[lastDimIdx] != 1) {
        return 0; // 尾维不连续, 不提升
    }

    // 步骤2: 获取数据类型的字节大小
    // GenXDtype(): 基类方法, 根据输入dtype返回字节大小
    // 返回值: int8/uint8/bool=1(B8), fp16/bf16=2(B16), int32/fp32=4(B32), int64=8(B64)
    uint64_t dataTypeBytes = GenXDtype();
    if (dataTypeBytes == 0UL) {
        return 0; // 不支持的数据类型, 不提升
    }

    // 步骤3: 计算尾维的字节总数
    // xShape_: 输入x的shape数组
    // lastDimSize: 尾维的元素个数, 例: x=(10,20,16) → lastDimSize=16
    // lastAxisByte: 尾维的总字节数, 例: int8, 尾维16 → 16*1=16字节
    // lastDimIdx已在步骤1的stride检查中赋值
    uint32_t lastDimSize = static_cast<uint32_t>(xShape_[lastDimIdx]);
    uint32_t lastAxisByte = lastDimSize * dataTypeBytes;

    // 步骤4: 按从大到小的优先级检查对齐, 返回合并因子
    // DTYPE_SIZE_B128=16, DTYPE_SIZE_B64=8, DTYPE_SIZE_B32=4, DTYPE_SIZE_B16=2 (基类定义)
    // 优先提升到b128(16字节), 其次b64(8字节), 依次递减
    // 例: int8(dataTypeBytes=1), lastAxisByte=16
    //   1<16? yes, 16%16==0? yes → return 16/1=16 (16个int8合并为1个b128)
    if ((dataTypeBytes < DTYPE_SIZE_B128) && ((lastAxisByte % DTYPE_SIZE_B128) == 0)) {
        OP_LOGD(context_->GetNodeName(), "DtypeImprove lastAxisByte %u, improve to DTYPE_SIZE_B128", lastAxisByte);
        return DTYPE_SIZE_B128 / dataTypeBytes;
    }
    if ((dataTypeBytes < DTYPE_SIZE_B64) && ((lastAxisByte % DTYPE_SIZE_B64) == 0)) {
        OP_LOGD(context_->GetNodeName(), "DtypeImprove lastAxisByte %u, improve to DTYPE_SIZE_B64", lastAxisByte);
        return DTYPE_SIZE_B64 / dataTypeBytes;
    }
    if ((dataTypeBytes < DTYPE_SIZE_B32) && ((lastAxisByte % DTYPE_SIZE_B32) == 0)) {
        OP_LOGD(context_->GetNodeName(), "DtypeImprove lastAxisByte %u, improve to DTYPE_SIZE_B32", lastAxisByte);
        return DTYPE_SIZE_B32 / dataTypeBytes;
    }
    if ((dataTypeBytes < DTYPE_SIZE_B16) && ((lastAxisByte % DTYPE_SIZE_B16) == 0)) {
        OP_LOGD(context_->GetNodeName(), "DtypeImprove lastAxisByte %u, improve to DTYPE_SIZE_B16", lastAxisByte);
        return DTYPE_SIZE_B16 / dataTypeBytes;
    }
    return 0; // 不满足任何对齐条件, 不提升
}

void IndexNonContinuousTiling::ApplyDtypeImprove()
{
    // DV121 SIMT带宽提升: 根据ComputeMergeFactor算出的factor, 缩小shape/stride/length
    // accumulate模式不支持int4原子操作, 跳过提升 (与SIMT连续模板一致)
    if (isAccumulate) {
        return;
    }

    // 计算合并因子
    mergeFactor_ = ComputeMergeFactor();
    if (mergeFactor_ > 1) {
        int64_t lastDimIdx = static_cast<int64_t>(xShape_.GetDimNum()) - 1;
        int64_t lastDim = xShape_[lastDimIdx];

        // 安全检查: 尾维必须能被factor整除
        if (lastDim % static_cast<int64_t>(mergeFactor_) != 0) {
            mergeFactor_ = 1;
            return;
        }

        // 缩小尾维: 16个int8 → 1个b128
        // 例: xShape尾维 16 → 16/16 = 1
        xShape_[lastDimIdx] = lastDim / static_cast<int64_t>(mergeFactor_);

        // 缩小输入总元素数: 3200 → 200
        inputLength_ /= mergeFactor_;

        // 缩小输出总元素数
        // Index场景: outputLength来自output shape, 尾维与x一致, 要缩
        // IndexPutV2场景: outputLength来自value shape, 尾维与x一致, 也要缩
        // (SIMT连续模板对IndexPutV2也缩了outputLength)
        outputLength_ /= mergeFactor_;

        // 缩小stride: stride以元素为单位, 提升后元素类型变大(如int8→b128), 所有stride要除以factor
        // 例: xStride=[320,16,1] → [20,1,1]
        // 最后一维stride=1, 提升后1个b128元素间隔仍是1, 不用改
        // xStride_, yStride_, valueStride_ 都要同步缩小
        for (int64_t i = 0; i < lastDimIdx; i++) {
            xStride_[i] = xStride_[i] / static_cast<int64_t>(mergeFactor_);
            yStride_[i] = yStride_[i] / static_cast<int64_t>(mergeFactor_);
        }
        // IndexPutV2还需要缩小valueStride_
        if (isIndexPut_) {
            int64_t valueLastDimIdx = static_cast<int64_t>(valueShape_.GetDimNum()) - 1;
            for (int64_t i = 0; i < valueLastDimIdx; i++) {
                valueStride_[i] = valueStride_[i] / static_cast<int64_t>(mergeFactor_);
            }
        }
        OP_LOGI(context_->GetNodeName(), "DtypeImprove: mergeFactor=%lu, lastDim %ld -> %ld", mergeFactor_, lastDim,
                lastDim / static_cast<int64_t>(mergeFactor_));
    }
}

ge::graphStatus IndexNonContinuousTiling::DoOpTiling()
{
    // 步骤1: DV121 dtype提升(在CoalesceIndex之前, 因为提升改变了shape/stride)
    ApplyDtypeImprove();
    // 步骤2: 合并连续的索引维度(减少循环层数)
    CoalesceIndex();
    // 步骤3: 保存tiling data到共享内存供kernel读取
    SetTilingData();
    // 步骤4: 打印调试日志
    PrintTilingData();
    return ge::GRAPH_SUCCESS;
}

uint64_t IndexNonContinuousTiling::GetTilingKey() const
{
    uint32_t isOverlength = 0;
    uint32_t isPerf = 0;
    if (isIndexPut_) {
        isOverlength = inputLength_ > UINT32_MAX || outputLength_ > UINT32_MAX;
    } else {
        auto idxDtype = context_->GetInputDesc(paramIndicesIdx_)->GetDataType();
        isOverlength = inputLength_ > UINT32_MAX || outputLength_ > UINT32_MAX || idxDtype == ge::DT_INT64;
        isPerf = inputDimNum_ == tensorNum_ && inputDimNum_ != 1;
    }
    // 用mergeFactor_作为参数传给GenXDtype, 生成提升后的dtype枚举值
    // 例: int8的GenXDtype()=1, 传factor=16 → 1*16=16=INDEX_TPL_B128
    // 框架根据这个值选择b128类型的预编译kernel
    uint64_t xDtype = GenXDtype(mergeFactor_);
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
