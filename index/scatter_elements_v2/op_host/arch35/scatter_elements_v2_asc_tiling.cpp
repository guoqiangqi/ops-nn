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
 * \file scatter_elements_tiling.cc
 * \brief
 */

#include "scatter_elements_v2_asc_tiling.h"
#include <vector>
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"
#include "platform/platform_info.h"
#include "tiling/platform/platform_ascendc.h"
#include "error_util.h"
#include "scatter_elements_v2_base_tiling.h"

using namespace AscendC;
namespace optiling {
constexpr int64_t DATA_IDX = 0;
constexpr int64_t INDICES_IDX = 1;
constexpr int64_t UPDATES_IDX = 2;
constexpr int64_t ATTR_AXIS_IDX = 0;
constexpr int64_t ATTR_REDUCTION_IDX = 1;

constexpr uint64_t REDUCTION_NONE = 0;
constexpr uint64_t REDUCTION_ADD = 1;
constexpr uint64_t REDUCTION_MUL = 2;

constexpr int64_t DB_BUFFER = 1;
constexpr int64_t ACTIVE_NODES_NUM = 2;
constexpr int64_t GM_ALIGN = 512;
constexpr int64_t NON_DETERM_UB_MAX_SIZE = 65536; // 64K
constexpr int64_t MAX_THREAD_NUM = 512;
constexpr int64_t MAX_INT32_NUM = 2147483647;
constexpr int64_t MAX_INT16_NUM = 32767;              // int16 key 上限(keySize 分档阈值)
constexpr int64_t NON_DETERM_DCACHE_SIZE = 131072;    // 128K
constexpr int64_t DETERM_DCACHE_SIZE = 32768;         // 32K
constexpr int64_t ASCENDC_TOOLS_WORKSPACE = 16777216; // 16M
constexpr int64_t DETERM_DB_BUFFER = 2;
constexpr int64_t BASE_A_MIN_BYTES = 32;
constexpr int64_t ADAPTIVE_REDUCE_MIN_S = 32;
constexpr int64_t ADAPTIVE_REDUCE_SMALL_A_FACTOR = 2;
constexpr uint64_t ADAPTIVE_REDUCE_REPEAT_RATIO = 4;
constexpr int64_t INT64_LOCAL_ADD_REPEAT_RATIO = 200;
constexpr int64_t MIN_DATA_ELEMENTS_PER_CORE = 1024;
constexpr int64_t MIN_SORT_ELEMENTS_PER_CORE = 1024;
constexpr int64_t MIN_INDEX_BYTES_PER_CORE = 1024;
constexpr int64_t SMALL_SHAPE_SIMT_LANES = 64;
constexpr int64_t SMALL_SHAPE_MAX_UPDATES = 8192;
constexpr int16_t SMALL_SHAPE_MAX_RANK = 8;
constexpr int64_t SMALL_SHAPE_LOW_RANK_MAX_THREADS = 1024;
constexpr int64_t SIMT_UB_RES_SIZE = 640;
constexpr uint32_t MAX_SORT_SPACE = 10240;
constexpr int64_t PHASE_THREAD_NUM = 1024; // Phase1/Phase3 每核 stride-loop 粒度（按索引总数切核）
constexpr int64_t SORT_ADMIT_MID_OUTER_RATIO = 50;
constexpr int64_t SORT_ADMIT_HALF_CORE_RATIO = 2;
constexpr int64_t STATIC_UB_ESTIMATE = 512; // WithSorted SIMT strides/参数缓冲（SortLib tiling 预算扣除）

// tilingKey 前缀（与 apt.cpp 的 TILING_KEY_IS 宏对表）
constexpr uint64_t SCAC_ELE_DETERM_KEY_BASE = 1000000; // 确定性模板前缀基值（1xxxxxx）
constexpr uint64_t SCAC_ELE_SORT_KEY_PREFIX = 1000000; // 排序模板前缀提升步长（1xxxxxx → 2xxxxxx）

// === 阶段 7 快路（仅 ascend950）===
// 新 key 族：百位 reduction、千位 idxW、万位 addr64、个/十位 widthCode 与旧风格一致，
// 百万位区分族、十万位区分 mode（规则 9：编译期特化，禁止运行期 if(mode) 转发）。
constexpr uint64_t SCAC_ELE_FAST_KEY_BASE = 3000000;         // 3xxxxxx：C1 快路
constexpr uint64_t SCAC_ELE_FAST_KEY_STCG = 100000;          // C1MODE=1（CB1 asc_stcg）
constexpr uint64_t SCAC_ELE_FAST_KEY_SORTED = 500000;        // C1MODE=5（CB5 排序归并）
constexpr uint64_t SCAC_ELE_SMALL_SCALAR_KEY_BASE = 4000000; // 4xxxxxx：C2 小 M
constexpr uint64_t SCAC_ELE_SMALL_SCALAR_KEY_MODE = 100000;  // C2MODE=1（CB12）
constexpr uint64_t SCAC_ELE_HOT_ROW_KEY_MODE = 300000;       // C2MODE=3（CB13，43xxxxx）
constexpr int64_t M_SCALAR_MAX = 8192;
constexpr int64_t SMALL_SCALAR_MAX_CORES = 16; // R6: 16 blocks x 512 threads >= M_SCALAR_MAX
// CB13 hot-row constants; keep in sync with op_kernel/arch35/scatter_elements_hot_row.h.
constexpr int64_t HOT_ROW_SLAB_BYTES = 32736;
constexpr int64_t HOT_ROW_SMALL_SLAB_BYTES = 8160;
constexpr int64_t HOT_ROW_DESC_MAX_BYTES = 32768; // one DataCopyPad descriptor limit (CB5 §2)
constexpr int64_t HOT_ROW_UB_ALIGN = 32;
constexpr int64_t UB_STAGING_BUDGET = 112 * 1024;
constexpr int64_t FAST_MIN_ALL_AXIS = 1LL << 20;
constexpr int64_t FAST_DOMINANCE_DEN = 100;
constexpr int64_t FAST_DOMINANCE_NUM = 99;
constexpr int64_t SORTED_MIN_TILE_BITS = 14;
constexpr int64_t SORTED_MAX_BINS = 2048;
constexpr int64_t SORTED_MERGE_MAX_BYTES = 65536;
constexpr int64_t SORTED_ENTRY_BYTES_NARROW = 4;
constexpr int64_t SORTED_ENTRY_BYTES_WIDE = 8;
constexpr int64_t SORTED_CAP_MIN = 64;
constexpr int64_t SORTED_CAP_MAX = 2048;

static const std::set<ge::DataType> SCAT_ELE_NONE_DTYPE = {ge::DT_FLOAT,  ge::DT_FLOAT16, ge::DT_BF16, ge::DT_INT64,
                                                           ge::DT_INT32,  ge::DT_INT16,   ge::DT_INT8, ge::DT_UINT8,
                                                           ge::DT_DOUBLE, ge::DT_BOOL};
static const std::set<ge::DataType> SCAT_ELE_ADD_DTYPE = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16,
                                                          ge::DT_INT64, ge::DT_INT32,   ge::DT_INT16,
                                                          ge::DT_INT8,  ge::DT_UINT8,   ge::DT_BOOL};
static const std::set<ge::DataType> SCAT_ELE_ADD_DETERM_DTYPE = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
// 排序模板（WithSorted / tilingKey 前缀 2xxxxxx）add 的 dtype 白名单：在 FP16/FP32/BF16 基础上
// 放宽到 int8/int16/int32
static const std::set<ge::DataType> SCAT_ELE_SORT_DETERM_DTYPE = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16,
                                                                  ge::DT_INT8,  ge::DT_INT16,   ge::DT_INT32};
static const std::set<ge::DataType> SCAT_ELE_MUL_DTYPE = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_INT64,
                                                          ge::DT_INT32, ge::DT_INT16,   ge::DT_INT8, ge::DT_UINT8};

static const std::map<std::string, uint64_t> SCAT_ELE_REDUCTION = {{"none", 0}, {"add", 1}, {"mul", 2}};

template <typename T>
static std::string ToString(const T* value, size_t size)
{
    std::string r = "[";
    for (size_t i = 0; i < size; i++) {
        r = r + std::to_string(value[i]) + ", ";
    }
    r = r + "]";
    return r;
}

// WithSorted workspace 分段 128B 对齐
static int64_t WithSortedAlignUp128(int64_t value)
{
    constexpr int64_t align = 128;
    return (value + align - 1) / align * align;
}

bool ScatterElementsV2AscTiling::IsCapable() { return true; }

ge::graphStatus ScatterElementsV2AscTiling::GetPlatformInfo()
{
    auto compileInfo = reinterpret_cast<const ScatterElementsV2CompileInfoArch35*>(context_->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context_, compileInfo);
    totalCoreNum_ = compileInfo->totalCoreNum;
    platformUbSize_ = static_cast<int64_t>(compileInfo->ubSizePlatForm);
    if (platformUbSize_ <= DETERM_DCACHE_SIZE) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context_->GetNodeName(), "platformUbSize_, DETERM_DCACHE_SIZE",
            (std::to_string(platformUbSize_) + ", " + std::to_string(DETERM_DCACHE_SIZE)).c_str(),
            "platform UB size must be greater than deterministic DCache size");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ScatterElementsV2AscTiling::GetShapeAttrsInfo()
{
    auto const attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    auto axis = attrs->GetAttrPointer<int64_t>(ATTR_AXIS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, axis);
    int64_t dim = static_cast<int64_t>(*axis);

    auto dataShapePtr = context_->GetInputShape(DATA_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, dataShapePtr);
    auto dataShape = dataShapePtr->GetStorageShape();
    rank_ = static_cast<int16_t>(dataShape.GetDimNum());

    int16_t dimMax = std::max(-1 * rank_, rank_ - 1);
    int16_t dimMin = std::min(-1 * rank_, rank_ - 1);
    if (dim > dimMax || dim < dimMin) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "axis", std::to_string(dim).c_str(),
                                              "axis must be in range[-rank, rank-1]");
        return ge::GRAPH_FAILED;
    }

    dim_ = dim < 0 ? static_cast<int16_t>(dim) + rank_ : static_cast<int16_t>(dim);

    const char* reduction = attrs->GetAttrPointer<char>(ATTR_REDUCTION_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, reduction);
    std::string reductionStr = reduction;
    auto it = SCAT_ELE_REDUCTION.find(reductionStr);
    bool reductionInValid = it == SCAT_ELE_REDUCTION.end();
    if (reductionInValid) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "reduction", reductionStr.c_str(),
                                              "reduction must be in [none, add, mul]");
        return ge::GRAPH_FAILED;
    }
    reduction_ = it->second;

    if (CheckInputDtype() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    if (CheckInputShape() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    bool isDetermDtype = (reduction_ == REDUCTION_NONE) ||
                         (reduction_ == REDUCTION_ADD &&
                          SCAT_ELE_ADD_DETERM_DTYPE.find(dtype_) != SCAT_ELE_ADD_DETERM_DTYPE.end());
    if (!isScalarUpdates_ && context_->GetDeterministic() && isDetermDtype) {
        isDeterministic_ = 1;
    }

    if (!isScalarUpdates_ && reduction_ == REDUCTION_ADD && dtype_ == ge::DT_INT64 && dataShape.GetDimNum() == 1 &&
        dataAxis_ > 0 && allAxis_ > 0 && (allAxis_ - 1) / dataAxis_ >= INT64_LOCAL_ADD_REPEAT_RATIO) {
        auto* platformInfo = context_->GetPlatformInfo();
        if (platformInfo != nullptr && platform_ascendc::PlatformAscendC(platformInfo).GetSocVersion() ==
                                           platform_ascendc::SocVersion::ASCEND950) {
            isDeterministic_ = 1;
        }
    }

    // 全局排序模板 dtype/reduction 资格：none 支持所有合法 dtype，add 支持
    // FP16/FP32/BF16 + int8/int16/int32。实际选择仍由 DoOpTiling 中的生产准入决定。
    bool isSortDetermDtype = (reduction_ == REDUCTION_NONE) ||
                             (reduction_ == REDUCTION_ADD &&
                              SCAT_ELE_SORT_DETERM_DTYPE.find(dtype_) != SCAT_ELE_SORT_DETERM_DTYPE.end());
    if (!isScalarUpdates_ && context_->GetDeterministic() && isSortDetermDtype) {
        isSortDeterministic_ = 1;
    }

    // === 排序模板预计算（linear_index/srcPos 统一按 max(data, updates) 元素数定 key 宽）===
    indicesTotalNum_ = allAxis_;
    int64_t maxElem = dataAxis_ > updatesAxis_ ? dataAxis_ : updatesAxis_;
    keySize_ = (maxElem <= MAX_INT16_NUM) ? 2 : (maxElem <= MAX_INT32_NUM) ? 4 : 8;
    keyDtype_ = (keySize_ == 2) ? ge::DT_INT16 : (keySize_ == 4) ? ge::DT_INT32 : ge::DT_INT64;
    countMode_ = SortLib::IsInt32Safe(indicesTotalNum_) ? 0 : 1;
    // perm（排序索引）位宽跟随计数模式：countMode_=0 即元素数 <= 2^30，int32 可安全表示 [0, N)；
    // 否则用 int64 perm，避免索引截断。
    permSize_ = (countMode_ == 0) ? 4 : 8;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ScatterElementsV2AscTiling::CheckXDtype(const ge::DataType dtype)
{
    if (reduction_ == REDUCTION_NONE) {
        if (SCAT_ELE_NONE_DTYPE.find(dtype) == SCAT_ELE_NONE_DTYPE.end()) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                context_->GetNodeName(), "data", std::to_string(static_cast<int32_t>(dtype)).c_str(),
                "When reduction=none, dtype must be in [DT_FLOAT, DT_FLOAT16, DT_BF16, DT_INT64, DT_INT32, DT_INT16, "
                "DT_INT8, DT_UINT8, DT_DOUBLE, DT_BOOL]");
            return ge::GRAPH_FAILED;
        }
    } else if (reduction_ == REDUCTION_ADD) {
        if (SCAT_ELE_ADD_DTYPE.find(dtype) == SCAT_ELE_ADD_DTYPE.end()) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "data",
                                                  std::to_string(static_cast<int32_t>(dtype)).c_str(),
                                                  "When reduction=add, dtype must be in [DT_FLOAT, DT_FLOAT16, "
                                                  "DT_BF16, DT_INT64, DT_INT32, DT_INT16, DT_INT8, DT_UINT8, DT_BOOL]");
            return ge::GRAPH_FAILED;
        }
    } else if (reduction_ == REDUCTION_MUL) {
        if (SCAT_ELE_MUL_DTYPE.find(dtype) == SCAT_ELE_MUL_DTYPE.end()) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "data",
                                                  std::to_string(static_cast<int32_t>(dtype)).c_str(),
                                                  "When reduction=mul, dtype must be in [DT_FLOAT, DT_FLOAT16, "
                                                  "DT_BF16, DT_INT64, DT_INT32, DT_INT16, DT_INT8, DT_UINT8]");
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ScatterElementsV2AscTiling::CheckInputDtype()
{
    auto dataPtr = context_->GetInputDesc(DATA_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, dataPtr);
    dtype_ = dataPtr->GetDataType();
    ge::graphStatus ret = CheckXDtype(dtype_);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    typeSize_ = ge::GetSizeByDataType(dtype_);
    if (typeSize_ <= 0) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "data",
                                              std::to_string(static_cast<int32_t>(dtype_)).c_str(),
                                              "dtype size is invalid");
        return ge::GRAPH_FAILED;
    }

    auto indicesPtr = context_->GetInputDesc(INDICES_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, indicesPtr);
    indicesDtype_ = indicesPtr->GetDataType();
    bool dtypeInValid = indicesDtype_ != ge::DT_INT32 && indicesDtype_ != ge::DT_INT64;
    if (dtypeInValid) {
        OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "indices",
                                  std::to_string(static_cast<int32_t>(indicesDtype_)).c_str(),
                                  "indices dType must be in [DT_INT32, DT_INT64]");
        return ge::GRAPH_FAILED;
    }

    auto updatesPtr = context_->GetInputDesc(UPDATES_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, updatesPtr);
    auto updatesDtype = updatesPtr->GetDataType();
    if (updatesDtype != dtype_) {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            context_->GetNodeName(), "data, updates",
            (std::to_string(static_cast<int32_t>(dtype_)) + ", " + std::to_string(static_cast<int32_t>(updatesDtype)))
                .c_str(),
            "the dtype of data and updates must be same");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

bool ScatterElementsV2AscTiling::CompareShape(const gert::Shape& shape1, const gert::Shape& shape2, int16_t dim)
{
    int16_t inputShapeSize = static_cast<int16_t>(shape1.GetDimNum());
    for (int16_t i = 0; i < inputShapeSize; ++i) {
        if (i != dim) {
            if (shape1.GetDim(i) > shape2.GetDim(i)) {
                return false;
            }
        }
    }
    return true;
}

void ScatterElementsV2AscTiling::ComputeShape(const gert::Shape& dataShape, const gert::Shape& indicesShape,
                                              const gert::Shape& updatesShape)
{
    int16_t inputShapeSize = static_cast<int16_t>(dataShape.GetDimNum());
    int16_t j = inputShapeSize - 1;
    for (; j >= 0; j--) {
        if (dataShape.GetDim(j) != indicesShape.GetDim(j) || dataShape.GetDim(j) != updatesShape.GetDim(j)) {
            break;
        }
    }

    int16_t axisSame = j + 1;
    int16_t combAxis = std::max(axisSame, static_cast<int16_t>(dim_ + 1));
    for (int16_t i = 0; i < combAxis; ++i) {
        dataCurSize_.push_back(static_cast<uint64_t>(dataShape.GetDim(i)));
        indicesCurSize_.push_back(static_cast<uint64_t>(indicesShape.GetDim(i)));
        updatesCurSize_.push_back(static_cast<uint64_t>(updatesShape.GetDim(i)));
    }

    if (combAxis <= rank_ - 1) {
        uint64_t lastAxis = 1;
        for (int16_t i = combAxis; i < rank_; ++i) {
            lastAxis *= static_cast<uint64_t>(dataShape.GetDim(i));
        }

        dataCurSize_.push_back(lastAxis);
        indicesCurSize_.push_back(lastAxis);
        updatesCurSize_.push_back(lastAxis);
        rank_ = combAxis + 1;
    }
}

uint64_t ScatterElementsV2AscTiling::GetStride(const std::vector<uint64_t>& shapeList, int16_t start)
{
    if (start < 0 || start >= rank_) {
        return 0;
    }
    uint64_t stride = 1;
    for (int16_t i = start; i < rank_; ++i) {
        stride *= shapeList[i];
    }
    return stride;
}

void ScatterElementsV2AscTiling::ComputeStride()
{
    for (int16_t i = 0; i < rank_ - 1; ++i) {
        dataStride_[i] = GetStride(dataCurSize_, i + 1);
        indicesStride_[i] = GetStride(indicesCurSize_, i + 1);
        updatesStride_[i] = GetStride(updatesCurSize_, i + 1);
    }
}

void ScatterElementsV2AscTiling::CombineIndicesAxis()
{
    for (int16_t i = 0; i < dim_; ++i) {
        preAxis_ *= indicesCurSize_[i];
    }

    midAxis_ = indicesCurSize_[dim_];

    for (int16_t j = dim_ + 1; j < rank_; ++j) {
        afterAxis_ *= indicesCurSize_[j];
    }
    return;
}

ge::graphStatus ScatterElementsV2AscTiling::CheckInputShape()
{
    const char* opName_ = "ScatterElementsV2";
    auto dataShapePtr = context_->GetInputShape(DATA_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, dataShapePtr);
    auto dataShape = dataShapePtr->GetStorageShape();
    dataAxis_ = dataShape.GetShapeSize();

    auto indicesShapePtr = context_->GetInputShape(INDICES_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, indicesShapePtr);
    auto indicesShape = indicesShapePtr->GetStorageShape();
    int16_t indicesDimNum = static_cast<int16_t>(indicesShape.GetDimNum());
    allAxis_ = indicesShape.GetShapeSize();

    auto updatesShapePtr = context_->GetInputShape(UPDATES_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, updatesShapePtr);
    auto updatesShape = updatesShapePtr->GetStorageShape();
    int16_t updatesDimNum = static_cast<int16_t>(updatesShape.GetDimNum());
    updatesAxis_ = updatesShape.GetShapeSize();
    isScalarUpdates_ = updatesAxis_ == 1;

    if (indicesDimNum != rank_) {
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            opName_, "indices, data", (std::to_string(indicesDimNum) + ", " + std::to_string(rank_)).c_str(),
            "the dimNum of indices and data must be same");
        return ge::GRAPH_FAILED;
    }

    if (!isScalarUpdates_ && indicesDimNum != updatesDimNum) {
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            opName_, "indices, updates", (std::to_string(indicesDimNum) + ", " + std::to_string(updatesDimNum)).c_str(),
            "the dimNum of indices and updates must be same");
        return ge::GRAPH_FAILED;
    }

    if (!isScalarUpdates_ && !CompareShape(indicesShape, updatesShape)) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(opName_, "indices, data", "indices_shape, data_shape",
                                               "each indices shape dim must be less than data shape");
        return ge::GRAPH_FAILED;
    }

    if (!CompareShape(indicesShape, dataShape, dim_)) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            opName_, "indices, data", "indices_shape, data_shape",
            "the shape of indices must be less than or equal to the shape of data in each dimension except dim");
        return ge::GRAPH_FAILED;
    }

    // Compare the original shapes before ComputeShape folds trailing axes.
    indicesUpdatesSameShape_ = !isScalarUpdates_;
    for (int16_t i = 0; indicesUpdatesSameShape_ && i < indicesDimNum; ++i) {
        if (indicesShape.GetDim(i) != updatesShape.GetDim(i)) {
            indicesUpdatesSameShape_ = false;
            break;
        }
    }

    // Coalescing uses the logical broadcast shape. The physical updates count
    // remains one and never contributes an updates workspace in scalar mode.
    ComputeShape(dataShape, indicesShape, isScalarUpdates_ ? indicesShape : updatesShape);
    ComputeStride();

    // shapeMode：逐维比较原始 storage shape，任一维 data != indices → SUBSET(1)
    shapeMode_ = 0;
    for (int16_t i = 0; i < rank_; ++i) {
        if (dataShape.GetDim(i) != indicesShape.GetDim(i)) {
            shapeMode_ = 1;
            break;
        }
    }
    return ge::GRAPH_SUCCESS;
}

void ScatterElementsV2AscTiling::GetCastTypeSize()
{
    if (reduction_ == REDUCTION_ADD && (dtype_ == ge::DT_INT16 || dtype_ == ge::DT_INT8 || dtype_ == ge::DT_UINT8)) {
        castTypeSize_ = ge::GetSizeByDataType(ge::DT_INT32);
    } else if (reduction_ == REDUCTION_ADD && (dtype_ == ge::DT_BOOL)) {
        castTypeSize_ = ge::GetSizeByDataType(ge::DT_FLOAT16);
    }
}

bool ScatterElementsV2AscTiling::IsSmallScalarAdmitted() const
{
    if (!isSoc950_ || reduction_ != REDUCTION_NONE || isDeterministic_ != 0) {
        return false;
    }
    if (rank_ < 1 || rank_ > static_cast<int16_t>(4)) {
        return false;
    }
    // Measured refinement (R1 round, see docs/optimization-rounds.md): when dim is the last axis,
    // every update lands in one contiguous output row and the scalar stream serialises on that
    // row's cache lines (case1/3/13/14: 7.3-8.4us vs the SIMT path's 5.4-7.6us).  Keep those on
    // the existing SIMT path; route the spread-store shapes (dim != rank-1) to CB12.
    if (dim_ == rank_ - 1) {
        return false;
    }
    if (allAxis_ <= 0 || allAxis_ > M_SCALAR_MAX || allAxis_ > MAX_INT32_NUM || dataAxis_ > MAX_INT32_NUM) {
        return false;
    }
    if (typeSize_ != 1 && typeSize_ != 2 && typeSize_ != 4 && typeSize_ != 8) {
        return false;
    }
    if (indicesTypeSize_ != 4 && indicesTypeSize_ != 8) {
        return false;
    }
    return allAxis_ * (indicesTypeSize_ + static_cast<int64_t>(typeSize_)) <= UB_STAGING_BUDGET;
}

/**
 * @brief CB13 admission: reduction=none, deterministic=0 and every update lands in output row 0
 *        (dim is the last axis and all leading extents of indices are 1).  Probe combo-CB13
 *        measured 1.85-2.37us vs 6.9-8.9us for the SIMT path on case1/3/13/14.
 */
bool ScatterElementsV2AscTiling::IsHotRowAdmitted() const
{
    if (!isSoc950_ || reduction_ != REDUCTION_NONE || isDeterministic_ != 0) {
        return false;
    }
    if (rank_ < 1 || rank_ > static_cast<int16_t>(TILING_ARRAY_LEN) || dim_ != rank_ - 1) {
        return false;
    }
    if (allAxis_ <= 0 || allAxis_ > M_SCALAR_MAX || allAxis_ > MAX_INT32_NUM || dataAxis_ > MAX_INT32_NUM) {
        return false;
    }
    if (typeSize_ != 1 && typeSize_ != 2 && typeSize_ != 4 && typeSize_ != 8) {
        return false;
    }
    if (indicesTypeSize_ != 4 && indicesTypeSize_ != 8) {
        return false;
    }
    // Leading extents of indices all 1 <=> indicesStride[0] == allAxis (rank>1).  Then the only
    // written output coordinate is row 0 and the flattened update offset is the linear index.
    if (rank_ > 1 && indicesStride_[0] != static_cast<uint64_t>(allAxis_)) {
        return false;
    }
    if (allAxis_ * indicesTypeSize_ >= HOT_ROW_DESC_MAX_BYTES ||
        allAxis_ * static_cast<int64_t>(typeSize_) >= HOT_ROW_DESC_MAX_BYTES) {
        return false;
    }
    const int64_t rowLen = (rank_ == 1) ? dataAxis_ : static_cast<int64_t>(dataStride_[rank_ - 2]);
    if (rowLen <= 0) {
        return false;
    }
    const int64_t rowBytes = rowLen * static_cast<int64_t>(typeSize_);
    const int64_t slabBytes = (rowBytes > HOT_ROW_SLAB_BYTES) ? HOT_ROW_SMALL_SLAB_BYTES : HOT_ROW_SLAB_BYTES;
    const int64_t slabs = (rowBytes + slabBytes - 1) / slabBytes;
    if (slabs <= 0 || slabs > totalCoreNum_) {
        return false;
    }
    const int64_t localBytes =
        HOT_ROW_SLAB_BYTES + Ops::Base::CeilAlign(allAxis_ * indicesTypeSize_, HOT_ROW_UB_ALIGN) +
        Ops::Base::CeilAlign(allAxis_ * static_cast<int64_t>(typeSize_), HOT_ROW_UB_ALIGN);
    return localBytes + NON_DETERM_DCACHE_SIZE + SIMT_UB_RES_SIZE <= platformUbSize_;
}

bool ScatterElementsV2AscTiling::IsFastStoreAdmitted() const
{
    if (!isSoc950_ || reduction_ != REDUCTION_NONE || isDeterministic_ != 0) {
        return false;
    }
    if (rank_ != 1 || dim_ != 0) {
        return false;
    }
    if (allAxis_ < FAST_MIN_ALL_AXIS || allAxis_ > MAX_INT32_NUM || dataAxis_ > MAX_INT32_NUM ||
        updatesAxis_ > MAX_INT32_NUM) {
        return false;
    }
    if (allAxis_ * FAST_DOMINANCE_DEN < dataAxis_ * FAST_DOMINANCE_NUM) {
        return false;
    }
    if (typeSize_ != 1 && typeSize_ != 2 && typeSize_ != 4) {
        return false;
    }
    return indicesTypeSize_ == 4 || indicesTypeSize_ == 8;
}

bool ScatterElementsV2AscTiling::IsSortedWriteAdmitted() const
{
    if (!IsFastStoreAdmitted()) {
        return false;
    }
    // Round-3 measured scope: CB5 beats CB1 only for 2-byte data (final 686.5 vs 841.5,
    // 800.6 vs 966.9, 1990.0 vs 2039.2 us).  W=4 (case10, 8B bucket entries) and W=1
    // (case11, 74M elements + double-slab merge) are slower, so they stay on CB1.
    if (typeSize_ != 2) {
        return false;
    }
    int64_t tileBits = SORTED_MIN_TILE_BITS;
    int64_t tiles = (dataAxis_ + (static_cast<int64_t>(1) << tileBits) - 1) >> tileBits;
    while (tiles > SORTED_MAX_BINS && tileBits < 31) {
        ++tileBits;
        tiles = (dataAxis_ + (static_cast<int64_t>(1) << tileBits) - 1) >> tileBits;
    }
    if (tiles <= 0 || tiles > SORTED_MAX_BINS) {
        return false;
    }
    // The merge buffer holds one full bucket tile; keep tileSize*W <= 64KB so a fixed UB
    // allocation covers every routed shape.
    if ((static_cast<int64_t>(1) << tileBits) * static_cast<int64_t>(typeSize_) > SORTED_MERGE_MAX_BYTES) {
        return false;
    }
    // Narrow entries pack (low index bits << 16 | value); the low part is limited to 16 bits.
    if (typeSize_ <= 2 && tileBits > 16) {
        return false;
    }
    return true;
}

uint32_t ScatterElementsV2AscTiling::GetMaxSortTmpBuf(int64_t sortDim)
{
    std::vector<int64_t> shapeVec = {sortDim};
    ge::Shape srcShape(shapeVec);
    AscendC::SortConfig config;
    config.type = AscendC::SortType::RADIX_SORT;
    config.isDescend = false;
    config.hasSrcIndex = false;
    config.hasDstIndex = true;
    uint32_t maxValue = 0;
    uint32_t minValue = 0;
    GetSortMaxMinTmpSize(srcShape, indicesDtype_, ge::DT_UINT32, false, config, maxValue, minValue);
    return maxValue;
}

int64_t ScatterElementsV2AscTiling::GetSortTileBufferSize(int64_t sortDim, uint32_t* sortSharedBufSize)
{
    if (sortDim <= 0) {
        return -1;
    }
    uint32_t sortTmpSize = GetMaxSortTmpBuf(sortDim);
    if (sortSharedBufSize != nullptr) {
        *sortSharedBufSize = sortTmpSize;
    }
    return Ops::Base::CeilAlign(sortDim * indicesTypeSize_, ubBlockSize_) * DETERM_DB_BUFFER + // indicesQue
           Ops::Base::CeilAlign(sortDim * indicesTypeSize_, ubBlockSize_) +                    // sortedKeyBuf
           Ops::Base::CeilAlign(sortDim * static_cast<int64_t>(sizeof(uint32_t)), ubBlockSize_) +
           Ops::Base::CeilAlign(static_cast<int64_t>(sortTmpSize), ubBlockSize_); // sharedTmpBuf
}

bool ScatterElementsV2AscTiling::CanFitSortDim(int64_t sortDim, uint32_t* sortSharedBufSize)
{
    int64_t requiredSize = GetSortTileBufferSize(sortDim, sortSharedBufSize);
    return requiredSize > 0 && requiredSize <= ubSize_;
}

bool ScatterElementsV2AscTiling::CanUseAdaptiveReduce(int64_t localADim, int64_t minBaseA)
{
    if (!isDeterministic_ || isSortDeterm_ || reduction_ != REDUCTION_ADD ||
        (dtype_ != ge::DT_FLOAT && dtype_ != ge::DT_FLOAT16 && dtype_ != ge::DT_BF16) ||
        baseS_ < ADAPTIVE_REDUCE_MIN_S || localADim <= 0) {
        return false;
    }
    const uint64_t axisAndAfter = dim_ == 0 ? static_cast<uint64_t>(dataAxis_) : dataStride_[dim_ - 1];
    const uint64_t axisStride = dim_ == rank_ - 1 ? 1 : dataStride_[dim_];
    if (axisStride == 0 || axisAndAfter / axisStride == 0) {
        return false;
    }
    const uint64_t selfAxisSize = axisAndAfter / axisStride;
    if (baseA_ > ADAPTIVE_REDUCE_SMALL_A_FACTOR * minBaseA &&
        static_cast<uint64_t>(midAxis_) / selfAxisSize < ADAPTIVE_REDUCE_REPEAT_RATIO) {
        return false;
    }
    // Fitting the complete per-core input in UB does not bound the length of
    // a duplicate-index chain. Let the runtime sampler choose the group size
    // for eligible small-A inputs as well; short S blocks retain their fallback.
    return true;
}

/**
 * @brief Find the largest candidate in [baseSizeStart, baseSizeEnd] for which
 *        candidate * fixedFactor and its radix-sort temporary buffers fit in UB.
 */
int64_t ScatterElementsV2AscTiling::FindMaxBaseSize(int64_t baseSizeStart, int64_t baseSizeEnd, int64_t fixedFactor)
{
    if (baseSizeStart <= 0 || baseSizeEnd < baseSizeStart || fixedFactor <= 0) {
        return 0;
    }
    int64_t bestBaseSize = 0;
    while (baseSizeStart <= baseSizeEnd) {
        int64_t baseSizeMid = baseSizeStart + (baseSizeEnd - baseSizeStart) / 2;
        int64_t sortDim = baseSizeMid * fixedFactor;
        if (CanFitSortDim(sortDim)) {
            bestBaseSize = baseSizeMid;
            baseSizeStart = baseSizeMid + 1;
        } else {
            baseSizeEnd = baseSizeMid - 1;
        }
    }
    return bestBaseSize;
}

// int8/uint8/bool 支持多维，其他整数类型保持原来的一维准入条件。
bool ScatterElementsV2AscTiling::IsSortAdmittedInt() const
{
    if (dtype_ == ge::DT_INT8 || dtype_ == ge::DT_UINT8 || dtype_ == ge::DT_BOOL) {
        return rank_ <= 8;
    }
    return rank_ == 1;
}

// 浮点类型仅在原局部确定性模板明显吃不满核时进入全局排序。
bool ScatterElementsV2AscTiling::IsSortAdmittedFloat(int64_t aAxisCoreNum) const
{
    return aAxisCoreNum * SORT_ADMIT_HALF_CORE_RATIO < totalCoreNum_;
}

bool ScatterElementsV2AscTiling::IsSortTemplateAdmitted(int64_t aAxisCoreNum) const
{
    if (!isSortDeterministic_) {
        return false;
    }
    int64_t outerAxisNum = preAxis_ * afterAxis_;
    if (midAxis_ / SORT_ADMIT_MID_OUTER_RATIO < outerAxisNum) {
        return false;
    }
    bool isIntDtype = dtype_ == ge::DT_INT8 || dtype_ == ge::DT_UINT8 || dtype_ == ge::DT_BOOL ||
                      dtype_ == ge::DT_INT16 || dtype_ == ge::DT_INT32 || dtype_ == ge::DT_INT64;
    bool isFloatDtype = dtype_ == ge::DT_FLOAT || dtype_ == ge::DT_FLOAT16 || dtype_ == ge::DT_BF16 ||
                        dtype_ == ge::DT_DOUBLE;
    if (isIntDtype) {
        if (!IsSortAdmittedInt()) {
            return false;
        }
    } else if (isFloatDtype) {
        if (!IsSortAdmittedFloat(aAxisCoreNum)) {
            return false;
        }
    } else {
        return false;
    }

    int64_t normBlockData = std::max(Ops::Base::CeilDiv(indicesTotalNum_, totalCoreNum_), MIN_SORT_ELEMENTS_PER_CORE);
    int64_t idxNumCoreNum = Ops::Base::CeilDiv(indicesTotalNum_, normBlockData);
    return idxNumCoreNum > aAxisCoreNum;
}

void ScatterElementsV2AscTiling::ComputeSmallShapeLaunch()
{
    const int64_t warpCount = Ops::Base::CeilDiv(allAxis_, SMALL_SHAPE_SIMT_LANES);
    int64_t coreNum = 1;
    // Balance cores and 64-lane groups per core instead of fixing updates per
    // core. Spreading every group across cores amplifies duplicate-index writes.
    while (coreNum * coreNum < warpCount) {
        ++coreNum;
    }
    // With one index row and axis 0, distinct columns cannot write the same
    // element. More cores help random row accesses without duplicate writers.
    if (rank_ == 2 && dim_ == 0 && allAxis_ == static_cast<int64_t>(indicesStride_[0])) {
        coreNum = warpCount;
    }
    coreNum = std::min(coreNum, totalCoreNum_);
    const int64_t maxThreads = rank_ <= 2 ? SMALL_SHAPE_LOW_RANK_MAX_THREADS : MAX_THREAD_NUM;
    smallShapeThreadNum_ = std::min(
        maxThreads, Ops::Base::CeilAlign(Ops::Base::CeilDiv(allAxis_, coreNum), SMALL_SHAPE_SIMT_LANES));
    // Thread alignment can leave whole cores idle, especially at the hardware
    // core limit. Keep only cores that receive at least one update.
    usedCoreNum_ = std::min(coreNum, Ops::Base::CeilDiv(allAxis_, smallShapeThreadNum_));
}

ge::graphStatus ScatterElementsV2AscTiling::DoFastPathTiling()
{
    CombineIndicesAxis();
    tilingData_.set_hotSlabBytes(0);
    if (useHotRow_) {
        const int64_t rowLen = (rank_ == 1) ? dataAxis_ : static_cast<int64_t>(dataStride_[rank_ - 2]);
        const int64_t rowBytes = rowLen * static_cast<int64_t>(typeSize_);
        // R6 sweep: 4KB vs 8KB slabs for the >32KB row branch is inside noise on case14
        // (-1.5% while the unaffected cases moved -2.2..-2.8% in the same window), so the
        // shipped 8KB rule stays.
        const int64_t slabBytes = (rowBytes > HOT_ROW_SLAB_BYTES) ? HOT_ROW_SMALL_SLAB_BYTES : HOT_ROW_SLAB_BYTES;
        const int64_t slabs = (rowBytes + slabBytes - 1) / slabBytes;
        usedCoreNum_ = slabs;
        indicesUsedCoreNum_ = slabs;
        indicesNormBlockData_ = slabs;
        indicesTailBlockData_ = 0;
        tilingData_.set_hotSlabBytes(slabBytes);
        fastLocalMemorySize_ =
            HOT_ROW_SLAB_BYTES + Ops::Base::CeilAlign(allAxis_ * indicesTypeSize_, HOT_ROW_UB_ALIGN) +
            Ops::Base::CeilAlign(allAxis_ * static_cast<int64_t>(typeSize_), HOT_ROW_UB_ALIGN) + SIMT_UB_RES_SIZE;
    } else if (useSmallScalar_) {
        // R6: the delivery kernel duration of these <=8192-element shapes is dominated by a
        // per-block fixed cost (an empty 56-block kernel is 1.261us vs 0.863us for one block,
        // D0-8) and 16 blocks * 512 threads already covers M_SCALAR_MAX in a single pass.
        // Same-window sweep (probe R6): case8 -7%, case12 -12%, case9 -12% at 16 blocks vs 56.
        scalarUsedCoreNum_ = std::min(std::min(totalCoreNum_, SMALL_SCALAR_MAX_CORES),
                                      std::max(static_cast<int64_t>(1), allAxis_));
        scalarChunk_ = Ops::Base::CeilDiv(allAxis_, scalarUsedCoreNum_);
        usedCoreNum_ = scalarUsedCoreNum_;
        indicesUsedCoreNum_ = scalarUsedCoreNum_;
        indicesNormBlockData_ = scalarChunk_;
        indicesTailBlockData_ = allAxis_ - (scalarUsedCoreNum_ - 1) * scalarChunk_;
        // Per-core staging is chunk*(idxW+W) <= a few KB; 64KB leaves the rest as DCache.
        fastLocalMemorySize_ = 64 * 1024 + SIMT_UB_RES_SIZE;
    } else {
        fastUsedCoreNum_ = std::min(
            totalCoreNum_, std::max(static_cast<int64_t>(1), Ops::Base::CeilDiv(allAxis_, MIN_DATA_ELEMENTS_PER_CORE)));
        usedCoreNum_ = fastUsedCoreNum_;
        indicesUsedCoreNum_ = fastUsedCoreNum_;
        indicesNormBlockData_ = Ops::Base::CeilDiv(allAxis_, fastUsedCoreNum_);
        indicesTailBlockData_ = allAxis_ - (fastUsedCoreNum_ - 1) * indicesNormBlockData_;
        if (useSortedWrite_) {
            int64_t tileBits = SORTED_MIN_TILE_BITS;
            int64_t tileSize = static_cast<int64_t>(1) << tileBits;
            sortedTiles_ = (dataAxis_ + tileSize - 1) >> tileBits;
            while (sortedTiles_ > SORTED_MAX_BINS) {
                ++tileBits;
                tileSize = static_cast<int64_t>(1) << tileBits;
                sortedTiles_ = (dataAxis_ + tileSize - 1) >> tileBits;
            }
            sortedTileBits_ = tileBits;
            sortedEntryBytes_ = (typeSize_ <= 2) ? SORTED_ENTRY_BYTES_NARROW : SORTED_ENTRY_BYTES_WIDE;
            // Expected bucket occupancy for a random index stream is tileSize / cores; 2x headroom
            // absorbs the Poisson tail, overflow still has a correct direct-store fallback.
            const int64_t expected = Ops::Base::CeilDiv(std::max(static_cast<int64_t>(1), indicesNormBlockData_) * tileSize,
                                                       std::max(static_cast<int64_t>(1), dataAxis_));
            // 1.5x the Poisson mean keeps the max bucket occupancy of the real cases well under
            // CAP (case5/6: mean 147 -> max ~215 with CAP 256; case7/10: mean 293 -> max ~390
            // with CAP 512; case11: mean 1171 -> max ~1360 with CAP 2048).  Overflow is still
            // correct via the direct-store fallback.
            int64_t cap = SORTED_CAP_MIN;
            while (cap < expected * 3 / 2 && cap < SORTED_CAP_MAX) {
                cap <<= 1;
            }
            sortedCap_ = cap;
            int64_t capShift = 0;
            while ((static_cast<int64_t>(1) << capShift) < cap) {
                ++capShift;
            }
            const int64_t entriesBytes =
                WithSortedAlignUp128(sortedTiles_ * fastUsedCoreNum_ * sortedCap_ * sortedEntryBytes_);
            const int64_t countsBytes = WithSortedAlignUp128(sortedTiles_ * fastUsedCoreNum_ *
                                                             static_cast<int64_t>(sizeof(uint32_t)));
            sortedWsBytes_ = entriesBytes + countsBytes;
            // 64KB bucket buffer + 32KB copy buffer + 8KB per-core counters + slack; the
            // remaining UB stays available as SIMT DCache for the streaming Phase A loads.
            sortedLocalMemorySize_ = 112 * 1024;
            fastLocalMemorySize_ = sortedLocalMemorySize_;
            tilingData_.sortTiling.set_indicesTotalNum(allAxis_);
            tilingData_.sortTiling.set_keySize(static_cast<int64_t>(typeSize_));
            tilingData_.sortTiling.set_permSize(sortedEntryBytes_);
            tilingData_.sortTiling.set_countMode(static_cast<int32_t>(sortedTileBits_));
            tilingData_.sortTiling.set_shapeMode(0);
            tilingData_.sortTiling.set_dimNormalized(dim_);
            tilingData_.sortTiling.set_sortUsedCoreNum(static_cast<uint32_t>(fastUsedCoreNum_));
            tilingData_.sortTiling.set_numTileData(static_cast<uint32_t>(sortedCap_));
            tilingData_.sortTiling.set_tileCount(static_cast<uint32_t>(sortedTiles_));
            tilingData_.sortTiling.set_activeCores(static_cast<uint32_t>(fastUsedCoreNum_));
            tilingData_.sortTiling.set_tmpUbSize(static_cast<uint32_t>(capShift));
            tilingData_.sortTiling.set_isSingleCore(0);
            tilingData_.sortTiling.set_wsLinearIdxOff(0);
            tilingData_.sortTiling.set_wsSortedOff(static_cast<uint64_t>(entriesBytes));
            tilingData_.sortTiling.set_wsPermOff(0);
            tilingData_.sortTiling.set_wsSrcPosOff(0);
        } else {
            // CB1 has no UB buffers, but it still streams idx/updates through SIMT DCache;
            // keep the 128KB DCache reservation of the existing non-deterministic path.
            fastLocalMemorySize_ = platformUbSize_ - NON_DETERM_DCACHE_SIZE;
        }
    }

    tilingData_.set_dim(dim_);
    tilingData_.set_rank(rank_);
    tilingData_.set_loopLength(loopLength_);
    tilingData_.set_allAxis(allAxis_);
    tilingData_.set_dataAxis(dataAxis_);
    tilingData_.set_updatesAxis(updatesAxis_);
    tilingData_.set_indicesUpdatesSameShape(indicesUpdatesSameShape_);
    tilingData_.set_dataStride(dataStride_);
    tilingData_.set_indicesStride(indicesStride_);
    tilingData_.set_updatesStride(updatesStride_);
    tilingData_.set_preAxis(preAxis_);
    tilingData_.set_midAxis(midAxis_);
    tilingData_.set_afterAxis(afterAxis_);
    tilingData_.set_indicesNormBlockData(indicesNormBlockData_);
    tilingData_.set_indicesUsedCoreNum(indicesUsedCoreNum_);
    tilingData_.set_indicesTailBlockData(indicesTailBlockData_);
    tilingData_.set_baseS(baseS_);
    tilingData_.set_baseA(baseA_);
    tilingData_.set_isDeterministic(isDeterministic_);
    tilingData_.set_sortSharedBufSize(0);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ScatterElementsV2AscTiling::DoOpTiling()
{
    indicesTypeSize_ = ge::GetSizeByDataType(indicesDtype_);
    if (indicesTypeSize_ <= 0) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "indices",
                                              std::to_string(static_cast<int32_t>(indicesDtype_)).c_str(),
                                              "the size of indices dtype is invalid");
        return ge::GRAPH_FAILED;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
    isSoc950_ = (ascendcPlatform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND950);

    useHotRow_ = IsHotRowAdmitted();
    useSmallScalar_ = !useHotRow_ && IsSmallScalarAdmitted();
    // C1 order: CB5 (sorted write) is the measured winner; CB1 (asc_stcg) stays as the compiled
    // fallback and is selected only when the CB5 admission (bins/UB budget) rejects the shape.
    useSortedWrite_ = !useSmallScalar_ && !useHotRow_ && IsSortedWriteAdmitted();
    useFastStore_ = !useSmallScalar_ && !useHotRow_ && !useSortedWrite_ && IsFastStoreAdmitted();
    if (useHotRow_ || useSmallScalar_ || useFastStore_ || useSortedWrite_) {
        return DoFastPathTiling();
    }

    int64_t usedCoreNumAlignTotal = Ops::Base::CeilDiv(allAxis_, MAX_THREAD_NUM);
    usedCoreNumAlignTotal = std::min(usedCoreNumAlignTotal, totalCoreNum_);

    int64_t usedCoreNumAlignData = Ops::Base::CeilDiv(dataAxis_, static_cast<int64_t>(totalCoreNum_));
    usedCoreNumAlignData = std::max(usedCoreNumAlignData, MIN_DATA_ELEMENTS_PER_CORE);
    usedCoreNumAlignData = Ops::Base::CeilDiv(dataAxis_, usedCoreNumAlignData);

    usedCoreNum_ = usedCoreNumAlignTotal > usedCoreNumAlignData ? usedCoreNumAlignTotal : usedCoreNumAlignData;
    if (CanUseSmallShapeFast()) {
        ComputeSmallShapeLaunch();
    }

    const int64_t localDcacheSize = isDeterministic_ ? DETERM_DCACHE_SIZE : NON_DETERM_DCACHE_SIZE;
    const int64_t localReservedSize = localDcacheSize + SIMT_UB_RES_SIZE;
    if (platformUbSize_ <= localReservedSize) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context_->GetNodeName(), "platformUbSize_, localReservedSize",
            (std::to_string(platformUbSize_) + ", " + std::to_string(localReservedSize)).c_str(),
            "platform UB size must be greater than DCache plus the reserved local memory size");
        return ge::GRAPH_FAILED;
    }
    // ubSize_ is the tile budget consumed by local queues/buffers. The 640-byte
    // SIMT reservation is added back only when SetLocalMemorySize is called.
    ubSize_ = platformUbSize_ - localReservedSize;
    if (!isDeterministic_) {
        ubSize_ = std::min(ubSize_, NON_DETERM_UB_MAX_SIZE);
    }
    GetCastTypeSize();
    int64_t ubLength = 0;
    if (reduction_ == REDUCTION_ADD &&
        (dtype_ == ge::DT_INT16 || dtype_ == ge::DT_INT8 || dtype_ == ge::DT_UINT8 || dtype_ == ge::DT_BOOL)) {
        ubLength = ubSize_ / DB_BUFFER / ACTIVE_NODES_NUM / castTypeSize_;
    } else {
        ubLength = ubSize_ / DB_BUFFER / typeSize_;
    }
    int64_t oneBlockNum = Ops::Base::GetUbBlockSize(context_) / typeSize_;
    loopLength_ = Ops::Base::FloorAlign(ubLength, oneBlockNum);
    // 公共基础：原确定性模板与排序模板都要 pre/mid/afterAxis 与 indices 基础字段。
    if (isDeterministic_ || isSortDeterministic_) {
        CombineIndicesAxis();
        indicesTypeSize_ = ge::GetSizeByDataType(indicesDtype_);
        if (indicesTypeSize_ <= 0) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "indices",
                                                  std::to_string(static_cast<int32_t>(indicesDtype_)).c_str(),
                                                  "the size of indices dtype is invalid");
            return ge::GRAPH_FAILED;
        }
    }

    // === 局部确定性模板：先在 baseA 至少占 32B 的约束下最大化 baseS。===
    int64_t localADim = 0;
    int64_t minBaseA = 0;
    int64_t maxSortDim = 0;
    if (isDeterministic_) {
        ubBlockSize_ = Ops::Base::GetUbBlockSize(context_);
        minBaseA = std::max(Ops::Base::CeilDiv(BASE_A_MIN_BYTES, indicesTypeSize_), static_cast<int64_t>(1));
        int64_t sortElementSize = indicesTypeSize_ * (DETERM_DB_BUFFER + 1) + sizeof(uint32_t);
        maxSortDim = ubSize_ / sortElementSize;
        int64_t maxBaseS = maxSortDim / minBaseA;
        baseS_ = FindMaxBaseSize(1, std::min(midAxis_, maxBaseS), minBaseA);
        if (baseS_ > 0 && dtype_ == ge::DT_INT64 && reduction_ == REDUCTION_ADD) {
            const int64_t sTileCount = Ops::Base::CeilDiv(midAxis_, baseS_);
            const int64_t sTilesPerCore = Ops::Base::CeilDiv(sTileCount, usedCoreNum_);
            indicesNormBlockData_ = sTilesPerCore > midAxis_ / baseS_ ? midAxis_ : sTilesPerCore * baseS_;
            indicesUsedCoreNum_ = Ops::Base::CeilDiv(midAxis_, indicesNormBlockData_);
            indicesTailBlockData_ = midAxis_ - (indicesUsedCoreNum_ - 1) * indicesNormBlockData_;
            usedCoreNum_ = indicesUsedCoreNum_;
            localADim = 1;
        } else if (baseS_ > 0) {
            int64_t aSplitDim = afterAxis_;
            if (preAxis_ > afterAxis_) {
                aSplitDim = preAxis_;
            }
            indicesNormBlockData_ = Ops::Base::CeilDiv(aSplitDim, usedCoreNum_);
            int64_t tmpSize = baseS_;
            int64_t otherADim = 1;
            bool isPatternASA = afterAxis_ != 1 && preAxis_ != 1;
            if (isPatternASA) {
                if (preAxis_ > afterAxis_) {
                    otherADim = afterAxis_;
                } else {
                    otherADim = preAxis_;
                }
                tmpSize *= otherADim;
            }
            // Enforce the minimum valid flattened A before splitting cores,
            // not only when allocating the UB tile. For ASA, one position on
            // the split axis contributes otherADim independent A positions.
            // A globally undersized input and the final core may remain tails.
            const int64_t minSplitA = Ops::Base::CeilDiv(minBaseA, otherADim);
            indicesNormBlockData_ = std::max(
                std::max(indicesNormBlockData_, minSplitA),
                static_cast<int64_t>(MIN_INDEX_BYTES_PER_CORE / indicesTypeSize_ / tmpSize));
            indicesUsedCoreNum_ = Ops::Base::CeilDiv(aSplitDim, indicesNormBlockData_);
            indicesTailBlockData_ = aSplitDim - (indicesUsedCoreNum_ - 1) * indicesNormBlockData_;
            localADim = indicesUsedCoreNum_ == 1 ? indicesTailBlockData_ : indicesNormBlockData_;
            if (isPatternASA) {
                if (preAxis_ > afterAxis_) {
                    localADim *= afterAxis_;
                } else {
                    localADim *= preAxis_;
                }
            }
        }
    }

    // 全局排序仅沿用生产准入条件；局部 baseS 是否覆盖完整 scatter 轴不改变模板路由。
    bool shouldUseGlobalSort = isSortDeterministic_ && IsSortTemplateAdmitted(indicesUsedCoreNum_);
    if (shouldUseGlobalSort) {
        isSortDeterm_ = true;
        const int64_t globalSortUbSize = platformUbSize_ - STATIC_UB_ESTIMATE;
        // SortLib 单核/多核自动切换：总元素数小且能塞下则 isSingleCore，否则多核 radix。
        sortR_ = SortLib::SortTilingCompute(indicesTotalNum_, totalCoreNum_, static_cast<uint64_t>(globalSortUbSize),
                                            static_cast<uint32_t>(keySize_), static_cast<uint32_t>(permSize_),
                                            countMode_ == 0, keyDtype_);
        if (sortR_.errCode != SortLib::SORT_TILING_OK) {
            // 库报错（UB 不足最小内核）时回落原确定性模板（1xxxxxx 前缀），
            // 避免无效核数/workspace 泄漏。
            isSortDeterm_ = false;
            sortR_ = SortLib::SortTilingResult{};
        } else {
            globalSortLocalMemorySize_ = globalSortUbSize - SortLib::DCACHE_SIZE;
        }
    }

    if (!isSortDeterm_ && isDeterministic_) {
        if (baseS_ <= 0) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "baseS_", std::to_string(baseS_).c_str(),
                                                  "cannot fit the minimum deterministic sort tile in local memory");
            return ge::GRAPH_FAILED;
        }
        int64_t maxBaseAByCapacity = maxSortDim / baseS_;
        int64_t maxBaseA = std::min(std::max(localADim, minBaseA), maxBaseAByCapacity);
        baseA_ = FindMaxBaseSize(minBaseA, maxBaseA, baseS_);
        if (baseA_ <= 0) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "baseA_", std::to_string(baseA_).c_str(),
                                                  "cannot satisfy the 32-byte minimum baseA in local memory");
            return ge::GRAPH_FAILED;
        }
        int64_t sortDim = baseS_ * baseA_;
        if (!CanFitSortDim(sortDim, &sortSharedBufSize_)) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "sortDim", std::to_string(sortDim).c_str(),
                                                  "deterministic sort tile exceeds local memory");
            return ge::GRAPH_FAILED;
        }
    }

    if (isSortDeterm_) {
        multiSortWsBytes_ = sortR_.workspaceBytes;
        sortUsedCoreNum_ = (sortR_.coreNumNeed > 0) ? static_cast<int64_t>(sortR_.coreNumNeed) : 1;

        // workspace 布局（各段 128B 对齐，与 kernel Init 严格对应）
        int64_t n = indicesTotalNum_;
        wsLinearIdxOff_ = WithSortedAlignUp128(multiSortWsBytes_);
        wsSortedOff_ = WithSortedAlignUp128(wsLinearIdxOff_ + n * keySize_);
        wsPermOff_ = WithSortedAlignUp128(wsSortedOff_ + n * keySize_);
        wsUserSize_ = wsPermOff_ + n * permSize_; // linearIdx + sorted + perm 基准
        if (shapeMode_ == 1) {
            wsSrcPosOff_ = WithSortedAlignUp128(wsUserSize_);
            wsUserSize_ = wsSrcPosOff_ + n * keySize_;
        } else {
            wsSrcPosOff_ = 0;
        }
    }

    enableAdaptiveReduce_ = CanUseAdaptiveReduce(localADim, minBaseA);
    tilingData_.set_enableAdaptiveReduce(enableAdaptiveReduce_);
    tilingData_.set_dim(dim_);
    tilingData_.set_rank(rank_);
    tilingData_.set_loopLength(loopLength_);
    tilingData_.set_allAxis(allAxis_);
    tilingData_.set_dataAxis(dataAxis_);
    tilingData_.set_updatesAxis(updatesAxis_);
    tilingData_.set_isScalarUpdates(isScalarUpdates_);
    tilingData_.set_indicesUpdatesSameShape(indicesUpdatesSameShape_);
    tilingData_.set_dataStride(dataStride_);
    tilingData_.set_indicesStride(indicesStride_);
    tilingData_.set_updatesStride(updatesStride_);
    tilingData_.set_preAxis(preAxis_);
    tilingData_.set_midAxis(midAxis_);
    tilingData_.set_afterAxis(afterAxis_);
    tilingData_.set_indicesNormBlockData(indicesNormBlockData_);
    tilingData_.set_indicesUsedCoreNum(indicesUsedCoreNum_);
    tilingData_.set_indicesTailBlockData(indicesTailBlockData_);
    tilingData_.set_baseS(baseS_);
    tilingData_.set_baseA(baseA_);
    tilingData_.set_isDeterministic(isDeterministic_);
    tilingData_.set_sortSharedBufSize(sortSharedBufSize_);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ScatterElementsV2AscTiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

bool ScatterElementsV2AscTiling::CanUseSmallShapeFast() const
{
    return !isScalarUpdates_ && !context_->GetDeterministic() && reduction_ == REDUCTION_NONE && rank_ >= 1 &&
           rank_ <= SMALL_SHAPE_MAX_RANK && allAxis_ > 0 && allAxis_ <= SMALL_SHAPE_MAX_UPDATES && dataAxis_ > 0 &&
           dataAxis_ <= MAX_INT32_NUM && updatesAxis_ > 0 && updatesAxis_ <= MAX_INT32_NUM;
}

uint64_t ScatterElementsV2AscTiling::GetTilingKey() const
{
    const uint64_t idxDigit = indicesDtype_ == ge::DT_INT32 ? 0 : 1;
    if (useHotRow_) {
        return SCAC_ELE_SMALL_SCALAR_KEY_BASE + SCAC_ELE_HOT_ROW_KEY_MODE + 1000 * idxDigit + typeSize_;
    }
    if (useSmallScalar_) {
        return SCAC_ELE_SMALL_SCALAR_KEY_BASE + SCAC_ELE_SMALL_SCALAR_KEY_MODE + 1000 * idxDigit + typeSize_;
    }
    if (useSortedWrite_) {
        return SCAC_ELE_FAST_KEY_BASE + SCAC_ELE_FAST_KEY_SORTED + 1000 * idxDigit + typeSize_;
    }
    if (useFastStore_) {
        return SCAC_ELE_FAST_KEY_BASE + SCAC_ELE_FAST_KEY_STCG + 1000 * idxDigit + typeSize_;
    }
    uint64_t tilingKey = SCAC_ELE_DETERM_KEY_BASE;
    uint64_t factorStart = 100;
    uint64_t factor = 10;

    // 后两位 dtype
    if (reduction_ == REDUCTION_NONE) {
        tilingKey += typeSize_;
    } else {
        tilingKey += static_cast<uint64_t>(dtype_);
    }
    // 百位 reduction
    tilingKey += factorStart * reduction_;
    // 千位 indices dtype
    uint64_t thousandDigit = indicesDtype_ == ge::DT_INT32 ? 0 : 1;
    tilingKey += factorStart * factor * thousandDigit;
    uint64_t wanDigit = 0;
    if (allAxis_ > MAX_INT32_NUM || dataAxis_ > MAX_INT32_NUM || updatesAxis_ > MAX_INT32_NUM) {
        wanDigit = 1;
    }

    tilingKey += factorStart * factor * factor * wanDigit;
    // 排序模板前缀提升：1xxxxxx → 2xxxxxx，触发 KernelScatterElementsWithSorted 模板路径。
    if (isSortDeterm_) {
        tilingKey += SCAC_ELE_SORT_KEY_PREFIX;
    }
    if (CanUseSmallShapeFast()) {
        tilingKey += 2000000;
    }
    return tilingKey;
}

ge::graphStatus ScatterElementsV2AscTiling::GetWorkspaceSize()
{
    workspaceSize_ = ASCENDC_TOOLS_WORKSPACE;
    if (useSortedWrite_) {
        workspaceSize_ += sortedWsBytes_;
        return ge::GRAPH_SUCCESS;
    }
    if (useHotRow_ || useSmallScalar_ || useFastStore_) {
        return ge::GRAPH_SUCCESS;
    }
    if (isSortDeterm_) {
        workspaceSize_ += wsUserSize_; // 排序模板 userWs（SortLib ws + linearIdx/sorted/perm[+srcPos]）
    } else if (castTypeSize_ != 0) {
        int64_t dataWsSize = Ops::Base::CeilAlign(dataAxis_ * castTypeSize_, GM_ALIGN);
        int64_t updatesWsSize = isScalarUpdates_ ? 0 : Ops::Base::CeilAlign(updatesAxis_ * castTypeSize_, GM_ALIGN);
        workspaceSize_ += dataWsSize + updatesWsSize;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ScatterElementsV2AscTiling::PostTiling()
{
    auto workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = workspaceSize_;
    tilingKey_ = GetTilingKey();
    context_->SetTilingKey(tilingKey_);
    if (useHotRow_ || useSmallScalar_ || useFastStore_ || useSortedWrite_) {
        context_->SetBlockDim(usedCoreNum_);
    } else if (isSortDeterm_) {
        // 各阶段核数：Phase1/Phase3 按索引总数（每核至少 PHASE_THREAD_NUM），Sort 用 sortR.coreNumNeed
        int64_t phaseCores = Ops::Base::CeilDiv(indicesTotalNum_, PHASE_THREAD_NUM);
        phaseCores = std::min(phaseCores, totalCoreNum_);
        if (phaseCores < 1) {
            phaseCores = 1;
        }
        int64_t blockDim = std::max(phaseCores, sortUsedCoreNum_);
        if (blockDim < 1) {
            blockDim = 1;
        }
        context_->SetBlockDim(blockDim);
    } else {
        context_->SetBlockDim(usedCoreNum_);
    }
    context_->SetScheduleMode(1);
    int64_t localMemorySize = 0;
    if (useHotRow_ || useSmallScalar_ || useFastStore_ || useSortedWrite_) {
        localMemorySize = fastLocalMemorySize_;
    } else if (CanUseSmallShapeFast()) {
        ScatterElementsV2SmallShapeTilingData fastTiling;
        fastTiling.set_allAxis(static_cast<uint32_t>(allAxis_));
        fastTiling.set_rank(static_cast<uint32_t>(rank_));
        fastTiling.set_dim(static_cast<uint32_t>(dim_));
        fastTiling.set_threads(static_cast<uint32_t>(smallShapeThreadNum_));
        fastTiling.set_dataStride(static_cast<uint32_t>(dataStride_[0]));
        fastTiling.set_indicesStride(static_cast<uint32_t>(indicesStride_[0]));
        fastTiling.set_updatesStride(static_cast<uint32_t>(updatesStride_[0]));
        fastTiling.set_axisStride(dim_ == rank_ - 1 ? 1 : static_cast<uint32_t>(dataStride_[dim_]));
        uint32_t targetStrides[8] = {};
        uint32_t indicesStrides[7] = {};
        uint32_t updatesStrides[7] = {};
        for (int16_t d = 0; d < rank_; ++d) {
            const uint32_t stride = d == rank_ - 1 ? 1 : static_cast<uint32_t>(dataStride_[d]);
            targetStrides[d] = d == dim_ ? 0 : stride;
            if (d < rank_ - 1) {
                indicesStrides[d] = static_cast<uint32_t>(indicesStride_[d]);
                updatesStrides[d] = static_cast<uint32_t>(updatesStride_[d]);
            }
        }
        fastTiling.set_targetStrides(targetStrides);
        fastTiling.set_indicesStrides(indicesStrides);
        fastTiling.set_updatesStrides(updatesStrides);
        if (context_->GetRawTilingData()->GetCapacity() < fastTiling.GetDataSize()) {
            return ge::GRAPH_FAILED;
        }
        fastTiling.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
        context_->GetRawTilingData()->SetDataSize(fastTiling.GetDataSize());
        return context_->SetLocalMemorySize(ubSize_ + SIMT_UB_RES_SIZE);
    } else {
        localMemorySize = isSortDeterm_ ? globalSortLocalMemorySize_ : ubSize_ + SIMT_UB_RES_SIZE;
    }
    auto res = context_->SetLocalMemorySize(localMemorySize);
    if (res != ge::GRAPH_SUCCESS) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "localMemorySize",
                                              std::to_string(localMemorySize).c_str(), "SetLocalMemorySize failed");
        return res;
    }
    // 仅排序模板启用时写入：sortTiling 只被 _WS 前缀内核读取，非排序案例保持默认全 0，
    // 避免无条件写入无效数据（该嵌套 struct 经 sortTiling{nullptr} 默认初始化，无脏值）。
    if (isSortDeterm_) {
        tilingData_.sortTiling.set_indicesTotalNum(indicesTotalNum_);
        tilingData_.sortTiling.set_keySize(keySize_);
        tilingData_.sortTiling.set_permSize(permSize_);
        tilingData_.sortTiling.set_countMode(countMode_);
        tilingData_.sortTiling.set_shapeMode(shapeMode_);
        tilingData_.sortTiling.set_dimNormalized(dim_);
        tilingData_.sortTiling.set_sortUsedCoreNum(static_cast<uint32_t>(sortUsedCoreNum_));
        tilingData_.sortTiling.set_numTileData(sortR_.numTileData);
        tilingData_.sortTiling.set_tileCount(sortR_.tileCount);
        tilingData_.sortTiling.set_activeCores(sortR_.activeCores);
        tilingData_.sortTiling.set_tmpUbSize(sortR_.tmpUbSize);
        tilingData_.sortTiling.set_isSingleCore(sortR_.isSingleCore);
        tilingData_.sortTiling.set_wsLinearIdxOff(wsLinearIdxOff_);
        tilingData_.sortTiling.set_wsSortedOff(wsSortedOff_);
        tilingData_.sortTiling.set_wsPermOff(wsPermOff_);
        tilingData_.sortTiling.set_wsSrcPosOff(wsSrcPosOff_);
    }

    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

void ScatterElementsV2AscTiling::DumpTilingInfo()
{
    std::ostringstream info;
    info << "usedCoreNum: " << usedCoreNum_;
    info << ", dim: " << tilingData_.get_dim();
    info << ", rank: " << tilingData_.get_rank();
    info << ", dataStride:" << ToString(tilingData_.get_dataStride(), TILING_ARRAY_LEN).c_str();
    info << ", indicesStride: " << ToString(tilingData_.get_indicesStride(), TILING_ARRAY_LEN).c_str();
    info << ", updatesStride: " << ToString(tilingData_.get_updatesStride(), TILING_ARRAY_LEN).c_str();
    info << ", loopLength: " << tilingData_.get_loopLength();
    info << ", allAxis: " << tilingData_.get_allAxis();
    info << ", dataAxis: " << tilingData_.get_dataAxis();
    info << ", updatesAxis: " << tilingData_.get_updatesAxis();
    info << ", isScalarUpdates: " << tilingData_.get_isScalarUpdates();
    info << ", indicesUpdatesSameShape: " << tilingData_.get_indicesUpdatesSameShape();
    info << ", enableAdaptiveReduce: " << tilingData_.get_enableAdaptiveReduce();
    info << ", preAxis: " << tilingData_.get_preAxis();
    info << ", midAxis: " << tilingData_.get_midAxis();
    info << ", afterAxis: " << tilingData_.get_afterAxis();
    info << ", indicesUsedCoreNum: " << tilingData_.get_indicesUsedCoreNum();
    info << ", splitScatterAxis: " << (isDeterministic_ && dtype_ == ge::DT_INT64 && reduction_ == REDUCTION_ADD);
    info << ", indicesNormBlockData: " << tilingData_.get_indicesNormBlockData();
    info << ", indicesTailBlockData: " << tilingData_.get_indicesTailBlockData();
    info << ", baseS: " << tilingData_.get_baseS();
    info << ", baseA: " << tilingData_.get_baseA();
    info << ", sortSharedBufSize: " << tilingData_.get_sortSharedBufSize();
    info << ", isDeterministic: " << tilingData_.get_isDeterministic();
    info << ", isSortDeterministic: " << isSortDeterministic_;
    info << ", isSortDeterm: " << isSortDeterm_;
    info << ", sortUsedCoreNum: " << sortUsedCoreNum_;
    info << ", shapeMode: " << shapeMode_;
    info << ", keySize: " << keySize_;
    info << ", permSize: " << permSize_;
    info << ", indicesTotalNum: " << indicesTotalNum_;
    info << ", wsUserSize: " << wsUserSize_;
    info << ", useSmallScalar: " << useSmallScalar_;
    info << ", useFastStore: " << useFastStore_;
    info << ", useSortedWrite: " << useSortedWrite_;
    info << ", sortedTiles: " << sortedTiles_;
    info << ", sortedCap: " << sortedCap_;
    info << ", sortedTileBits: " << sortedTileBits_;
    info << ", sortedWsBytes: " << sortedWsBytes_;
    info << ", fastLocalMemorySize: " << fastLocalMemorySize_;
    info << ", tilingKey_: " << tilingKey_;
    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

REGISTER_TILING_TEMPLATE("ScatterElementsV2", ScatterElementsV2AscTiling, 0);
} // namespace optiling
