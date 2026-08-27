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
#include "platform/platform_info.h"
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
constexpr int64_t USE_UB_MAX_SIZE = 65536; // 64K
constexpr int64_t MAX_THREAD_NUM = 512;
constexpr int64_t MAX_INT32_NUM = 2147483647;
constexpr int64_t DCACHE_SIZE = 131072;               // 128K
constexpr int64_t ASCENDC_TOOLS_WORKSPACE = 16777216; // 16M
constexpr int64_t DETERM_DB_BUFFER = 2;
constexpr int64_t DOUBLE_COUNT = 2;
constexpr int64_t BASE_S_MAX = 256;
constexpr int64_t UB_MIN_FACTOR = 1024;
constexpr int64_t SIMT_UB_RES_SIZE = 640;
constexpr uint32_t MAX_SORT_SPACE = 10240;
constexpr int64_t PHASE_THREAD_NUM = 1024;  // Phase1/Phase3 每核 stride-loop 粒度（按索引总数切核）
constexpr int64_t STATIC_UB_ESTIMATE = 512; // WithSorted SIMT strides/参数缓冲（SortLib tiling 预算扣除）

static const std::set<ge::DataType> SCAT_ELE_NONE_DTYPE = {ge::DT_FLOAT,  ge::DT_FLOAT16, ge::DT_BF16, ge::DT_INT64,
                                                           ge::DT_INT32,  ge::DT_INT16,   ge::DT_INT8, ge::DT_UINT8,
                                                           ge::DT_DOUBLE, ge::DT_BOOL};
static const std::set<ge::DataType> SCAT_ELE_ADD_DTYPE = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16,
                                                          ge::DT_INT64, ge::DT_INT32,   ge::DT_INT16,
                                                          ge::DT_INT8,  ge::DT_UINT8,   ge::DT_BOOL};
// 确定性 add 走 WithSorted 的 dtype 白名单：FP16/FP32/BF16 + int8/int16/int32（实验放寛）
// 排除 uint8/int64：uint8 无符号 key 需字节序变换、int64 key 超 radix 上限
static const std::set<ge::DataType> SCAT_ELE_ADD_DETERM_DTYPE = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16,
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

// WithSorted workspace 分段 128B 对齐（与 PR MDE §4.3 / kernel Init 严格对应）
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
    ubSize_ = compileInfo->ubSizePlatForm;
    if (ubSize_ <= DCACHE_SIZE) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context_->GetNodeName(), "ubSize_, DCACHE_SIZE",
            (std::to_string(static_cast<int32_t>(ubSize_)) + ", " + std::to_string(static_cast<int32_t>(DCACHE_SIZE)))
                .c_str(),
            "ubSize must be less than Dcache Size");
        return ge::GRAPH_FAILED;
    }
    ubSize_ = ubSize_ - DCACHE_SIZE;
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

    // 确定性判定：add 走 FP/int 白名单；none 的 int 类型也放寛（实验：走排序模板最后写者赢）
    // none 的 FP 类型（float32/16/bf16）不参与——排序模板对 none 无舍入确定性价值
    bool isDetermType = (reduction_ == REDUCTION_ADD &&
                         SCAT_ELE_ADD_DETERM_DTYPE.find(dtype_) != SCAT_ELE_ADD_DETERM_DTYPE.end()) ||
                        (reduction_ == REDUCTION_NONE &&
                         (dtype_ == ge::DT_INT8 || dtype_ == ge::DT_INT16 || dtype_ == ge::DT_INT32 ||
                          dtype_ == ge::DT_UINT8 || dtype_ == ge::DT_INT64));
    if (context_->GetDeterministic() && isDetermType) {
        isDeterministic_ = 1;
    }

    // === WithSorted 预计算（linear_index/srcPos 统一按 max(data, updates) 元素数定 key 宽）===
    indicesTotalNum_ = allAxis_;
    int64_t maxElem = dataAxis_ > updatesAxis_ ? dataAxis_ : updatesAxis_;
    keySize_ = (maxElem <= 32767) ? 2 : (maxElem <= MAX_INT32_NUM) ? 4 : 8;
    keyDtype_ = (keySize_ == 2) ? ge::DT_INT16 : (keySize_ == 4) ? ge::DT_INT32 : ge::DT_INT64;
    countMode_ = SortLib::IsInt32Safe(indicesTotalNum_) ? 0 : 1;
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
    // data 在 scatter 轴的尺寸（WithSorted：index 负值归一化 + clamp 界，跨 SAME/SUBSET 均用 data 自身 shape）
    varAxisDim_ = static_cast<int64_t>(dataShape.GetDim(dim_));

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

    if (indicesDimNum != rank_) {
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            opName_, "indices, data", (std::to_string(indicesDimNum) + ", " + std::to_string(rank_)).c_str(),
            "the dimNum of indices and data must be same");
        return ge::GRAPH_FAILED;
    }

    if (indicesDimNum != updatesDimNum) {
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            opName_, "indices, updates", (std::to_string(indicesDimNum) + ", " + std::to_string(updatesDimNum)).c_str(),
            "the dimNum of indices and updates must be same");
        return ge::GRAPH_FAILED;
    }

    if (!CompareShape(indicesShape, updatesShape)) {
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

    ComputeShape(dataShape, indicesShape, updatesShape);
    ComputeStride();

    // shapeMode：逐维比较原始 storage shape，任一维 data != indices → SUBSET(1)
    // 需用未压缩 shape（ComputeShape 已将无差异尾维并入 lastAxis，不能事后从 curSize_ 推导）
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

/**
 * @brief Find best baseSize in range [baseXoStart, baseXoEnd], use dichotomy algorithm.
 */
int64_t ScatterElementsV2AscTiling::CalBestBaseSize(int64_t baseXoStart, int64_t baseXoEnd)
{
    int64_t baseXoMid;
    int64_t tmpTotalSize = 0;
    baseXoEnd = baseXoEnd + 1;
    while (baseXoEnd - baseXoStart > 1) {
        baseXoMid = (baseXoStart + baseXoEnd) / DOUBLE_COUNT;
        int64_t sortDim = baseS_ * baseXoMid;
        int64_t sortNeedTmpSize = static_cast<int64_t>(GetMaxSortTmpBuf(sortDim));
        tmpTotalSize = sortDim * indicesTypeSize_ * DETERM_DB_BUFFER + ubBlockSize_ + // indocesQue
                       sortDim * indicesTypeSize_ + ubBlockSize_ +                    // sortedkeyBuf
                       sortDim * sizeof(uint32_t) + ubBlockSize_ +                    // sortedIdxBuf
                       sortNeedTmpSize + ubBlockSize_;                                // sort shared buf size
        if (tmpTotalSize <= ubSize_) {
            baseXoStart = baseXoMid;
        } else {
            baseXoEnd = baseXoMid;
        }
    }
    return baseXoStart;
}

// WithSorted 排序模板准入判定。在 dtype 白名单（原有）基础上叠加两项收紧条件：
//   1) int 类型：int8/uint8 放宽至 rank_ <= 8（多维，封顶 8）——排序模板 WithSortedProcess 的
//      stride 局部缓冲按 8 维预留（末列 d==7 的 stride 隐含为 1，宿主仅填 rank_-1 个 stride），
//      rank_=8 可安全反解；rank_=9 起越界（宿主 indicesStride_ 仅 TILING_ARRAY_LEN=7，且确定性/
//      普通模板本就只支持 rank_<=8）。uint8 仅经 NONE 进入排序模板（SCAT_ELE_ADD_DETERM_DTYPE
//      排除 uint8），NONE 走 REDU_LAST 纯字节拷贝、与 int8 共用 B8 模板实例（符号无关，语义正确），
//      故与 int8 同样放宽；int16/int32/int64 仍仅一维（rank_ == 1）准入；
//   2) float 类型（fp32/fp16/bf16）：要求原确定性模板的 A 轴分核数不足总核数一半，
//      即排序模板只在原模板明显吃不满核（分核数 < totalCoreNum_/2）时才接管。
//   3) 索引轴主导（新增，全类型统一）：索引轴长 >= 非索引轴全长的 50 倍。非索引轴占优时
//      排序模板按 index 扇出、反复搬运同一批 outer 数据，反而比原确定性模板慢——
//      全量确定性用例中 000108 / 000012 两条劣化 case 恰是本门槛唯一拦下的，
//      其余 split=Y 的 14 条全部 >= 50，不误伤。
// 该判定的结果同时决定 useIndexNumSplit_（是否覆写共用切核字段）与 tilingKey 前缀提升，
// 保证「切核语义」与「模板选择」同源，不准入时原确定性模板的 tiling 完全不受影响。
bool ScatterElementsV2AscTiling::IsWithSortedAdmitted(int64_t aAxisCoreNum) const
{
    bool wsDtypeOk = SCAT_ELE_ADD_DETERM_DTYPE.find(dtype_) != SCAT_ELE_ADD_DETERM_DTYPE.end() ||
                     (reduction_ == REDUCTION_NONE &&
                      (dtype_ == ge::DT_INT8 || dtype_ == ge::DT_INT16 || dtype_ == ge::DT_INT32 ||
                       dtype_ == ge::DT_UINT8 || dtype_ == ge::DT_INT64));
    if (!wsDtypeOk) {
        return false;
    }
    // 新增门槛：仅当索引轴（scatter 轴）长度 >= 非索引轴全长的 50 倍时才接管排序模板。
    // 排序模板按 indicesTotalNum_（索引元素总数）扇出，每一条 index 都要对
    // preAxis_ * afterAxis_ 个非索引位置做 gather/write；当非索引轴远大于索引轴时
    // （如 case 000108: ratio=0.001，case 000012: ratio=0.002，均按合并后轴量），
    // 排序模板需反复搬运同一批 outer 数据，反而比原确定性模板更慢。故非索引轴占优
    // （MID < 50*OUTER）的 shape 一律回落原确定性模板，只有索引轴主导的 shape 才能
    // 发挥排序模板优势。
    // 全量确定性用例（78 条）实测：useIndexNumSplit_=true 共 16 条，其中唯一两条不满足
    // MID>=50*OUTER 的恰为劣化的 000012 与 000108，其余 14 条全部 >= 50（最小 ~106），
    // 故该门槛不误伤任何既有正常 case。用 midAxis_/50 < outerAxisNum 避免 50*OUTER 溢出。
    int64_t outerAxisNum = preAxis_ * afterAxis_;
    if (midAxis_ / 50 < outerAxisNum) {
        return false;
    }
    bool isIntDtype = dtype_ == ge::DT_INT8 || dtype_ == ge::DT_UINT8 || dtype_ == ge::DT_INT16 ||
                      dtype_ == ge::DT_INT32 || dtype_ == ge::DT_INT64;
    if (isIntDtype) {
        // int8/uint8 放宽：多维（rank_ <= 8）准入。排序模板 support 8 维：WithSortedProcess 的
        // stride 局部缓冲已扩到 8，末列（d==7）按「stride=1」约定取（宿主 ComputeStride 仅填
        // rank_-1 个、末列隐含为 1，与确定性模板 CalcOffset/普通模板 SimtComputeDim8 一致）。
        // 上限即 8——宿主侧 indicesStride_ 为 TILING_ARRAY_LEN=7，rank_=9 时 ComputeStride 会越界，
        // 且普通/确定性模板本就只支持 rank_<=8。
        // uint8 仅经 NONE 进入排序模板（add 白名单排除 uint8），NONE 持 REDU_LAST 纯拷贝，与 int8
        // 共用 B8 模板实例，故放宽条件与 int8 完全一致。
        if (dtype_ == ge::DT_INT8 || dtype_ == ge::DT_UINT8) {
            return rank_ <= 8;
        }
        return rank_ == 1;
    }
    bool isFloatDtype = dtype_ == ge::DT_FLOAT || dtype_ == ge::DT_FLOAT16 || dtype_ == ge::DT_BF16;
    // 条件2：float 需原确定性模板分核数 < 总核数一半（乘 2 比较避免整除截断）
    return isFloatDtype && aAxisCoreNum * 2 < totalCoreNum_;
}

ge::graphStatus ScatterElementsV2AscTiling::DoOpTiling()
{
    int64_t usedCoreNumAlignTotal = Ops::Base::CeilDiv(allAxis_, MAX_THREAD_NUM);
    usedCoreNumAlignTotal = std::min(usedCoreNumAlignTotal, totalCoreNum_);

    int64_t usedCoreNumAlignData = Ops::Base::CeilDiv(dataAxis_, static_cast<int64_t>(totalCoreNum_));
    usedCoreNumAlignData = std::max(usedCoreNumAlignData, UB_MIN_FACTOR);
    usedCoreNumAlignData = Ops::Base::CeilDiv(dataAxis_, usedCoreNumAlignData);

    usedCoreNum_ = usedCoreNumAlignTotal > usedCoreNumAlignData ? usedCoreNumAlignTotal : usedCoreNumAlignData;

    ubSize_ = std::min(ubSize_, USE_UB_MAX_SIZE);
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
    if (isDeterministic_) {
        CombineIndicesAxis();
        indicesTypeSize_ = ge::GetSizeByDataType(indicesDtype_);
        if (indicesTypeSize_ <= 0) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "indices",
                                                  std::to_string(static_cast<int32_t>(indicesDtype_)).c_str(),
                                                  "the size of indices dtype is invalid");
            return ge::GRAPH_FAILED;
        }
        ubBlockSize_ = Ops::Base::GetUbBlockSize(context_);
        baseS_ = std::min(midAxis_, static_cast<int64_t>(BASE_S_MAX / indicesTypeSize_));
        int64_t aSplitDim = afterAxis_;
        if (preAxis_ > afterAxis_) {
            aSplitDim = preAxis_;
        }
        indicesNormBlockData_ = Ops::Base::CeilDiv(aSplitDim, usedCoreNum_);
        int64_t tmpSize = baseS_;
        bool isPatternASA = afterAxis_ != 1 && preAxis_ != 1;
        if (isPatternASA) {
            if (preAxis_ > afterAxis_) {
                tmpSize *= afterAxis_;
            } else {
                tmpSize *= preAxis_;
            }
        }
        indicesNormBlockData_ = std::max(indicesNormBlockData_,
                                         static_cast<int64_t>(UB_MIN_FACTOR / indicesTypeSize_ / tmpSize));
        indicesUsedCoreNum_ = Ops::Base::CeilDiv(aSplitDim, indicesNormBlockData_);
        indicesTailBlockData_ = aSplitDim - (indicesUsedCoreNum_ - 1) * indicesNormBlockData_;
        int64_t aDim = indicesUsedCoreNum_ == 1 ? indicesTailBlockData_ : indicesNormBlockData_;
        if (isPatternASA) {
            if (preAxis_ > afterAxis_) {
                aDim *= afterAxis_;
            } else {
                aDim *= preAxis_;
            }
        }
        baseA_ = CalBestBaseSize(1, aDim);
        int64_t sortDim = baseS_ * baseA_;
        sortSharedBufSize_ = GetMaxSortTmpBuf(sortDim);

        // === WithSorted：准入判定 + 方案A判定 + SortLib 预算 + workspace 布局 ===
        // aAxisCoreNum = indicesUsedCoreNum_（原确定性模板 A 轴切核核数，上方公式刚算出）
        // 【准入必须在此判定，不能滞后到 GetTilingKey】：下方 useIndexNumSplit_ 分支会把
        // indicesNormBlockData_/indicesUsedCoreNum_/indicesTailBlockData_ 覆写成 index-count
        // 切核语义，而这三个字段为 WithSorted 与原确定性模板共用。若准入在 GetTilingKey 里
        // 单独判，会出现「字段已被覆写、key 却回落 1xxxxxx」的错配，原确定性模板按错误块
        // 大小寻址（ProcessPatternASA 的 blockOffset）直接越界。
        // 实验放寛：add 与 none 均启用（none 走排序模板的「最后写者赢」确定性验证）
        int64_t aAxisCoreNum = indicesUsedCoreNum_;
        if ((reduction_ == REDUCTION_ADD || reduction_ == REDUCTION_NONE) && IsWithSortedAdmitted(aAxisCoreNum)) {
            int64_t normBlockDataNew = std::max(Ops::Base::CeilDiv(indicesTotalNum_, totalCoreNum_),
                                                static_cast<int64_t>(UB_MIN_FACTOR));
            int64_t idxNumCoreNum = Ops::Base::CeilDiv(indicesTotalNum_, normBlockDataNew);
            useIndexNumSplit_ = idxNumCoreNum > aAxisCoreNum;
            if (useIndexNumSplit_) {
                // SortLib 单核/多核自动切换：总元素数小且能塞下则 isSingleCore，否则多核 radix。
                // 库版 SortTilingCompute 内部已显式扣 DCACHE_SIZE（32K），此处额外扣 STATIC_UB_ESTIMATE
                // 仅为 SIMT strides/参数缓冲留余量（tiling 预算保守估计，与官方 PR 8922 一致）。
                sortR_ = SortLib::SortTilingCompute(indicesTotalNum_, totalCoreNum_,
                                                    static_cast<uint64_t>(ubSize_ - STATIC_UB_ESTIMATE),
                                                    static_cast<uint32_t>(keySize_), 4U, countMode_ == 0, keyDtype_);
                if (sortR_.errCode != SortLib::SORT_TILING_OK) {
                    // 库报错（UB 不足最小内核）时回退方案A：保持 A 轴切核（1xxxxxx 前缀），
                    // 避免无效核数/workspace 泄漏。
                    useIndexNumSplit_ = false;
                    sortR_ = SortLib::SortTilingResult{};
                }
            }
            if (useIndexNumSplit_) {
                multiSortWsBytes_ = sortR_.workspaceBytes;
                // 按索引总数切核：复用 A 轴切核字段承载 index-count 分核（设计文档 §2.4.2.3）
                indicesNormBlockData_ = normBlockDataNew;
                indicesUsedCoreNum_ = (sortR_.coreNumNeed > 0) ? sortR_.coreNumNeed : 1;
                indicesTailBlockData_ = indicesTotalNum_ - (indicesUsedCoreNum_ - 1) * indicesNormBlockData_;

                // workspace 布局（PR MDE §4.3，各段 128B 对齐，与 kernel Init 严格对应）
                int64_t n = indicesTotalNum_;
                wsLinearIdxOff_ = WithSortedAlignUp128(multiSortWsBytes_);
                wsSortedOff_ = WithSortedAlignUp128(wsLinearIdxOff_ + n * keySize_);
                wsPermOff_ = WithSortedAlignUp128(wsSortedOff_ + n * keySize_);
                wsUserSize_ = wsPermOff_ + n * 4; // linearIdx + sorted + perm 基准
                if (shapeMode_ == 1) {
                    wsSrcPosOff_ = WithSortedAlignUp128(wsUserSize_);
                    wsUserSize_ = wsSrcPosOff_ + n * keySize_;
                } else {
                    wsSrcPosOff_ = 0;
                }
            }
        }
    }

    tilingData_.set_dim(dim_);
    tilingData_.set_rank(rank_);
    tilingData_.set_loopLength(loopLength_);
    tilingData_.set_allAxis(allAxis_);
    tilingData_.set_dataAxis(dataAxis_);
    tilingData_.set_updatesAxis(updatesAxis_);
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

uint64_t ScatterElementsV2AscTiling::GetTilingKey() const
{
    uint64_t tilingKey = 1000000;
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
    // WithSorted 前缀提升：1xxxxxx → 2xxxxxx，触发 KernelScatterElementsWithSorted 模板路径。
    // useIndexNumSplit_ 仅在 DoOpTiling 的 isDeterministic_ && (add||none) && IsWithSortedAdmitted()
    // 分支内置真，已蕴含全部准入条件；此处直接复用而不重复判定，确保「共用切核字段是否被
    // 覆写为 index-count 语义」与「key 前缀」严格一致——否则原确定性模板会按错误块大小越界。
    if (useIndexNumSplit_) {
        tilingKey += 1000000;
    }
    return tilingKey;
}

ge::graphStatus ScatterElementsV2AscTiling::GetWorkspaceSize()
{
    workspaceSize_ = ASCENDC_TOOLS_WORKSPACE;
    int64_t dataWsSize = 0;
    int64_t updatesWsSize = 0;
    if (castTypeSize_ != 0) {
        dataWsSize = Ops::Base::CeilAlign(dataAxis_ * castTypeSize_, GM_ALIGN);
        updatesWsSize = Ops::Base::CeilAlign(updatesAxis_ * castTypeSize_, GM_ALIGN);
        workspaceSize_ += dataWsSize + updatesWsSize;
    }
    if (useIndexNumSplit_) {
        workspaceSize_ += wsUserSize_; // WithSorted userWs（SortLib ws + linearIdx/sorted/perm[+srcPos]）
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
    if (useIndexNumSplit_) {
        // 各阶段核数：Phase1/Phase3 按索引总数（每核至少 PHASE_THREAD_NUM），Sort 用 sortR.coreNumNeed
        int64_t phaseCores = Ops::Base::CeilDiv(indicesTotalNum_, PHASE_THREAD_NUM);
        phaseCores = std::min(phaseCores, totalCoreNum_);
        if (phaseCores < 1) {
            phaseCores = 1;
        }
        int64_t blockDim = std::max(phaseCores, indicesUsedCoreNum_);
        if (blockDim < 1) {
            blockDim = 1;
        }
        context_->SetBlockDim(blockDim);
    } else {
        context_->SetBlockDim(usedCoreNum_);
    }
    context_->SetScheduleMode(1);
    auto res = context_->SetLocalMemorySize(ubSize_ + SIMT_UB_RES_SIZE);
    if (res != ge::GRAPH_SUCCESS) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "ubSize_", std::to_string(ubSize_).c_str(),
                                              "SetLocalMemorySize failed");
    }
    // === WithSorted 新增字段（SortLib 参数 / workspace 偏移 / key / shapeMode，kernel Init 对应读取）===
    tilingData_.set_indicesTotalNum(indicesTotalNum_);
    tilingData_.set_keySize(keySize_);
    tilingData_.set_countMode(countMode_);
    tilingData_.set_shapeMode(shapeMode_);
    tilingData_.set_dimNormalized(dim_);
    tilingData_.set_varAxisDim(varAxisDim_);
    tilingData_.set_numTileData(sortR_.numTileData);
    tilingData_.set_tileCount(sortR_.tileCount);
    tilingData_.set_activeCores(sortR_.activeCores);
    tilingData_.set_tmpUbSize(sortR_.tmpUbSize);
    tilingData_.set_isSingleCore(sortR_.isSingleCore);
    tilingData_.set_wsLinearIdxOff(wsLinearIdxOff_);
    tilingData_.set_wsSortedOff(wsSortedOff_);
    tilingData_.set_wsPermOff(wsPermOff_);
    tilingData_.set_wsSrcPosOff(wsSrcPosOff_);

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
    info << ", preAxis: " << tilingData_.get_preAxis();
    info << ", midAxis: " << tilingData_.get_midAxis();
    info << ", afterAxis: " << tilingData_.get_afterAxis();
    info << ", indicesUsedCoreNum: " << tilingData_.get_indicesUsedCoreNum();
    info << ", indicesNormBlockData: " << tilingData_.get_indicesNormBlockData();
    info << ", indicesTailBlockData: " << tilingData_.get_indicesTailBlockData();
    info << ", baseS: " << tilingData_.get_baseS();
    info << ", baseA: " << tilingData_.get_baseA();
    info << ", sortSharedBufSize: " << tilingData_.get_sortSharedBufSize();
    info << ", isDeterministic: " << tilingData_.get_isDeterministic();
    info << ", useIndexNumSplit: " << useIndexNumSplit_;
    info << ", shapeMode: " << shapeMode_;
    info << ", keySize: " << keySize_;
    info << ", indicesTotalNum: " << indicesTotalNum_;
    info << ", wsUserSize: " << wsUserSize_;
    info << ", tilingKey_: " << tilingKey_;
    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

REGISTER_TILING_TEMPLATE("ScatterElementsV2", ScatterElementsV2AscTiling, 0);
} // namespace optiling
