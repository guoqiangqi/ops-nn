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
 * \file clipped_swiglu_tiling_arch35.cpp
 * \brief 910d (Ascend950, arch35) host-side tiling for ClippedSwiglu
 */

#include <cstring>
#include "register/tilingdata_base.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "clipped_swiglu_tiling.h"
#include "../op_kernel/arch35/clipped_swiglu_tiling_data.h"
#include "../op_kernel/arch35/clipped_swiglu_tiling_key.h"
#include "op_host/tiling_templates_registry.h"
#include "op_host/tiling_util.h"

using namespace Ops::NN::OpTiling;

namespace optiling {

namespace {
constexpr int64_t BLOCK_SIZE = 32;
constexpr int64_t SWI_FACTOR = 2;
constexpr int64_t DTYPE_FACTOR = 2;
constexpr int64_t DB_BUFFER = 2;
constexpr uint64_t WORKSPACE_SIZE = 16 * 1024 * 1024;

constexpr int64_t X_INDEX = 0;
constexpr int64_t GROUP_INDEX_INDEX = 1;
constexpr int64_t Y_INDEX = 0;
constexpr int64_t DIM_INDEX = 0;
constexpr int64_t ALPHA_INDEX = 1;
constexpr int64_t LIMIT_INDEX = 2;
constexpr int64_t BIAS_INDEX = 3;
constexpr int64_t INTERLEAVED_INDEX = 4;

constexpr float CLAMP_LIMIT_DEFAULT = 7.0;
constexpr int64_t REDUCE_SUM_BUF_SIZE = 32;
constexpr float GLU_ALPHA_DEFAULT = 1.702;
constexpr float GLU_BIAS_DEFAULT = 1.0;

static const std::set<ge::DataType> SUPPORT_DTYPE = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
} // anonymous namespace

// ============================================================================
// ClippedSwigluTilingArch35 — arch35 specific tiling implementation
// ============================================================================
class ClippedSwigluTilingArch35 {
public:
    explicit ClippedSwigluTilingArch35(gert::TilingContext* context) : context_(context) {}
    ~ClippedSwigluTilingArch35() = default;

    ge::graphStatus Init();
    ge::graphStatus DoTiling();

private:
    ge::graphStatus GetShapeAttrsInfo();
    ge::graphStatus GetPlatformInfo();
    ge::graphStatus CheckAndGetXAndAttrs();
    ge::graphStatus CheckAndGetGroupIndex();
    ge::graphStatus CheckY();
    ge::graphStatus CountUbFactor();
    uint64_t GetTilingKey() const;
    void DumpTilingInfo();

    gert::TilingContext* context_ = nullptr;
    ClippedSwigluTilingData* tilingData_ = nullptr;

    // Platform info
    platform_ascendc::SocVersion socVersion_ = platform_ascendc::SocVersion::ASCEND910_95;
    uint64_t coreNumAll_ = 0;
    uint64_t ubSize_ = 0;

    // Shape/attribute info
    int64_t xDims_ = 0;
    int64_t cutDim_ = 0;
    int64_t dimBatchSize_ = 1;
    int64_t dim2H_ = 1;
    int64_t xCutDimNum_ = 0;
    ge::DataType xDtype_ = ge::DT_FLOAT;
    int64_t isGroup_ = 0;
    int64_t isInterleaved_ = 1;
    float gluLimit_ = CLAMP_LIMIT_DEFAULT;
    float gluAlpha_ = GLU_ALPHA_DEFAULT;
    float gluBias_ = GLU_BIAS_DEFAULT;
    int64_t groupNum_ = 0;

    // UB factor (910d specific)
    int64_t hUbFactor_ = 0;
    int64_t bUbFactor_ = 0;
};

// ============================================================================
// Init — get platform info and allocate tiling data
// ============================================================================
ge::graphStatus ClippedSwigluTilingArch35::Init()
{
    OP_LOGD(context_, "Enter ClippedSwigluTilingArch35 init.");

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
    coreNumAll_ = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(
        (coreNumAll_ <= 0),
        OP_LOGE(context_, "coreNum must greater than zero, but is %lu", coreNumAll_),
        return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize_);
    OP_CHECK_IF(
        (ubSize_ <= 0UL),
        OP_LOGE(context_, "ubSize must greater than zero, but is %lu", ubSize_),
        return ge::GRAPH_FAILED);
    socVersion_ = ascendcPlatform.GetSocVersion();
    OP_LOGI(context_, "coreNum=%lu, ubSize=%lu", coreNumAll_, ubSize_);

    tilingData_ = context_->GetTilingData<ClippedSwigluTilingData>();
    OP_CHECK_IF(
        (tilingData_ == nullptr),
        OP_LOGE(context_, "get tilingdata ptr failed"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        (memset_s(tilingData_, sizeof(ClippedSwigluTilingData), 0, sizeof(ClippedSwigluTilingData)) != EOK),
        OP_LOGE(context_, "memset tilingdata failed"),
        return ge::GRAPH_FAILED);

    OP_LOGD(context_, "Exit ClippedSwigluTilingArch35 init.");
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// DoTiling — main entry: validate inputs, compute tiling, set key and block dim
// ============================================================================
ge::graphStatus ClippedSwigluTilingArch35::DoTiling()
{
    OP_LOGD(context_, "Enter ClippedSwigluTilingArch35 DoTiling.");

    // Step 1: get shape and attr info
    OP_CHECK_IF(
        GetShapeAttrsInfo() != ge::GRAPH_SUCCESS,
        OP_LOGE(context_, "GetShapeAttrsInfo failed."),
        return ge::GRAPH_FAILED);

    // Step 2: compute UB factor (hUbFactor, bUbFactor)
    OP_CHECK_IF(
        CountUbFactor() != ge::GRAPH_SUCCESS,
        OP_LOGE(context_, "CountUbFactor failed."),
        return ge::GRAPH_FAILED);

    // Step 3: compute inter-core tiling
    if (isGroup_ == 1) {
        // groupIndex: all cores participate, kernel does ReduceAllVf
        tilingData_->realCoreNum = static_cast<int64_t>(coreNumAll_);
    } else if (isInterleaved_ == 0) {
        // interleaved=False, no groupIndex: 1D pair flatten
        int64_t totalPairs = dimBatchSize_ * (dim2H_ / 2);
        int64_t pairFrontBlock = (totalPairs + static_cast<int64_t>(coreNumAll_) - 1) /
                                static_cast<int64_t>(coreNumAll_);
        int64_t usedCore = (totalPairs + pairFrontBlock - 1) / pairFrontBlock;
        tilingData_->realCoreNum = usedCore;
    } else {
        // interleaved=True, no groupIndex: pair total split
        int64_t pairTotal = (dim2H_ / 2) * dimBatchSize_;
        int64_t pairFrontBlock = (pairTotal + static_cast<int64_t>(coreNumAll_) - 1) /
                                static_cast<int64_t>(coreNumAll_);
        int64_t usedCore = (pairTotal + pairFrontBlock - 1) / pairFrontBlock;
        tilingData_->realCoreNum = usedCore;
    }

    // Step 4: fill common fields
    int64_t dimH = dim2H_ / 2;
    tilingData_->dimBatchSize = dimBatchSize_;
    tilingData_->dimH = dimH;
    tilingData_->groupNum = (isGroup_ == 1) ? groupNum_ : 0;
    tilingData_->hUbFactor = hUbFactor_;
    tilingData_->bUbFactor = bUbFactor_;
    tilingData_->gluAlpha = gluAlpha_;
    tilingData_->gluLimit = gluLimit_;
    tilingData_->gluBias = gluBias_;

    // Step 5: set tiling key
    context_->SetTilingKey(GetTilingKey());

    // Step 6: set block dim
    context_->SetBlockDim(static_cast<uint32_t>(tilingData_->realCoreNum));

    // Step 7: workspace
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    if (workspaces != nullptr) {
        workspaces[0] = WORKSPACE_SIZE;
    }

    DumpTilingInfo();
    OP_LOGD(context_, "Exit ClippedSwigluTilingArch35 DoTiling.");
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// GetShapeAttrsInfo — validate and extract shape and attributes
// ============================================================================
ge::graphStatus ClippedSwigluTilingArch35::GetShapeAttrsInfo()
{
    // Get attr parameters
    auto* attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    auto* attrDim = attrs->GetAttrPointer<int>(DIM_INDEX);
    cutDim_ = attrDim == nullptr ? -1 : *attrDim;
    auto* attrAlpha = attrs->GetAttrPointer<float>(ALPHA_INDEX);
    gluAlpha_ = attrAlpha == nullptr ? GLU_ALPHA_DEFAULT : *attrAlpha;
    auto* attrLimit = attrs->GetAttrPointer<float>(LIMIT_INDEX);
    gluLimit_ = attrLimit == nullptr ? CLAMP_LIMIT_DEFAULT : *attrLimit;
    auto* attrBias = attrs->GetAttrPointer<float>(BIAS_INDEX);
    gluBias_ = attrBias == nullptr ? GLU_BIAS_DEFAULT : *attrBias;
    auto* attrInterleaved = attrs->GetAttrPointer<bool>(INTERLEAVED_INDEX);
    bool interleaved = attrInterleaved == nullptr ? true : *attrInterleaved;
    isInterleaved_ = interleaved ? 1 : 0;

    // Get x shape
    auto shapeX = context_->GetInputShape(X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, shapeX);
    const gert::Shape& inputShapeX = shapeX->GetStorageShape();
    xDims_ = inputShapeX.GetDimNum();
    OP_CHECK_IF(
        (cutDim_ > (xDims_ - 1) || cutDim_ < -1 * xDims_),
        OP_LOGE(context_, "dim should in [-%ld, %ld], but get %ld", xDims_, xDims_ - 1, cutDim_),
        return ge::GRAPH_FAILED);
    cutDim_ = cutDim_ < 0 ? (cutDim_ + xDims_) : cutDim_;

    // Merge axes: [0..cutDim_) -> batch, [cutDim_..) -> 2H
    xCutDimNum_ = inputShapeX.GetDim(cutDim_);
    if (xDims_ == 1) {
        dimBatchSize_ = 1;
        dim2H_ = xCutDimNum_;
    } else {
        dimBatchSize_ = 1;
        dim2H_ = 1;
        for (int64_t i = 0; i < cutDim_; i++) {
            dimBatchSize_ *= inputShapeX.GetDim(i);
        }
        for (int64_t j = cutDim_; j < xDims_; j++) {
            dim2H_ *= inputShapeX.GetDim(j);
        }
    }

    OP_CHECK_IF(
        (inputShapeX.GetDim(cutDim_) % 2 == 1),
        OP_LOGE(context_, "x[dim] should be divisible by 2, but get %ld", inputShapeX.GetDim(cutDim_)),
        return ge::GRAPH_FAILED);

    auto descX = context_->GetInputDesc(X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, descX);
    xDtype_ = descX->GetDataType();
    OP_CHECK_IF(
        (SUPPORT_DTYPE.find(xDtype_) == SUPPORT_DTYPE.end()),
        OP_LOGE(context_, "x dtype only support float, half or bfloat16, please check."),
        return ge::GRAPH_FAILED);

    // Check groupIndex
    OP_CHECK_IF(
        CheckAndGetGroupIndex() != ge::GRAPH_SUCCESS,
        OP_LOGE(context_, "CheckAndGetGroupIndex failed."),
        return ge::GRAPH_FAILED);

    // Check y
    OP_CHECK_IF(
        CheckY() != ge::GRAPH_SUCCESS,
        OP_LOGE(context_, "CheckY failed."),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// CheckAndGetGroupIndex — validate optional group_index input
// ============================================================================
ge::graphStatus ClippedSwigluTilingArch35::CheckAndGetGroupIndex()
{
    auto shapeGroupIndex = context_->GetInputShape(GROUP_INDEX_INDEX);
    if (shapeGroupIndex == nullptr) {
        isGroup_ = 0;
        groupNum_ = 0;
    } else {
        isGroup_ = 1;
        const gert::Shape& inputShapeGroupIndex = shapeGroupIndex->GetStorageShape();
        int64_t groupIndexDim = inputShapeGroupIndex.GetDimNum();
        auto descGroupIndex = context_->GetInputDesc(GROUP_INDEX_INDEX);
        OP_CHECK_NULL_WITH_CONTEXT(context_, descGroupIndex);
        auto groupIndexDtype = descGroupIndex->GetDataType();
        OP_CHECK_IF(
            (groupIndexDim != 1),
            OP_LOGE(context_, "the number of dimensions of group_index should be 1, but get %ld", groupIndexDim),
            return ge::GRAPH_FAILED);
        OP_CHECK_IF(
            (groupIndexDtype != ge::DT_INT64),
            OP_LOGE(context_, "groupIndex dtype only support int64, please check."),
            return ge::GRAPH_FAILED);
        groupNum_ = inputShapeGroupIndex.GetDim(0);
    }
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// CheckY — validate output shape
// ============================================================================
ge::graphStatus ClippedSwigluTilingArch35::CheckY()
{
    auto shapeY = context_->GetOutputShape(Y_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, shapeY);
    const gert::Shape& inputShapeY = shapeY->GetStorageShape();
    int64_t yDims = inputShapeY.GetDimNum();
    auto descY = context_->GetInputDesc(Y_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, descY);
    auto yDtype = descY->GetDataType();
    OP_CHECK_IF(
        (yDims != xDims_),
        OP_LOGE(context_, "y dims should equal x dims, but get %ld", yDims),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        (inputShapeY.GetDim(cutDim_) != (xCutDimNum_ / 2)),
        OP_LOGE(context_, "y[dim] should equal x[dim]/2, but get %ld", inputShapeY.GetDim(cutDim_)),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        (yDtype != xDtype_),
        OP_LOGE(context_, "y dtype should equal x dtype."),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// CountUbFactor — compute hUbFactor and bUbFactor for 910d
// 910d UB size = 248KB, no UB_RESERVE needed.
// Formula: 7 * hUbFactor * bUbFactor * sizeof(T) + reduceSumBuf = allUbSize
// ============================================================================
ge::graphStatus ClippedSwigluTilingArch35::CountUbFactor()
{
    int64_t dtypeSize = (xDtype_ == ge::DT_FLOAT) ? static_cast<int64_t>(sizeof(float))
                                                   : static_cast<int64_t>(sizeof(bfloat16_t));
    int64_t allUbSize = static_cast<int64_t>(ubSize_);
    // groupIndex reduceSum buffer: 32 bytes (one int64 VF reg)
    int64_t reduceSumBuf = (isGroup_ == 1) ? REDUCE_SUM_BUF_SIZE : 0;

    // ubFactor = (allUbSize - reduceSumBuf) / (7 * sizeof(T))
    int64_t ubFactor = (allUbSize - reduceSumBuf) / (7 * dtypeSize);

    // Default: hUbFactor = ubFactor, bUbFactor = 1
    hUbFactor_ = ubFactor;
    bUbFactor_ = 1;

    // 32-byte alignment for hUbFactor
    hUbFactor_ = (hUbFactor_ * dtypeSize + BLOCK_SIZE - 1) / BLOCK_SIZE * BLOCK_SIZE / dtypeSize;

    // Small-H optimization: only for interleaved=False and dimH < hUbFactor
    int64_t dimH = dim2H_ / 2;
    if (isInterleaved_ == 0 && dimH < hUbFactor_) {
        hUbFactor_ = dimH;
        // dimH also needs 32-byte alignment
        hUbFactor_ = (hUbFactor_ * dtypeSize + BLOCK_SIZE - 1) / BLOCK_SIZE * BLOCK_SIZE / dtypeSize;
        bUbFactor_ = ubFactor / hUbFactor_;
    }

    OP_LOGI(context_, "CountUbFactor: ubFactor=%ld, hUbFactor=%ld, bUbFactor=%ld, dtypeSize=%ld, allUbSize=%ld",
            ubFactor, hUbFactor_, bUbFactor_, dtypeSize, allUbSize);

    if (hUbFactor_ <= 0 || bUbFactor_ <= 0) {
        OP_LOGE(context_, "UB factor invalid: hUbFactor=%ld, bUbFactor=%ld", hUbFactor_, bUbFactor_);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// GetTilingKey — compute TPL tiling key
// key = (isGroup << 1) | isInterleaved
// Values: 0/1/2/3
// ============================================================================
uint64_t ClippedSwigluTilingArch35::GetTilingKey() const
{
    return (static_cast<uint64_t>(isGroup_) << 1) | static_cast<uint64_t>(isInterleaved_);
}

// ============================================================================
// DumpTilingInfo — log tiling data for debugging
// ============================================================================
void ClippedSwigluTilingArch35::DumpTilingInfo()
{
    if (tilingData_ == nullptr) {
        return;
    }
    OP_LOGI(context_, "=== ClippedSwiglu 910d Tiling Info ===");
    OP_LOGI(context_, "realCoreNum=%ld", tilingData_->realCoreNum);
    OP_LOGI(context_, "dimBatchSize=%ld", tilingData_->dimBatchSize);
    OP_LOGI(context_, "dimH=%ld", tilingData_->dimH);
    OP_LOGI(context_, "groupNum=%ld", tilingData_->groupNum);
    OP_LOGI(context_, "hUbFactor=%ld", tilingData_->hUbFactor);
    OP_LOGI(context_, "bUbFactor=%ld", tilingData_->bUbFactor);
    OP_LOGI(context_, "gluAlpha=%f", tilingData_->gluAlpha);
    OP_LOGI(context_, "gluLimit=%f", tilingData_->gluLimit);
    OP_LOGI(context_, "gluBias=%f", tilingData_->gluBias);
    OP_LOGI(context_, "tilingKey=%lu (isGroup=%ld, isInterleaved=%ld)",
            GetTilingKey(), isGroup_, isInterleaved_);
    OP_LOGI(context_, "coreNumAll=%lu, ubSize=%lu", coreNumAll_, ubSize_);
}

// ============================================================================
// TilingForClippedSwigluRegbase — dispatch entry called from main tiling
// ============================================================================
ge::graphStatus TilingForClippedSwigluRegbase(gert::TilingContext* context)
{
    OP_LOGD(context, "Enter TilingForClippedSwigluRegbase.");
    ClippedSwigluTilingArch35 tiling(context);
    OP_CHECK_IF(
        tiling.Init() != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "ClippedSwigluTilingArch35 init failed."),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        tiling.DoTiling() != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "ClippedSwigluTilingArch35 DoTiling failed."),
        return ge::GRAPH_FAILED);
    OP_LOGD(context, "Exit TilingForClippedSwigluRegbase.");
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling
