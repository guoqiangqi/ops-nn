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
 * \file repeat_interleave_tiling_nc.cpp
 * \brief RepeatInterleave 非连续输入(NDDMA 直读) tiling 实现。
 */

#include "repeat_interleave_tiling_nc.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "op_host/tiling_templates_registry.h"

namespace optiling {
static constexpr uint32_t INDEX_X_INPUT = 0;
static constexpr uint32_t INDEX_REPEATS_INPUT = 1;
static constexpr int64_t AXIS_DEFAULT_VALUE = 1000;
static constexpr int64_t NC_UB_ALIGN = 32;
static constexpr int64_t NC_CACHELINE_SIZE = 128;
// NDDMA src stride 位域上限(元素单位)
static constexpr int64_t NC_STRIDE_LIMIT = (1LL << 40);

bool RepeatInterleaveTilingKernelNc::IsCapable() { return context_->InputIsView(INDEX_X_INPUT); }

ge::graphStatus RepeatInterleaveTilingKernelNc::GetShapeAttrsInfo()
{
    if (!context_->InputIsView(INDEX_X_INPUT)) {
        // 非视图输入由存量模板处理
        return RepeatInterleaveBaseTiling::GetShapeAttrsInfo();
    }
    return ParseViewInfo();
}

ge::graphStatus RepeatInterleaveTilingKernelNc::ParseViewInfo()
{
    // 视图 shape / stride / storage / offset
    auto xShapePtr = context_->GetRequiredInputShape(INDEX_X_INPUT);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xShapePtr);
    auto inputStride = context_->GetInputStride(INDEX_X_INPUT);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputStride);
    auto viewShape = xShapePtr->GetShape();
    viewDimNum_ = static_cast<int64_t>(viewShape.GetDimNum());
    if (viewDimNum_ < 1 || viewDimNum_ > NC_DIM_NUM) {
        OP_LOGE(context_->GetNodeName(), "nc: view rank %ld is not in [1, %ld]", viewDimNum_, NC_DIM_NUM);
        return ge::GRAPH_FAILED;
    }
    if (static_cast<int64_t>(inputStride->GetDimNum()) != viewDimNum_) {
        OP_LOGE(context_->GetNodeName(), "nc: view stride dim num mismatch, expect %ld", viewDimNum_);
        return ge::GRAPH_FAILED;
    }
    for (int64_t i = 0; i < NC_DIM_NUM; ++i) {
        if (i < viewDimNum_) {
            viewShape_[i] = viewShape.GetDim(i);
            viewStride_[i] = inputStride->GetStride(static_cast<size_t>(i));
        } else {
            viewShape_[i] = 1;
            viewStride_[i] = 0;
        }
    }
    storageSize_ = static_cast<int64_t>(xShapePtr->GetStorageShape().GetShapeSize());
    int64_t inputOffset = context_->GetInputOffset(INDEX_X_INPUT);
    viewOffset_ = inputOffset > 0 ? inputOffset : 0;

    // 逻辑输入 shape 取视图 shape, 供基类 CheckShape 使用
    inputShape_ = viewShape;

    auto repeatShapePtr = context_->GetRequiredInputShape(INDEX_REPEATS_INPUT);
    OP_CHECK_NULL_WITH_CONTEXT(context_, repeatShapePtr);
    repeatShape_ = repeatShapePtr->GetShape();

    auto yShapePtr = context_->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, yShapePtr);
    yShape_ = yShapePtr->GetStorageShape();

    auto* attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    auto* attrAxis = attrs->GetAttrPointer<int64_t>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrAxis);
    axis_ = *attrAxis;
    axis_ = axis_ < 0 ? axis_ + viewDimNum_ : axis_;
    if (axis_ == AXIS_DEFAULT_VALUE) {
        axis_ = viewDimNum_ - 1;
        isDefaultAxis_ = true;
    }

    auto inputXPtr = context_->GetRequiredInputDesc(INDEX_X_INPUT);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputXPtr);
    inputDtype_ = inputXPtr->GetDataType();

    auto repeatsPtr = context_->GetRequiredInputDesc(INDEX_REPEATS_INPUT);
    OP_CHECK_NULL_WITH_CONTEXT(context_, repeatsPtr);
    repeatDtype_ = repeatsPtr->GetDataType();

    ge::graphStatus ret = CheckShape();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    return CheckDtype();
}

ge::graphStatus RepeatInterleaveTilingKernelNc::ValidateNcParams()
{
    // 仅 dav-3510/5102 存在 NDDMA 指令
    auto platformInfoPtr = context_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, platformInfoPtr);
    const auto curArch = platform_ascendc::PlatformAscendC(platformInfoPtr).GetCurNpuArch();
    if (curArch != NpuArch::DAV_3510 && curArch != NpuArch::DAV_5102) {
        OP_LOGE(context_->GetNodeName(), "nc: non-contiguous input is only supported on dav-3510/5102.");
        return ge::GRAPH_FAILED;
    }
    if (axis_ != 0) {
        OP_LOGE(context_->GetNodeName(), "nc: only dim == 0 is supported for non-contiguous input, got %ld", axis_);
        return ge::GRAPH_FAILED;
    }
    if (inputDtype_ == ge::DT_BOOL) {
        OP_LOGE(context_->GetNodeName(), "nc: bool input is not supported.");
        return ge::GRAPH_FAILED;
    }
    if (repeatDtype_ != ge::DT_INT32 && repeatDtype_ != ge::DT_INT64) {
        OP_LOGE(context_->GetNodeName(), "nc: repeats dtype must be int32/int64.");
        return ge::GRAPH_FAILED;
    }

    dimD_ = viewShape_[0];
    rowLen_ = viewShape_[1] * viewShape_[2] * viewShape_[3];
    if (dimD_ <= 0 || rowLen_ <= 0) {
        OP_LOGE(context_->GetNodeName(), "nc: invalid shape, D=%ld rowLen=%ld", dimD_, rowLen_);
        return ge::GRAPH_FAILED;
    }

    // stride: 非负; dim0 在 D>1 时为正; 参与寻址的尾轴 stride 非 0(不做 broadcast)
    for (int64_t i = 0; i < NC_DIM_NUM; ++i) {
        if (viewStride_[i] < 0 || viewStride_[i] >= NC_STRIDE_LIMIT) {
            OP_LOGE(context_->GetNodeName(), "nc: stride[%ld]=%ld is out of [0, 2^40)", i, viewStride_[i]);
            return ge::GRAPH_FAILED;
        }
    }
    if (dimD_ > 1 && viewStride_[0] == 0) {
        OP_LOGE(context_->GetNodeName(), "nc: zero stride on dim0 (broadcast) is not supported.");
        return ge::GRAPH_FAILED;
    }
    for (int64_t i = 1; i < NC_DIM_NUM; ++i) {
        if (viewShape_[i] > 1 && viewStride_[i] == 0) {
            OP_LOGE(context_->GetNodeName(), "nc: broadcast stride on dim %ld is not supported.", i);
            return ge::GRAPH_FAILED;
        }
    }

    // 越界校验
    int64_t maxAddr = (dimD_ - 1) * viewStride_[0];
    for (int64_t i = 1; i < NC_DIM_NUM; ++i) {
        maxAddr += (viewShape_[i] - 1) * viewStride_[i];
    }
    if (viewOffset_ + maxAddr > storageSize_ - 1) {
        OP_LOGE(context_->GetNodeName(), "nc: view access exceeds storage, maxAddr=%ld storage=%ld offset=%ld", maxAddr,
                storageSize_, viewOffset_);
        return ge::GRAPH_FAILED;
    }

    totalOutRows_ = yShape_.GetDim(0);
    if (repeatShape_.GetDimNum() == 0 || repeatShape_.GetDim(0) == 1) {
        // scalar repeats: 标量值可由输出长度反推
        if (totalOutRows_ % dimD_ != 0) {
            OP_LOGE(context_->GetNodeName(), "nc: output rows %ld is not divisible by D %ld", totalOutRows_, dimD_);
            return ge::GRAPH_FAILED;
        }
        repeatsScalarValue_ = totalOutRows_ / dimD_;
    } else {
        repeatsScalarValue_ = -1;
        if (repeatShape_.GetDim(0) != dimD_) {
            OP_LOGE(context_->GetNodeName(), "nc: repeats length %ld mismatch D %ld", repeatShape_.GetDim(0), dimD_);
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

void RepeatInterleaveTilingKernelNc::ComputeKeptDims()
{
    keptNum_ = 0;
    for (int64_t i = 1; i < NC_DIM_NUM; ++i) {
        if (viewShape_[i] > 1) {
            keptSize_[keptNum_] = viewShape_[i];
            keptStride_[keptNum_] = viewStride_[i];
            keptNum_++;
        }
    }
    innermostSize_ = keptNum_ > 0 ? keptSize_[keptNum_ - 1] : 1;
}

void RepeatInterleaveTilingKernelNc::ComputeFillPlan()
{
    // UB 预算: xIn(双缓冲) + xOut(双缓冲) + repeats 单缓冲
    int64_t tSize = static_cast<int64_t>(ge::GetSizeByDataType(inputDtype_));
    int64_t uSize = static_cast<int64_t>(ge::GetSizeByDataType(repeatDtype_));
    int64_t ubFactor = ubSize_ / 2 / (2 * tSize + uSize);
    ubFactor = ubFactor / NC_UB_ALIGN * NC_UB_ALIGN;
    if (ubFactor < NC_UB_ALIGN) {
        ubFactor = NC_UB_ALIGN;
    }
    ubFactor_ = ubFactor;

    if (keptNum_ == 0) {
        // 每行仅 1 个元素
        unitSize_ = 1;
        chunkSize_ = 1;
        level_ = 1;
        return;
    }

    int64_t suffix[NC_KEPT_NUM] = {0, 0, 0};
    suffix[keptNum_ - 1] = keptSize_[keptNum_ - 1];
    for (int64_t i = keptNum_ - 2; i >= 0; --i) {
        suffix[i] = suffix[i + 1] * keptSize_[i];
    }

    if (suffix[keptNum_ - 1] > ubFactor_) {
        // 最内层维都放不下: 逐最内层行切块, 单层 NDDMA
        unitSize_ = suffix[keptNum_ - 1];
        chunkSize_ = ubFactor_;
        level_ = 1;
        return;
    }

    // 取不超过 ubFactor 的最粗后缀作为对齐粒度
    unitSize_ = suffix[keptNum_ - 1];
    int64_t unitLevels = 1;
    for (int64_t i = keptNum_ - 2; i >= 0; --i) {
        if (suffix[i] <= ubFactor_) {
            unitSize_ = suffix[i];
            unitLevels = keptNum_ - i;
        }
    }
    level_ = std::min(unitLevels + 1, keptNum_);
    chunkSize_ = (ubFactor_ / unitSize_) * unitSize_;
    if (chunkSize_ > rowLen_) {
        chunkSize_ = rowLen_;
    }
}

void RepeatInterleaveTilingKernelNc::ComputeCoreSplit()
{
    int64_t rowSplit = std::min(dimD_, totalCoreNum_);
    eachCoreRowCount_ = CeilDivNc(dimD_, rowSplit);
    rowSplit = CeilDivNc(dimD_, eachCoreRowCount_);
    tailCoreRowCount_ = dimD_ - eachCoreRowCount_ * (rowSplit - 1);

    // 行内 tile 切分: 行数不足以占满核时, 把每行再切成多个 tile
    int64_t fillUnit = unitSize_ <= ubFactor_ ? chunkSize_ : innermostSize_;
    int64_t maxCp = rowLen_ / (2 * fillUnit);
    if (maxCp < 1) {
        maxCp = 1;
    }
    cpSlice_ = std::min(totalCoreNum_ / rowSplit, maxCp);
    if (cpSlice_ < 1) {
        cpSlice_ = 1;
    }
    cpTileSize_ = CeilDivNc(CeilDivNc(rowLen_, cpSlice_), fillUnit) * fillUnit;
    if (cpTileSize_ > rowLen_) {
        cpTileSize_ = rowLen_;
    }
    cpSlice_ = std::max<int64_t>(1, CeilDivNc(rowLen_, cpTileSize_));
    usedCoreNum_ = rowSplit * cpSlice_;
}

ge::graphStatus RepeatInterleaveTilingKernelNc::DoOpTiling()
{
    auto ret = ValidateNcParams();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    ComputeKeptDims();
    ComputeFillPlan();
    ComputeCoreSplit();
    return ge::GRAPH_SUCCESS;
}

uint64_t RepeatInterleaveTilingKernelNc::GetTilingKey() const { return static_cast<uint64_t>(NC_TILING_KEY); }

void RepeatInterleaveTilingKernelNc::SaveTilingData()
{
    tilingData_.set_dimD(dimD_);
    tilingData_.set_rowLen(rowLen_);
    tilingData_.set_strideD(viewStride_[0]);
    tilingData_.set_keptNum(keptNum_);
    tilingData_.set_keptSize(keptSize_);
    tilingData_.set_keptStride(keptStride_);
    tilingData_.set_level(level_);
    tilingData_.set_unitSize(unitSize_);
    tilingData_.set_chunkSize(chunkSize_);
    tilingData_.set_innermostSize(innermostSize_);
    tilingData_.set_ubFactor(ubFactor_);
    tilingData_.set_usedCoreNum(usedCoreNum_);
    tilingData_.set_eachCoreRowCount(eachCoreRowCount_);
    tilingData_.set_tailCoreRowCount(tailCoreRowCount_);
    tilingData_.set_cpSlice(cpSlice_);
    tilingData_.set_cpTileSize(cpTileSize_);
    tilingData_.set_repeatsCount(repeatsScalarValue_);
    tilingData_.set_totalOutRows(totalOutRows_);
}

ge::graphStatus RepeatInterleaveTilingKernelNc::PostTiling()
{
    SaveTilingData();
    context_->SetBlockDim(static_cast<uint32_t>(usedCoreNum_));
    context_->SetScheduleMode(1);
    context_->SetLocalMemorySize(static_cast<uint32_t>(ubSize_));
    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RepeatInterleaveTilingKernelNc::GetWorkspaceSize()
{
    auto platformInfo = context_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    size_t sysWorkspace = ascendcPlatform.GetLibApiWorkSpaceSize();
    // 预留用户空间, 保证 Kernel 侧 GetUserWorkspace 非空
    sysWorkspace += static_cast<size_t>(totalCoreNum_) * NC_CACHELINE_SIZE;
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    currentWorkspace[0] = sysWorkspace;
    return ge::GRAPH_SUCCESS;
}

void RepeatInterleaveTilingKernelNc::DumpTilingInfo()
{
    std::ostringstream info;
    info << "nc: D=" << dimD_ << ", rowLen=" << rowLen_ << ", strideD=" << viewStride_[0] << ", keptNum=" << keptNum_
         << ", level=" << level_ << ", unitSize=" << unitSize_ << ", chunkSize=" << chunkSize_
         << ", ubFactor=" << ubFactor_ << ", usedCoreNum=" << usedCoreNum_ << ", eachCoreRowCount=" << eachCoreRowCount_
         << ", cpSlice=" << cpSlice_ << ", cpTileSize=" << cpTileSize_ << ", repeatsCount=" << repeatsScalarValue_
         << ", totalOutRows=" << totalOutRows_;
    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

REGISTER_TILING_TEMPLATE("RepeatInterleave", RepeatInterleaveTilingKernelNc, 0);
} // namespace optiling
