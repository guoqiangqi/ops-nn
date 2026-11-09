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
#include <cstdlib>
#include "op_host/tiling_templates_registry.h"

namespace optiling {
static constexpr uint32_t INDEX_X_INPUT = 0;
static constexpr uint32_t INDEX_REPEATS_INPUT = 1;
static constexpr int64_t AXIS_DEFAULT_VALUE = 1000;
static constexpr int64_t NC_UB_ALIGN = 32;
static constexpr int64_t NC_CACHELINE_SIZE = 128;
// NDDMA src stride 位域上限(元素单位)
static constexpr int64_t NC_STRIDE_LIMIT = (1LL << 40);

// 调试开关: 设置 NC_FORCE_NDDMA_KEY 环境变量后, NC 模板强制接管全部输入(含连续)并路由
// 到 NDDMA(103), 用于 kernel 模式打点/单分支调试; 默认关闭, 不影响正常路由。
static bool IsForceNddma()
{
    const char* env = getenv("NC_FORCE_NDDMA_KEY");
    return env != nullptr && env[0] != '\0' && env[0] != '0';
}

// 判断给定 shape+stride 是否为连续布局(从最后一维向前连乘)。size==1 的维不破坏连续性。
static bool IsContiguousStride(const gert::Shape& shape, const gert::Stride& stride)
{
    int64_t expected = 1;
    for (int64_t i = static_cast<int64_t>(shape.GetDimNum()) - 1; i >= 0; --i) {
        if (shape.GetDim(i) > 1) {
            if (stride.GetStride(i) != expected) {
                return false;
            }
            expected *= shape.GetDim(i);
        }
    }
    return true;
}

bool RepeatInterleaveTilingKernelNc::IsCapable()
{
    if (IsForceNddma()) {
        return true;
    }
    return CanHandleNc();
}

// 判定本模板能否处理当前输入: 仅 dav-3510/5102 + 元数据自洽 + 真非连续。
// 供 GetShapeAttrsInfo(早于 IsCapable 执行) 与 IsCapable 共用, 条件须与
// op_api/aclnn_repeat_interleave.cpp 的 IsNcDirectReadSupported 保持一致, 改动需两处同步。
bool RepeatInterleaveTilingKernelNc::CanHandleNc()
{
    // 调试开关: force 模式下无条件接管(GetShapeAttrsInfo 先于 IsCapable 执行,
    // 必须在此同步生效; ParseViewInfo 已支持 stride 元数据缺失时合成连续 stride)
    if (IsForceNddma()) {
        return true;
    }
    // ① 仅 dav-3510/5102 存在 NDDMA 指令, 其余架构(如 dav-2201)交还存量模板
    auto platformInfoPtr = context_->GetPlatformInfo();
    if (platformInfoPtr == nullptr) {
        return false;
    }
    const auto curArch = platform_ascendc::PlatformAscendC(platformInfoPtr).GetCurNpuArch();
    if (curArch != NpuArch::DAV_3510 && curArch != NpuArch::DAV_5102) {
        return false;
    }
    // ② 输入元数据自洽: stride 缺失或与 viewShape 维度不一致时不可直读
    //    (op_api 内部 reshape/contiguous 中间节点可能携带 view 标记但无有效 stride)
    auto shapePtr = context_->GetRequiredInputShape(INDEX_X_INPUT);
    auto stridePtr = context_->GetInputStride(INDEX_X_INPUT);
    if (shapePtr == nullptr || stridePtr == nullptr) {
        return false;
    }
    const auto viewShape = shapePtr->GetShape();
    const int64_t dimNum = static_cast<int64_t>(viewShape.GetDimNum());
    if (dimNum < 1 || dimNum > NC_DIM_NUM) {
        return false;
    }
    if (static_cast<int64_t>(stridePtr->GetDimNum()) != dimNum) {
        return false;
    }
    // ③ 连续布局交还存量模板, 仅真非连续视图才走 NC 直读
    return !IsContiguousStride(viewShape, *stridePtr);
}

ge::graphStatus RepeatInterleaveTilingKernelNc::GetShapeAttrsInfo()
{
    // 注意: TilingBaseClass::DoTiling 中 GetShapeAttrsInfo 先于 IsCapable 执行,
    // 且此处的 GRAPH_FAILED 会中止整个 tiling(不 fallthrough)。
    // 因此未通过 CanHandleNc 的输入必须走 base 实现并让后续 IsCapable 返回 false。
    if (!CanHandleNc()) {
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
    auto viewShape = xShapePtr->GetShape();
    viewDimNum_ = static_cast<int64_t>(viewShape.GetDimNum());
    if (viewDimNum_ < 1 || viewDimNum_ > NC_DIM_NUM) {
        OP_LOGE(context_->GetNodeName(), "nc: view rank %ld is not in [1, %ld]", viewDimNum_, NC_DIM_NUM);
        return ge::GRAPH_FAILED;
    }
    // force 模式(kernel 连续输入无 stride 元数据): 合成连续 stride
    static gert::Stride synthStride;
    if (IsForceNddma() && (inputStride == nullptr || static_cast<int64_t>(inputStride->GetDimNum()) != viewDimNum_)) {
        synthStride.SetDimNum(viewDimNum_);
        int64_t s = 1;
        for (int64_t i = viewDimNum_ - 1; i >= 0; --i) {
            synthStride.SetStride(i, s);
            s *= viewShape.GetDim(i);
        }
        OP_LOGI(context_->GetNodeName(), "nc: force mode, synthesize contiguous strides for kernel input.");
        inputStride = &synthStride;
    }
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputStride);
    if (static_cast<int64_t>(inputStride->GetDimNum()) != viewDimNum_) {
        OP_LOGE(context_->GetNodeName(), "nc: view stride dim num mismatch, expect %ld", viewDimNum_);
        return ge::GRAPH_FAILED;
    }
    // 补齐到 4 维: 缺失尾轴 size=1 / stride=0, 不参与寻址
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

    rowCount_ = viewShape_[0];
    rowElemCount_ = viewShape_[1] * viewShape_[2] * viewShape_[3];
    if (rowCount_ <= 0 || rowElemCount_ <= 0) {
        OP_LOGE(context_->GetNodeName(), "nc: invalid shape, D=%ld rowElemCount=%ld", rowCount_, rowElemCount_);
        return ge::GRAPH_FAILED;
    }

    // stride: 非负; dim0 在 D>1 时为正; 参与寻址的尾轴 stride 非 0(不做 broadcast)
    for (int64_t i = 0; i < NC_DIM_NUM; ++i) {
        if (viewStride_[i] < 0 || viewStride_[i] >= NC_STRIDE_LIMIT) {
            OP_LOGE(context_->GetNodeName(), "nc: stride[%ld]=%ld is out of [0, 2^40)", i, viewStride_[i]);
            return ge::GRAPH_FAILED;
        }
    }
    if (rowCount_ > 1 && viewStride_[0] == 0) {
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
    int64_t maxAddr = (rowCount_ - 1) * viewStride_[0];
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
        if (totalOutRows_ % rowCount_ != 0) {
            OP_LOGE(context_->GetNodeName(), "nc: output rows %ld is not divisible by D %ld", totalOutRows_, rowCount_);
            return ge::GRAPH_FAILED;
        }
        repeatScalarValue_ = totalOutRows_ / rowCount_;
    } else {
        repeatScalarValue_ = -1;
        if (repeatShape_.GetDim(0) != rowCount_) {
            OP_LOGE(context_->GetNodeName(), "nc: repeats length %ld mismatch D %ld", repeatShape_.GetDim(0),
                    rowCount_);
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

void RepeatInterleaveTilingKernelNc::ComputeTailDims()
{
    // 剔除 size==1 的尾轴, 只保留参与寻址的维(顺序保持外 -> 内)
    tailDimNum_ = 0;
    for (int64_t i = 1; i < NC_DIM_NUM; ++i) {
        if (viewShape_[i] > 1) {
            tailDimSize_[tailDimNum_] = viewShape_[i];
            tailDimStride_[tailDimNum_] = viewStride_[i];
            tailDimNum_++;
        }
    }
    innermostDimSize_ = tailDimNum_ > 0 ? tailDimSize_[tailDimNum_ - 1] : 1;
}

void RepeatInterleaveTilingKernelNc::ComputeFillPlan()
{
    // UB 预算: xIn(双缓冲) + xOut(双缓冲) + repeats 单缓冲
    int64_t elemBytes = static_cast<int64_t>(ge::GetSizeByDataType(inputDtype_));
    int64_t repeatElemBytes = static_cast<int64_t>(ge::GetSizeByDataType(repeatDtype_));
    int64_t ubFactor = ubSize_ / 2 / (2 * elemBytes + repeatElemBytes);
    ubFactor = ubFactor / NC_UB_ALIGN * NC_UB_ALIGN;
    if (ubFactor < NC_UB_ALIGN) {
        ubFactor = NC_UB_ALIGN;
    }
    ubFactor_ = ubFactor;

    if (tailDimNum_ == 0) {
        // 每行仅 1 个元素
        alignUnitSize_ = 1;
        copyBlockSize_ = 1;
        dmaLevel_ = 1;
        return;
    }

    // 后缀积: innerDimProd[i] = 第 i 维之后所有维的乘积(该维走一步在行内跨越的元素数)
    int64_t innerDimProd[NC_TAIL_DIM_NUM] = {0, 0, 0};
    innerDimProd[tailDimNum_ - 1] = tailDimSize_[tailDimNum_ - 1];
    for (int64_t i = tailDimNum_ - 2; i >= 0; --i) {
        innerDimProd[i] = innerDimProd[i + 1] * tailDimSize_[i];
    }

    if (innerDimProd[tailDimNum_ - 1] > ubFactor_) {
        // 最内层维都放不下: 逐最内层行切块, 单层 NDDMA
        alignUnitSize_ = innerDimProd[tailDimNum_ - 1];
        copyBlockSize_ = ubFactor_;
        dmaLevel_ = 1;
        return;
    }

    // 取不超过 ubFactor 的最粗后缀作为对齐粒度: 让每次填充覆盖尽量多的完整内层块
    alignUnitSize_ = innerDimProd[tailDimNum_ - 1];
    int64_t coveredTailDimNum = 1;
    for (int64_t i = tailDimNum_ - 2; i >= 0; --i) {
        if (innerDimProd[i] <= ubFactor_) {
            alignUnitSize_ = innerDimProd[i];
            coveredTailDimNum = tailDimNum_ - i;
        }
    }
    // dmaLevel = 满维数 + 1(部分维); 填满整行时等于 tailDimNum
    dmaLevel_ = std::min(coveredTailDimNum + 1, tailDimNum_);
    // 块长取 alignUnitSize 的整数倍(保证窗口对齐), 且不超过一行
    copyBlockSize_ = (ubFactor_ / alignUnitSize_) * alignUnitSize_;
    if (copyBlockSize_ > rowElemCount_) {
        copyBlockSize_ = rowElemCount_;
    }
}

void RepeatInterleaveTilingKernelNc::ComputeCoreSplit()
{
    // 行切: 每个核负责 rowsPerCore 个连续行; 回算后 rowGroupNum 可能小于 D
    int64_t rowGroupNum = std::min(rowCount_, totalCoreNum_);
    rowsPerCore_ = CeilDivNc(rowCount_, rowGroupNum);
    rowGroupNum = CeilDivNc(rowCount_, rowsPerCore_);
    tailCoreRows_ = rowCount_ - rowsPerCore_ * (rowGroupNum - 1);

    // 列切: 行数不足以占满核时, 把每行再切成多个 tile
    int64_t fillAlignSize = alignUnitSize_ <= ubFactor_ ? copyBlockSize_ : innermostDimSize_;
    // 每个 tile 至少容纳 2 个 fill, 避免切得过碎
    int64_t maxColTileNum = rowElemCount_ / (2 * fillAlignSize);
    if (maxColTileNum < 1) {
        maxColTileNum = 1;
    }
    // 可用核数 = 总核数 / 行组数; 与"别切太碎"的上限取小
    colTileNum_ = std::min(totalCoreNum_ / rowGroupNum, maxColTileNum);
    if (colTileNum_ < 1) {
        colTileNum_ = 1;
    }
    // tile 尺寸先均分, 再向上对齐到 fill 粒度(tile 边界必须与 fill 边界重合)
    colTileElemCount_ = CeilDivNc(CeilDivNc(rowElemCount_, colTileNum_), fillAlignSize) * fillAlignSize;
    if (colTileElemCount_ > rowElemCount_) {
        colTileElemCount_ = rowElemCount_;
    }
    // 对齐后回算实际 tile 数; 最后一个 tile 由 rowElemCount 截断
    colTileNum_ = std::max<int64_t>(1, CeilDivNc(rowElemCount_, colTileElemCount_));
    usedCoreNum_ = rowGroupNum * colTileNum_;
}

ge::graphStatus RepeatInterleaveTilingKernelNc::DoOpTiling()
{
    auto ret = ValidateNcParams();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    // 形状归一 -> 填充计划(对齐粒度/层数/块长) -> 二维分核
    ComputeTailDims();
    ComputeFillPlan();
    ComputeCoreSplit();
    return ge::GRAPH_SUCCESS;
}

uint64_t RepeatInterleaveTilingKernelNc::GetTilingKey() const
{
    // 调试: force 模式按环境变量取 key(缺省 103=NDDMA)
    const char* forceKey = getenv("NC_FORCE_NDDMA_KEY");
    if (forceKey != nullptr && forceKey[0] != '\0') {
        return static_cast<uint64_t>(atoi(forceKey));
    }
    return static_cast<uint64_t>(NC_TILING_KEY);
}

void RepeatInterleaveTilingKernelNc::SaveTilingData()
{
    tilingData_.set_rowCount(rowCount_);
    tilingData_.set_rowElemCount(rowElemCount_);
    tilingData_.set_rowStride(viewStride_[0]);
    tilingData_.set_tailDimNum(tailDimNum_);
    tilingData_.set_tailDimSize(tailDimSize_);
    tilingData_.set_tailDimStride(tailDimStride_);
    tilingData_.set_dmaLevel(dmaLevel_);
    tilingData_.set_alignUnitSize(alignUnitSize_);
    tilingData_.set_copyBlockSize(copyBlockSize_);
    tilingData_.set_innermostDimSize(innermostDimSize_);
    tilingData_.set_ubFactor(ubFactor_);
    tilingData_.set_usedCoreNum(usedCoreNum_);
    tilingData_.set_rowsPerCore(rowsPerCore_);
    tilingData_.set_tailCoreRows(tailCoreRows_);
    tilingData_.set_colTileNum(colTileNum_);
    tilingData_.set_colTileElemCount(colTileElemCount_);
    tilingData_.set_repeatScalarValue(repeatScalarValue_);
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
    info << "nc: rowCount=" << rowCount_ << ", rowElemCount=" << rowElemCount_ << ", rowStride=" << viewStride_[0]
         << ", tailDimNum=" << tailDimNum_ << ", dmaLevel=" << dmaLevel_ << ", alignUnitSize=" << alignUnitSize_
         << ", copyBlockSize=" << copyBlockSize_ << ", ubFactor=" << ubFactor_ << ", usedCoreNum=" << usedCoreNum_
         << ", rowsPerCore=" << rowsPerCore_ << ", colTileNum=" << colTileNum_
         << ", colTileElemCount=" << colTileElemCount_ << ", repeatScalarValue=" << repeatScalarValue_
         << ", totalOutRows=" << totalOutRows_;
    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

REGISTER_TILING_TEMPLATE("RepeatInterleave", RepeatInterleaveTilingKernelNc, 0);
} // namespace optiling
