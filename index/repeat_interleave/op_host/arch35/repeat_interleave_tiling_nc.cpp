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
static constexpr int64_t NC_UB_ALIGN = 32; // 去掉NC
static constexpr int64_t NC_CACHELINE_SIZE = 128;
// UB 预留: TPipe/对齐余量, 不参与三块缓冲的分配
static constexpr int64_t NC_UB_RESERVED_BYTES = 2 * 1024;
// repeats 分块加载的字节上限: 太小会频繁 MTE2->S 同步, 太大会挤占 xOut
static constexpr int64_t NC_REPEAT_CHUNK_BYTES = 16 * 1024;
// 单次 VF 展开的份数上限(uint16)
static constexpr int64_t NC_MAX_COPIES_PER_LOOP = 65535;
// 列块元素数下限(约 512B): 切得太碎时单次 DMA 太小, 反而变慢
static constexpr int64_t NC_MIN_TILE_BYTES = 512;
// 行跨度过小时不切列(多开核没有收益): 行内元素最大跨度达到该值才考虑切列
static constexpr int64_t NC_MIN_ROW_SPAN_BYTES = 128 * 1024;
// NDDMA src stride 位域上限(元素单位)
static constexpr int64_t NC_STRIDE_LIMIT = (1LL << 40);
// LoopMode 部分行写回要求 blockLen/目的地址/步长按 32B 对齐(MTE 非原子搬运)
static constexpr int64_t NC_MTE_ALIGN_BYTES = 32;

bool RepeatInterleaveTilingKernelNc::IsCapable()
{
    if (!ncActive_) {
        return false;
    }
    // 架构门控前置到 IsCapable: DoOpTiling 阶段的 GRAPH_FAILED 会中止整个 tiling 流程(不落模板),
    // 无 NDDMA 的架构必须在此让出, 由注册表落到后续 SIMT 模板
    auto platformInfoPtr = context_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, platformInfoPtr);
    const auto curArch = platform_ascendc::PlatformAscendC(platformInfoPtr).GetCurNpuArch();
    if (curArch != NpuArch::DAV_3510 && curArch != NpuArch::DAV_5102 && curArch != NpuArch::DAV_9201 &&
        curArch != NpuArch::DAV_9202) {
        return false;
    }
    // BOOL 输入 NC 不支持: 让出给 SIMT 模板(BOOL 走原始字节拷贝)
    if (inputDtype_ == ge::DT_BOOL) {
        return false;
    }
    // repeat 轴为尾轴时让出 SIMT 模板(路由约定与导师对齐): 输出为源行元素逐点展开,
    // NDDMA 整段搬运优势失效, SIMT 按输出元素一次整除定位源元素、全量并行且写连续合并, 更高效
    if (axis_ == viewDimNum_ - 1) {
        return false;
    }
    return true;
}

ge::graphStatus RepeatInterleaveTilingKernelNc::GetShapeAttrsInfo()
{
    if (!context_->InputIsView(INDEX_X_INPUT)) {
        // 非视图输入由存量模板处理: ncActive_ 保持 false → IsCapable false → 落存量模板
        return RepeatInterleaveBaseTiling::GetShapeAttrsInfo();
    }
    // 视图标记存在但 stride 元数据缺失/维度不符(如 op_api 物化后框架的标记残留):
    // 同样交还基类解析并保持 ncActive_=false → IsCapable false → DoTiling 返回
    // GRAPH_PARAM_INVALID → 注册器按 "本类不支持" 落到 priority 1/2 存量模板
    auto inputStride = context_->GetInputStride(INDEX_X_INPUT);
    auto shapePtr = context_->GetRequiredInputShape(INDEX_X_INPUT);
    if (inputStride == nullptr || shapePtr == nullptr ||
        static_cast<int64_t>(inputStride->GetDimNum()) != static_cast<int64_t>(shapePtr->GetShape().GetDimNum())) {
        return RepeatInterleaveBaseTiling::GetShapeAttrsInfo();
    }
    ge::graphStatus ret = ParseViewInfo();
    ncActive_ = (ret == ge::GRAPH_SUCCESS);
    return ret;
}

ge::graphStatus RepeatInterleaveTilingKernelNc::ParseViewInfo() // 多余，直接用基类
{
    // 视图 shape / stride / storage / offset
    auto xShapePtr = context_->GetRequiredInputShape(INDEX_X_INPUT);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xShapePtr);
    auto viewShape = xShapePtr->GetShape();
    viewDimNum_ = static_cast<int64_t>(viewShape.GetDimNum());
    if (viewDimNum_ < 1 || viewDimNum_ > NC_DIM_NUM) {
        OP_LOGE(context_->GetNodeName(), "nc: view rank %ld is not in [1, %ld]", viewDimNum_, NC_DIM_NUM);
        return ge::GRAPH_FAILED;
    } // 放到iscapable
    auto inputStride = context_->GetInputStride(INDEX_X_INPUT);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputStride);
    if (static_cast<int64_t>(inputStride->GetDimNum()) != viewDimNum_) {
        OP_LOGE(context_->GetNodeName(), "nc: view stride dim num mismatch, expect %ld", viewDimNum_);
        return ge::GRAPH_FAILED;
    }
    for (int64_t i = 0; i < viewDimNum_; ++i) {
        viewStride_[i] = inputStride->GetStride(static_cast<size_t>(i));
    }
    // 补齐到 4 维: 缺失尾轴 size=1 / stride=0, 不参与寻址
    for (int64_t i = 0; i < NC_DIM_NUM; ++i) {
        viewShape_[i] = i < viewDimNum_ ? viewShape.GetDim(i) : 1;
        viewStride_[i] = i < viewDimNum_ ? viewStride_[i] : 0;
    }
    storageSize_ = static_cast<int64_t>(xShapePtr->GetStorageShape().GetShapeSize()); // 多余
    int64_t inputOffset = context_->GetInputOffset(INDEX_X_INPUT);
    viewOffset_ = inputOffset > 0 ? inputOffset : 0; // 113-115多余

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
    // 仅 dav-3510/5102/9201/9202 存在 NDDMA 指令(IsCapable 已前置同判, 此处兜底防直调)
    auto platformInfoPtr = context_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, platformInfoPtr);
    const auto curArch = platform_ascendc::PlatformAscendC(platformInfoPtr).GetCurNpuArch();
    if (curArch != NpuArch::DAV_3510 && curArch != NpuArch::DAV_5102 && curArch != NpuArch::DAV_9201 &&
        curArch != NpuArch::DAV_9202) {
        OP_LOGE(context_->GetNodeName(), "nc: non-contiguous input is only supported on dav-3510/5102/9201/9202.");
        return ge::GRAPH_FAILED;
    } // 多余
    // repeat 轴可为任意维; CheckShape 已保证 axis 在 [0, rank) 内
    if (axis_ < 0 || axis_ >= viewDimNum_) {
        OP_LOGE(context_->GetNodeName(), "nc: axis %ld is out of [0, %ld)", axis_, viewDimNum_);
        return ge::GRAPH_FAILED;
    } // 多余
    if (inputDtype_ == ge::DT_BOOL) {
        OP_LOGE(context_->GetNodeName(), "nc: bool input is not supported.");
        return ge::GRAPH_FAILED;
    } // 先注释测一下
    if (repeatDtype_ != ge::DT_INT32 && repeatDtype_ != ge::DT_INT64) {
        OP_LOGE(context_->GetNodeName(), "nc: repeats dtype must be int32/int64.");
        return ge::GRAPH_FAILED;
    } // 多余checkdtype有

    if (outerCount_ <= 0 || axisLen_ <= 0 || rowElemCount_ <= 0) {
        OP_LOGE(context_->GetNodeName(), "nc: invalid shape, outerCount=%ld axisLen=%ld inner=%ld", outerCount_,
                axisLen_, rowElemCount_);
        return ge::GRAPH_FAILED;
    } // 不保留

    // stride: 非负且 < 2^40; 参与寻址的维 stride 非 0(不做 broadcast)
    for (int64_t i = 0; i < NC_DIM_NUM; ++i) {
        if (viewStride_[i] < 0 || viewStride_[i] >= NC_STRIDE_LIMIT) {
            OP_LOGE(context_->GetNodeName(), "nc: stride[%ld]=%ld is out of [0, 2^40)", i, viewStride_[i]);
            return ge::GRAPH_FAILED;
        } // 放到iscapable中
    }
    for (int64_t i = 0; i < NC_DIM_NUM; ++i) {
        if (viewShape_[i] > 1 && viewStride_[i] == 0) {
            OP_LOGE(context_->GetNodeName(), "nc: broadcast stride on dim %ld is not supported.", i);
            return ge::GRAPH_FAILED;
        } // 保留到函数里  放到iscapable中  先做，返回true再看上面的条件
    }

    // 越界校验: view 范围内可访问到的最大地址
    int64_t maxAddr = 0;
    for (int64_t i = 0; i < NC_DIM_NUM; ++i) {
        maxAddr += (viewShape_[i] - 1) * viewStride_[i];
    }
    if (viewOffset_ + maxAddr > storageSize_ - 1) {
        OP_LOGE(context_->GetNodeName(), "nc: view access exceeds storage, maxAddr=%ld storage=%ld offset=%ld", maxAddr,
                storageSize_, viewOffset_);
        return ge::GRAPH_FAILED;
    } // 200-208多余

    // repeats 只按 repeat 轴坐标索引, 长度必须为 1(标量) 或 axisLen
    totalOutAxis_ = yShape_.GetDim(axis_);
    if (repeatShape_.GetDimNum() == 0 || repeatShape_.GetDim(0) == 1) {
        // scalar repeats: 标量值可由输出轴长度反推
        if (totalOutAxis_ % axisLen_ != 0) {
            OP_LOGE(context_->GetNodeName(), "nc: output axis %ld is not divisible by K %ld", totalOutAxis_, axisLen_);
            return ge::GRAPH_FAILED;
        }
        repeatScalarValue_ = totalOutAxis_ / axisLen_;
    } else {
        repeatScalarValue_ = -1;
        if (repeatShape_.GetDim(0) != axisLen_) {
            OP_LOGE(context_->GetNodeName(), "nc: repeats length %ld mismatch K %ld", repeatShape_.GetDim(0), axisLen_);
            return ge::GRAPH_FAILED;
        } // 211-225多余
    }
    return ge::GRAPH_SUCCESS;
}

void RepeatInterleaveTilingKernelNc::ComputeRowDims()
{
    // 以 repeat 轴切分视图: 轴左侧为 outer, 轴右侧为 inner(tail).
    // size==1 的维不参与寻址, 只保留 size>1 的维(顺序保持外 -> 内).
    outerCount_ = 1;
    outerDimNum_ = 0;
    for (int64_t i = 0; i < axis_; ++i) {
        outerCount_ *= viewShape_[i];
        if (viewShape_[i] > 1) {
            outerDimSize_[outerDimNum_] = viewShape_[i];
            outerDimStride_[outerDimNum_] = viewStride_[i];
            outerDimNum_++;
        }
    }
    axisLen_ = viewShape_[axis_];
    axisStride_ = viewStride_[axis_];
    rowElemCount_ = 1;
    tailDimNum_ = 0;
    for (int64_t i = axis_ + 1; i < viewDimNum_; ++i) {
        rowElemCount_ *= viewShape_[i];
        if (viewShape_[i] > 1) {
            tailDimSize_[tailDimNum_] = viewShape_[i];
            tailDimStride_[tailDimNum_] = viewStride_[i];
            tailDimNum_++;
        }
    }
    rowCount_ = outerCount_ * axisLen_;
}

void RepeatInterleaveTilingKernelNc::ComputeRowGroup()
{
    // 行切: 每个核负责 rowsPerCore 个连续行; 回算后 rowGroupNum 可能小于 D
    rowGroupNum_ = std::min(rowCount_, totalCoreNum_);
    rowsPerCore_ = CeilDivNc(rowCount_, rowGroupNum_);
    rowGroupNum_ = CeilDivNc(rowCount_, rowsPerCore_);
    tailCoreRows_ = rowCount_ - rowsPerCore_ * (rowGroupNum_ - 1);
}

bool RepeatInterleaveTilingKernelNc::RowIsWideEnoughToSplit(int64_t elemBytes) const
{
    // 行内元素在 GM 上的最大跨度; 跨度太小说明是稠密小算子, 多开核没有收益
    if (tailDimNum_ <= 0) {
        return false;
    }
    int64_t rowSpanElements = 1;
    for (int64_t i = 0; i < tailDimNum_; ++i) {
        rowSpanElements += (tailDimSize_[i] - 1) * tailDimStride_[i];
    }
    return rowSpanElements * elemBytes >= NC_MIN_ROW_SPAN_BYTES;
}

void RepeatInterleaveTilingKernelNc::ComputeFillPlan()
{
    int64_t elemBytes = static_cast<int64_t>(ge::GetSizeByDataType(inputDtype_));
    int64_t repeatElemBytes = static_cast<int64_t>(ge::GetSizeByDataType(repeatDtype_));
    int64_t ubBytes = ubSize_ - NC_UB_RESERVED_BYTES;
    // 写回对齐粒度: 32B 折算成元素数
    writeAlignElems_ = std::max<int64_t>(1, NC_MTE_ALIGN_BYTES / elemBytes);

    // 先按可用核数决定"希望把每行切成几块", 再反推目标列块大小.
    // 这样整行放得进 UB 时也能切列, 不会退化成"一行一核".
    int64_t minTileElems = std::max<int64_t>(NC_UB_ALIGN, NC_MIN_TILE_BYTES / elemBytes);
    int64_t maxColTileNum = std::max<int64_t>(1, rowElemCount_ / minTileElems);
    int64_t availableCoreNum = std::max<int64_t>(1, totalCoreNum_ / rowGroupNum_);
    desiredColTileNum_ = std::min(availableCoreNum, maxColTileNum);
    if (!RowIsWideEnoughToSplit(elemBytes)) {
        desiredColTileNum_ = 1;
    }
    int64_t targetTileSize = CeilDivNc(rowElemCount_, desiredColTileNum_); // 282-297行切块，粗切

    // repeats 缓冲按需分配: 标量只需一个最小块; tensor 按固定字节预算分块
    if (repeatScalarValue_ > -1) {
        repeatCapacity_ = NC_UB_ALIGN;
    } else {
        int64_t repeatChunkElems = std::max<int64_t>(
            NC_UB_ALIGN, NC_REPEAT_CHUNK_BYTES / repeatElemBytes); // 直接等于NC_REPEAT_CHUNK_BYTES / repeatElemBytes
        repeatCapacity_ = std::min(axisLen_, repeatChunkElems);
        repeatCapacity_ = CeilDivNc(repeatCapacity_, NC_UB_ALIGN) * NC_UB_ALIGN;
    }
    int64_t repeatBytes = repeatCapacity_ * repeatElemBytes;

    // xIn/xOut 双缓冲, 且 xOut 至少要能放下一份完整填充: 4 * maxFill * sizeof(T)
    int64_t availableBytes = ubBytes - repeatBytes; // ubBytes->ubSize
    int64_t minFillBytes = 4 * elemBytes * NC_UB_ALIGN;
    if (availableBytes < minFillBytes) {
        availableBytes = minFillBytes;
    } // 多余
    maxFillElems_ = availableBytes / (4 * elemBytes);
    maxFillElems_ = maxFillElems_ / NC_UB_ALIGN * NC_UB_ALIGN; // maxFillElems_：ub一次往进搬最多搬多少个元素
    if (maxFillElems_ < NC_UB_ALIGN) {
        maxFillElems_ = NC_UB_ALIGN;
    } // 多余

    if (tailDimNum_ == 0) {
        // 每行仅 1 个元素
        alignUnitSize_ = 1;
        copyBlockSize_ = 1;
        dmaLevel_ = 1;
        return;
    } // 多余
    //  310-327 UB空间分配  给repeat一个固定值，其余空间均分给xIn/xOut   抽出来：getmaxinputelement

    // 后缀块: suffixProd[i] = 第 i 维及其内层所有尾轴的元素数(该维走一步在行内跨越的元素数)
    int64_t suffixProd[NC_TAIL_DIM_NUM] = {0, 0, 0};
    suffixProd[tailDimNum_ - 1] = tailDimSize_[tailDimNum_ - 1];
    for (int64_t i = tailDimNum_ - 2; i >= 0; --i) {
        suffixProd[i] = suffixProd[i + 1] * tailDimSize_[i];
    }

    // 对齐粒度同时受 UB 和目标列块约束: 不能比目标列块还大, 否则 tile 无法对齐
    int64_t alignCap = std::min(maxFillElems_, targetTileSize);
    if (suffixProd[tailDimNum_ - 1] > alignCap) {
        // 最内层维都超过目标列块: 按最内层行内切分, 单层 NDDMA(kernel 按最内层边界截断填充)
        alignUnitSize_ = 1;
        dmaLevel_ = 1;
    } else {
        // 取不超过 alignCap 的最粗后缀作为对齐粒度: 让每次填充覆盖尽量多的完整内层块
        alignUnitSize_ = suffixProd[tailDimNum_ - 1];
        int64_t coveredTailDimNum = 1;
        for (int64_t i = tailDimNum_ - 2; i >= 0; --i) {
            if (suffixProd[i] <= alignCap) {
                alignUnitSize_ = suffixProd[i];
                coveredTailDimNum = tailDimNum_ - i;
            }
        }
        // dmaLevel = 满维数 + 1(部分维); 填满整行时等于 tailDimNum
        dmaLevel_ = std::min(coveredTailDimNum + 1, tailDimNum_);
    }
    // 块长取 alignUnitSize 的整数倍(保证窗口对齐), 且不超过一行;
    // 实际填充还会被 tile 边界和部分维边界截断(kernel 侧统一处理)
    copyBlockSize_ = (maxFillElems_ / alignUnitSize_) * alignUnitSize_; // maxFillElems_->maxUbElems
    if (copyBlockSize_ > rowElemCount_) {
        copyBlockSize_ = rowElemCount_;
    } //
    // 加tile块个数向上对齐unitsize

    // 列切分后单次填充小于整行, 写回走 LoopMode 部分行路径, 填充起点/终点必须 32B 对齐.
    // 边界由 rowElemCount(行)/colTileElemCount(tile)/段边界决定, 任一无法对齐时放弃列切分,
    // 退化为整行写(普通 DataCopyPad 允许非对齐).
    bool writeAlignable = (rowElemCount_ % writeAlignElems_ == 0);
    if (dmaLevel_ == 1 && tailDimNum_ > 1) {
        // dmaLevel=1: 填充在段尾被最内层维边界截断, 段边界也须对齐
        writeAlignable = writeAlignable && (tailDimSize_[tailDimNum_ - 1] % writeAlignElems_ == 0);
    } else if (dmaLevel_ >= 2) {
        // dmaLevel>=2: 段边界/填充起点均为 alignUnitSize 的整数倍, 对齐粒度本身对齐即全部对齐
        writeAlignable = writeAlignable && (alignUnitSize_ % writeAlignElems_ == 0);
    }
    if (!writeAlignable) {
        desiredColTileNum_ = 1;
    } // GM上数据不要求32B对齐，只有在ub上寻址或分配空间时需要32b对齐
}

void RepeatInterleaveTilingKernelNc::ComputeBufferSizes()
{
    int64_t elemBytes = static_cast<int64_t>(ge::GetSizeByDataType(inputDtype_));
    int64_t repeatElemBytes = static_cast<int64_t>(ge::GetSizeByDataType(repeatDtype_));
    int64_t ubBytes = ubSize_ - NC_UB_RESERVED_BYTES;

    // 一次填充不会超过一个列块; 用实际填充长度给 xIn 定容
    if (copyBlockSize_ > colTileElemCount_) {
        copyBlockSize_ = colTileElemCount_;
    }
    if (copyBlockSize_ < 1) {
        copyBlockSize_ = 1;
    } // 387-392去掉
    xInCapacity_ = CeilDivNc(copyBlockSize_, NC_UB_ALIGN) * NC_UB_ALIGN;
    if (xInCapacity_ > maxFillElems_) {
        xInCapacity_ = maxFillElems_;
    } // 保留分析

    // xOut 拿剩余空间, 但不超过单次展开份数上限所能用到的容量
    int64_t remainBytes = ubBytes - 2 * xInCapacity_ * elemBytes - repeatCapacity_ * repeatElemBytes;
    if (remainBytes < 2 * xInCapacity_ * elemBytes) {
        remainBytes = 2 * xInCapacity_ * elemBytes;
    } // 分析
    int64_t xOutCapacity = remainBytes / (2 * elemBytes) / NC_UB_ALIGN * NC_UB_ALIGN;
    int64_t maxUseful = NC_MAX_COPIES_PER_LOOP * copyBlockSize_ / NC_UB_ALIGN * NC_UB_ALIGN;
    if (xOutCapacity > maxUseful) {
        xOutCapacity = maxUseful;
    } // 404-407去掉
    if (xOutCapacity < xInCapacity_) {
        xOutCapacity = xInCapacity_;
    } // 394-396  copyblock在计算时是否已经考虑过在对齐的情况下不超过 1/4 ub预算，如果考虑了就去掉
    xOutCapacity_ = std::max<int64_t>(xOutCapacity, NC_UB_ALIGN);
}

void RepeatInterleaveTilingKernelNc::ComputeCoreSplit() // 去掉
{
    // 列切: 行数不足以占满核时, 把每行再切成多个 tile; tile 边界必须是 alignUnitSize 的整数倍,
    // 且列切分走 LoopMode 部分行写回, 边界同时必须是 writeAlignElems(32B)的整数倍
    if (desiredColTileNum_ <= 1) { // 多余
        colTileNum_ = 1;
        colTileElemCount_ = rowElemCount_;
    } else {
        // dmaLevel=1 时 alignUnitSize 恒为 1, 对齐粒度退化为 writeAlignElems;
        // 其余场景写回门控已保证 alignUnitSize 是 writeAlignElems 的整数倍
        int64_t tileAlign = (alignUnitSize_ % writeAlignElems_ == 0) ? alignUnitSize_ : writeAlignElems_;
        colTileElemCount_ = CeilDivNc(CeilDivNc(rowElemCount_, desiredColTileNum_), tileAlign) * tileAlign;
        if (colTileElemCount_ > rowElemCount_) {
            colTileElemCount_ = rowElemCount_;
        }
        // 向上对齐后回算实际 tile 数; 最后一个 tile 由 rowElemCount 截断
        colTileNum_ = std::max<int64_t>(1, CeilDivNc(rowElemCount_, colTileElemCount_));
    }
    usedCoreNum_ = rowGroupNum_ * colTileNum_;
} //

ge::graphStatus RepeatInterleaveTilingKernelNc::DoOpTiling()
{
    // 形状归一(outer/K/inner 三段) -> 校验 -> 行组划分 -> 填充计划(对齐粒度/层数/块长)
    // -> 二维分核 -> UB 缓冲按需定容
    ComputeRowDims();
    auto ret = ValidateNcParams();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    } // 多余
    ComputeRowGroup();
    ComputeFillPlan();
    ComputeCoreSplit();
    ComputeBufferSizes();
    return ge::GRAPH_SUCCESS;
}

uint64_t RepeatInterleaveTilingKernelNc::GetTilingKey() const { return static_cast<uint64_t>(NC_TILING_KEY); }

void RepeatInterleaveTilingKernelNc::SaveTilingData()
{
    tilingData_.set_rowCount(rowCount_);
    tilingData_.set_rowElemCount(rowElemCount_);
    tilingData_.set_axisLen(axisLen_);
    tilingData_.set_axisStride(axisStride_);
    tilingData_.set_outerCount(outerCount_);
    tilingData_.set_outerDimNum(outerDimNum_);
    tilingData_.set_outerDimSize(outerDimSize_);
    tilingData_.set_outerDimStride(outerDimStride_);
    tilingData_.set_totalOutAxis(totalOutAxis_);
    tilingData_.set_tailDimNum(tailDimNum_);
    tilingData_.set_tailDimSize(tailDimSize_);
    tilingData_.set_tailDimStride(tailDimStride_);
    tilingData_.set_dmaLevel(dmaLevel_);
    tilingData_.set_alignUnitSize(alignUnitSize_);
    tilingData_.set_copyBlockSize(copyBlockSize_);
    tilingData_.set_xInCapacity(xInCapacity_);
    tilingData_.set_xOutCapacity(xOutCapacity_);
    tilingData_.set_repeatCapacity(repeatCapacity_);
    tilingData_.set_usedCoreNum(usedCoreNum_);
    tilingData_.set_rowsPerCore(rowsPerCore_);
    tilingData_.set_tailCoreRows(tailCoreRows_);
    tilingData_.set_colTileNum(colTileNum_);
    tilingData_.set_colTileElemCount(colTileElemCount_);
    tilingData_.set_repeatScalarValue(repeatScalarValue_);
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
    info << "nc: axis=" << axis_ << ", outerCount=" << outerCount_ << ", outerDimNum=" << outerDimNum_
         << ", axisLen=" << axisLen_ << ", axisStride=" << axisStride_ << ", rowCount=" << rowCount_
         << ", rowElemCount=" << rowElemCount_ << ", tailDimNum=" << tailDimNum_ << ", dmaLevel=" << dmaLevel_
         << ", alignUnitSize=" << alignUnitSize_ << ", copyBlockSize=" << copyBlockSize_
         << ", writeAlignElems=" << writeAlignElems_ << ", maxFillElems=" << maxFillElems_
         << ", xInCapacity=" << xInCapacity_ << ", xOutCapacity=" << xOutCapacity_
         << ", repeatCapacity=" << repeatCapacity_ << ", rowGroupNum=" << rowGroupNum_
         << ", desiredColTileNum=" << desiredColTileNum_ << ", usedCoreNum=" << usedCoreNum_
         << ", rowsPerCore=" << rowsPerCore_ << ", colTileNum=" << colTileNum_
         << ", colTileElemCount=" << colTileElemCount_ << ", repeatScalarValue=" << repeatScalarValue_
         << ", totalOutAxis=" << totalOutAxis_;
    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

// priority 越小优先级越高: NC(0) 先于 SIMT(1) 竞选非尾轴视图; 同 op 重复 priority 注册会被注册表拒绝,
// 且 priority 参与注册符号 token 拼接(static_register_symbol.h)不可为负, 故顺移 Repeat/Norm 腾出 1
REGISTER_TILING_TEMPLATE("RepeatInterleave", RepeatInterleaveTilingKernelNc, 0);
} // namespace optiling
