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
#include "op_host/tiling_util.h"

namespace optiling {
static constexpr int64_t UB_ALIGN = 32;
static constexpr int64_t CACHELINE_SIZE = 128;
// UB 预留: TPipe/对齐余量, 不参与三块缓冲的分配
static constexpr int64_t UB_RESERVED_BYTES = 2 * 1024;
// repeats 分块加载的字节上限: 太小会频繁 MTE2->S 同步, 太大会挤占 xOut
static constexpr int64_t REPEAT_CHUNK_BYTES = 16 * 1024;
// 列块元素数下限(约 512B): 切得太碎时单次 DMA 太小, 反而变慢
static constexpr int64_t MIN_TILE_BYTES = 512;
// 行跨度过小时不切列(多开核没有收益): 行内元素最大跨度达到该值才考虑切列
static constexpr int64_t MIN_ROW_SPAN_BYTES = 128 * 1024;
// NDDMA src stride 位域上限(元素单位)
static constexpr int64_t STRIDE_LIMIT = (1LL << 40);
// LoopMode 部分行写回要求 blockLen/目的地址/步长按 32B 对齐(MTE 非原子搬运)
static constexpr int64_t MTE_ALIGN_BYTES = 32;

bool RepeatInterleaveTilingKernelNc::IsCapable()
{
    // 架构门控: 仅 RegBase 架构(950/350/960dt/960pr/5162a)存在 NDDMA/SIMT kernel
    if (!Ops::NN::OpTiling::IsRegbaseSocVersion(context_)) {
        return false;
    }
    // 非视图/stride 元数据缺失的输入由基类解析为 isView_=false, 让出落存量模板
    if (!isView_) {
        return false;
    }
    // rank 上限 + repeat 轴合法(防下方 xStrides_[axis_] 越界)
    if (rank_ < 1 || rank_ > NC_DIM_NUM) {
        return false;
    }
    // NDDMA stride 上限([0, 2^40), 负/零(剔除broadcast) stride 一并拒绝, 后者同时防判据除零)
    // + slice/stride-slice 家族判据: 剔除 size==1 维(stride 无意义)后相邻维
    //   stride[i] >= shape[i+1]*stride[i+1] 且整除, 即行主序可切片;
    //   天然排除 transpose(非降序)与重叠 as_strided(间隔不足)
    int64_t prevStride = 0;
    bool hasPrev = false;
    for (int64_t i = 0; i < rank_; ++i) {
        if (xStrides_[i] <= 0 || xStrides_[i] >= STRIDE_LIMIT) {
            return false;
        }
        if (inputShape_.GetDim(i) == 1) {
            continue;
        }
        if (hasPrev && (prevStride < inputShape_.GetDim(i) * xStrides_[i] || prevStride % xStrides_[i] != 0)) {
            return false;
        }
        prevStride = xStrides_[i];
        hasPrev = true;
    }
    // repeat 轴右侧无 size>1 的 inner 维(尾轴, 或右侧全为 size=1 维): 每行退化为单元素,
    // NDDMA 整段搬运优势失效(退化逐条单元素 DMA), 让出 SIMT 模板(逐元素映射, 全量并行更优)
    bool hasValidInner = false;
    for (int64_t i = axis_ + 1; i < rank_; ++i) {
        if (inputShape_.GetDim(i) > 1) {
            hasValidInner = true;
            break;
        }
    }
    if (!hasValidInner) {
        return false;
    }
    return true;
}

void RepeatInterleaveTilingKernelNc::ComputeRowDims()
{
    // 以 repeat 轴切分视图(基类解析的 inputShape_/xStrides_, 与 SIMT 同源):
    // 轴左侧为 outer, 轴右侧为 inner(tail). size==1 的维不参与寻址, 只保留 size>1 的维(顺序保持外 -> 内).
    outerCount_ = 1;
    outerDimNum_ = 0;
    for (int64_t i = 0; i < axis_; ++i) {
        outerCount_ *= inputShape_.GetDim(i);
        if (inputShape_.GetDim(i) > 1) {
            outerDimSize_[outerDimNum_] = inputShape_.GetDim(i);
            outerDimStride_[outerDimNum_] = xStrides_[i];
            outerDimNum_++;
        }
    }
    axisLen_ = inputShape_.GetDim(axis_);
    axisStride_ = xStrides_[axis_];
    rowElemCount_ = 1;
    tailDimNum_ = 0;
    for (int64_t i = axis_ + 1; i < rank_; ++i) {
        rowElemCount_ *= inputShape_.GetDim(i);
        if (inputShape_.GetDim(i) > 1) {
            tailDimSize_[tailDimNum_] = inputShape_.GetDim(i);
            tailDimStride_[tailDimNum_] = xStrides_[i];
            tailDimNum_++;
        }
    }
    rowCount_ = outerCount_ * axisLen_;
    // 输出 repeat 轴长度(sum repeats, 从 y 反推), kernel 写回游标依赖;
    // scalar repeats(0 维/[1]) 的标量值同样可由输出轴长度反推, 免 kernel 读 repeats
    totalOutAxis_ = yShape_.GetDim(axis_);
    repeatScalarValue_ = -1;
    if (repeatShape_.GetDimNum() == 0 || repeatShape_.GetDim(0) == 1) {
        repeatScalarValue_ = totalOutAxis_ / axisLen_;
    }
}

void RepeatInterleaveTilingKernelNc::ComputeRowGroup()
{
    // 行切: 每个核负责 rowsPerCore 个连续行; 回算后 rowGroupNum 可能小于 D
    rowGroupNum_ = std::min(rowCount_, totalCoreNum_);
    rowsPerCore_ = Ops::Base::CeilDiv(rowCount_, rowGroupNum_);
    rowGroupNum_ = Ops::Base::CeilDiv(rowCount_, rowsPerCore_);
    tailCoreRows_ = rowCount_ - rowsPerCore_ * (rowGroupNum_ - 1);
}

bool RepeatInterleaveTilingKernelNc::RowIsWideEnoughToSplit() const
{
    // 行内元素在 GM 上的最大跨度; 跨度太小说明是稠密小算子, 多开核没有收益
    int64_t rowSpanElements = 1;
    for (int64_t i = 0; i < tailDimNum_; ++i) {
        rowSpanElements += (tailDimSize_[i] - 1) * tailDimStride_[i];
    }
    return rowSpanElements * elemBytes_ >= MIN_ROW_SPAN_BYTES;
}

// UB 空间分配: repeats 给固定预算, 其余均分给 xIn/xOut 双缓冲(共 4 份),
// 返回单次填充上限 maxUbElems(UB 一次往进搬最多搬多少个元素, 32B 对齐)
int64_t RepeatInterleaveTilingKernelNc::GetMaxInputElement()
{
    // repeats 缓冲按需分配: 标量只需一个最小块; tensor 按固定字节预算分块
    if (repeatScalarValue_ > -1) {
        repeatCapacity_ = UB_ALIGN;
    } else {
        int64_t repeatChunkElems = REPEAT_CHUNK_BYTES / repeatElemBytes_;
        repeatCapacity_ = std::min(axisLen_, repeatChunkElems);
        repeatCapacity_ = Ops::Base::CeilDiv(repeatCapacity_, UB_ALIGN) * UB_ALIGN;
    }
    int64_t repeatBytes = repeatCapacity_ * repeatElemBytes_;
    return (ubSize_ - UB_RESERVED_BYTES - repeatBytes) / (4 * elemBytes_) / UB_ALIGN * UB_ALIGN;
}

// NDDMA 填充描述符规划: 对齐粒度 alignUnitSize_ / 层数 dmaLevel_ / 单次填充块长 copyBlockSize_
void RepeatInterleaveTilingKernelNc::ComputeNddmaPlan(int64_t targetTileSize)
{
    maxUbElems_ = GetMaxInputElement();
    // 后缀块: suffixProd[i] = 第 i 维及其内层所有尾轴的元素数(该维走一步在行内跨越的元素数)
    int64_t suffixProd[NC_TAIL_DIM_NUM] = {0, 0, 0};
    suffixProd[tailDimNum_ - 1] = tailDimSize_[tailDimNum_ - 1];
    for (int64_t i = tailDimNum_ - 2; i >= 0; --i) {
        suffixProd[i] = suffixProd[i + 1] * tailDimSize_[i];
    }

    // 对齐粒度同时受 UB 和目标列块约束: 不能比目标列块还大, 否则 tile 无法对齐
    int64_t alignCap = std::min(maxUbElems_, targetTileSize);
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
    copyBlockSize_ = (maxUbElems_ / alignUnitSize_) * alignUnitSize_;
    if (copyBlockSize_ > rowElemCount_) {
        copyBlockSize_ = rowElemCount_;
    }
}

// 粗切列块数: 按可用核数决定"希望把每行切成几块"(行数不足以占满核时切行内块凑核),
// 行内 GM 跨度过小(RowIsWideEnoughToSplit)则不切; 返回粗切目标列块大小(对齐粒度上限)
int64_t RepeatInterleaveTilingKernelNc::ComputeDesiredColTile()
{
    int64_t minTileElems = MIN_TILE_BYTES / elemBytes_;
    int64_t maxColTileNum = std::max<int64_t>(1, rowElemCount_ / minTileElems);
    int64_t availableCoreNum = std::max<int64_t>(1, totalCoreNum_ / rowGroupNum_);
    desiredColTileNum_ = std::min(availableCoreNum, maxColTileNum);
    if (!RowIsWideEnoughToSplit()) {
        desiredColTileNum_ = 1;
    }
    // 对齐粒度不能比目标列块还大, 否则 tile 无法对齐
    return Ops::Base::CeilDiv(rowElemCount_, desiredColTileNum_);
}

// 写回对齐门控: 列切分后单次填充小于整行, 写回走 LoopMode 部分行路径, blockLen/目的地址/步长
// 必须 32B 对齐(整行走单块 DataCopyPad 无步进, 不受此约束); 边界由 rowElemCount(行)/
// colTileElemCount(tile)/段边界决定, 任一无法对齐时放弃列切分, 退化为整行写。
// kernel 的 LoopMode 写回(repeat_interleave_nc.h WriteOut)依赖本门控保证对齐, 修改时必须同步核对
void RepeatInterleaveTilingKernelNc::UpdateColTileByWriteAlign()
{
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
    }
}

// 列 tile 落定: 每行切成 desiredColTileNum_ 块; tile 边界必须同时是 alignUnitSize(NDDMA 块边界)
// 与 writeAlignElems(LoopMode 32B 写回对齐)的整数倍, 即二者最小公倍数;
// 向上对齐后回算实际块数与二维核数, 最后一个块由 rowElemCount 截断
void RepeatInterleaveTilingKernelNc::FinalizeColTile(int64_t targetTileSize)
{
    // writeAlignElems 恒为 2 的幂(32B/元素宽度), 逐次翻倍至整除即得 lcm(alignUnitSize, writeAlignElems)
    int64_t tileAlign = alignUnitSize_;
    while (tileAlign % writeAlignElems_ != 0) {
        tileAlign *= 2;
    }
    colTileElemCount_ = Ops::Base::CeilDiv(targetTileSize, tileAlign) * tileAlign;
    if (colTileElemCount_ > rowElemCount_) {
        colTileElemCount_ = rowElemCount_;
    }
    colTileNum_ = Ops::Base::CeilDiv(rowElemCount_, colTileElemCount_);
    usedCoreNum_ = rowGroupNum_ * colTileNum_;
}

void RepeatInterleaveTilingKernelNc::ComputeFillPlan()
{
    // 1) 粗切: 按可用核数决定期望列块数, 反推目标列块大小
    int64_t targetTileSize = ComputeDesiredColTile();
    // 2) NDDMA 描述符: UB 预算(内部 GetMaxInputElement) + 对齐粒度/层数/块长
    ComputeNddmaPlan(targetTileSize);
    // 写回对齐粒度: 32B 折算成元素数
    writeAlignElems_ = std::max<int64_t>(1, MTE_ALIGN_BYTES / elemBytes_);
    // 3) 写回对齐门控: LoopMode 32B 对齐不满足则放弃列切分(退整行写)
    UpdateColTileByWriteAlign();
    // 4) 列 tile 落定: 块长按 tileAlign 向上对齐 + 块数 + 二维核数(门控可能已收缩期望块数)
    FinalizeColTile(Ops::Base::CeilDiv(rowElemCount_, desiredColTileNum_));
}

void RepeatInterleaveTilingKernelNc::ComputeBufferSizes()
{
    // xIn 按实际填充长度定容(32B 对齐, 不超单次填充上限)
    xInCapacity_ = std::min(Ops::Base::CeilDiv(copyBlockSize_, UB_ALIGN) * UB_ALIGN, maxUbElems_);

    // xOut 拿剩余空间折成双缓冲元素数(xIn/xOut 双缓冲, GetMaxInputElement 已按 4 份预算保证 xOut >= xIn)
    xOutCapacity_ = ((ubSize_ - UB_RESERVED_BYTES) - 2 * xInCapacity_ * elemBytes_ -
                     repeatCapacity_ * repeatElemBytes_) /
                    (2 * elemBytes_);
}

ge::graphStatus RepeatInterleaveTilingKernelNc::DoOpTiling()
{
    // 元素宽度(供各计算函数使用)
    elemBytes_ = static_cast<int64_t>(ge::GetSizeByDataType(inputDtype_));
    repeatElemBytes_ = static_cast<int64_t>(ge::GetSizeByDataType(repeatDtype_));
    // 形状归一(outer/K/inner 三段) -> 行组划分 -> 前缀和相位预算(apt 侧 CumSumExclusive 消费)
    // -> 填充计划(NDDMA 描述符/列 tile 落定) -> UB 缓冲定容; 校验已前置到 IsCapable/基类 CheckShape·CheckDtype
    ComputeRowDims();
    ComputeRowGroup();
    if (repeatScalarValue_ == -1) {
        CumSumTiling(); // tensor repeats: 前缀和相位字段(cumSum*) + cast 预算
    }
    ComputeFillPlan();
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
    // 前缀和相位字段(仅 tensor repeats 有效; mergedDims[1] = repeat 轴长, coreSum 的 workspace 元素偏移)
    tilingData_.set_cumSumCoreNum(cumSumCoreNum_);
    tilingData_.set_cumSumNormalCoreRepeatsCount(cumSumNormalCoreRepeatsCount_);
    tilingData_.set_cumSumNormalCoreLoops(cumSumNormalCoreLoops_);
    tilingData_.set_cumSumTailCoreLoops(cumSumTailCoreLoops_);
    tilingData_.set_cumSumNormalUbFactors(cumSumNormalUbFactors_);
    tilingData_.set_cumSumNormalCoreTailUbFactors(cumSumNormalCoreTailUbFactors_);
    tilingData_.set_cumSumTailCoreTailUbFactors(cumSumTailCoreTailUbFactors_);
    int64_t mergedDims[REPEAT_INTERLEAVE_MERGED_DIM_LENGTH] = {0, axisLen_, 0};
    tilingData_.set_mergedDims(mergedDims);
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
    if (repeatScalarValue_ == -1) {
        // tensor repeats: 用户区为前缀和相位产物 [prefix: axisLen×8B][coreSum: cumSumCoreNum×8B],
        // 裸拼接无 32B 对齐(CumSumExclusive 标量访存, 与 SIMT GM 档口径一致)
        sysWorkspace += static_cast<size_t>(totalRepeatSum_ + cumSumCoreNum_) * sizeof(int64_t);
    } else {
        // scalar repeats: 无前缀和相位, 仅预留用户空间保证 Kernel 侧 GetUserWorkspace 非空
        sysWorkspace += static_cast<size_t>(totalCoreNum_) * CACHELINE_SIZE;
    }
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
         << ", writeAlignElems=" << writeAlignElems_ << ", maxUbElems=" << maxUbElems_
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
// priority 越小优先级越高: NC(0) 先于 SIMT(1) 竞选; 同 op 重复 priority 注册会被注册表拒绝
REGISTER_TILING_TEMPLATE("RepeatInterleave", RepeatInterleaveTilingKernelNc, 0);
} // namespace optiling
