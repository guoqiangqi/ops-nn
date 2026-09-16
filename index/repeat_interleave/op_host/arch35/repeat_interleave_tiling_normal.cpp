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
 * \file repeat_interleave_tiling_normal.cpp
 * \brief
 */

#include "repeat_interleave_tiling_normal.h"

namespace optiling {
static constexpr int64_t DOUBLE = 2;
static constexpr int64_t ALIGN_COUNT = 32;
static constexpr int64_t MIN_CP_THRESHOLD = 128;
static constexpr int64_t MIN_SHAPE_THRESHOLD = 64;
static constexpr int64_t BATCH_TILING_REPEAT_SCALAR = 101;
static constexpr int64_t BATCH_TILING_REPEAT_TENSOR = 102;
static constexpr int64_t BATCH_TILING_SPLIT_REPEATS_SHAPE_INT32 = 201;
static constexpr int64_t BATCH_TILING_SPLIT_REPEATS_SHAPE_INT64 = 202;
static constexpr int64_t MIN_TOTAL_REPEATS_SUM = 1024;
static constexpr int64_t REDUCE_SUM_BUFFER = 32;
static constexpr int64_t INT32_MAX_LIM = 2147483647;
// ---- SIMT 非连续路径 ----
constexpr uint64_t SIMT_DCACHE_SIZE = 128UL * 1024UL; // SIMT占用UB作DCache
constexpr int64_t SCAN_CHUNK_MAX = 4096;
constexpr int64_t THREAD_NUM_MAX = 2048;
// 小M快速路径: prefix 冗余驻留 UB 的 M 上限(见方案一文档 §12)
constexpr int64_t SMALL_M_PREFIX_UB_MAX = 2048;
// warp 宽度(与 kernel 侧 SIMT_WARP_SIZE / 编译器内置 warpSize 一致)
constexpr int64_t SIMT_WARP_SIZE = 32;
// UB 中为参数区等预留的字节数(≥ kernel 参数区 32B/64B)
constexpr int64_t SIMT_UB_RESERVED = 256;

// 非连续视图判断嵌入公共流程 IsCapable 槽位: 命中则后续各阶段走 SIMT 分支, 未命中走原 Norm 逻辑
bool RepeatInterleaveTilingKernelNorm::IsCapable()
{
    isSimt_ = isView_ && rank_ >= 1 && rank_ <= REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM && !IsStrideContiguous();
    return true;
}

bool RepeatInterleaveTilingKernelNorm::IsStrideContiguous()
{
    // 与 gather_elements 的 IsContiguous 语义一致: 跳过 size 为 1 的维度后比较行主序 stride
    int64_t validStride = 1;
    for (int64_t i = rank_ - 1; i >= 0; i--) {
        if (inputShape_.GetDim(i) == 1) {
            continue;
        }
        if (validStride != xStrides_[i]) {
            return false;
        }
        validStride *= inputShape_.GetDim(i);
    }
    return true;
}

void RepeatInterleaveTilingKernelNorm::CalcSimtOutStrides()
{
    // 输出行主序 strides: 除 axis 维替换为 R 外, 其余与输入形状一致
    outStrides_[rank_ - 1] = 1;
    for (int64_t k = rank_ - 2; k >= 0; k--) {
        int64_t dim = (k == axis_) ? yShape_.GetDim(axis_) : inputShape_.GetDim(k + 1);
        outStrides_[k] = outStrides_[k + 1] * dim;
    }
}

void RepeatInterleaveTilingKernelNorm::CalcSimtMainCopyPartition()
{
    totalOutSize_ = 1;
    for (int64_t k = 0; k < rank_; k++) {
        totalOutSize_ *= yShape_.GetDim(k);
    }
    // 每核线程数固定 2048(即 LAUNCH_BOUND 上限): 寄存器预算由编译期 bound 分配,
    // 运行时降线程数换不来寄存器, 只会损失并行度
    threadNum_ = THREAD_NUM_MAX;
    if (totalOutSize_ <= 0) {
        // 空: 单核空跑, 保证 kernel SyncAll 语义
        usedCoreNum_ = 1;
        formerCoreOutNum_ = 0;
        tailCoreOutNum_ = 0;
        return;
    }
    formerCoreOutNum_ = CeilDiv(totalOutSize_, totalCoreNum_);
    usedCoreNum_ = CeilDiv(totalOutSize_, formerCoreOutNum_);
    tailCoreOutNum_ = totalOutSize_ - formerCoreOutNum_ * (usedCoreNum_ - 1);
}

void RepeatInterleaveTilingKernelNorm::CalcSimtScanPartition()
{
    int64_t repeatAxisSize = inputShape_.GetDim(axis_);
    scanChunkTotal_ = std::min(SCAN_CHUNK_MAX, repeatAxisSize);
    scanChunkRows_ = CeilDiv(repeatAxisSize, scanChunkTotal_);
    // repeats 为 0 维或单元素时按标量语义处理
    isRepeatScalar_ = (repeatShape_.GetDimNum() == 0 || repeatShape_.GetShapeSize() <= 1) ? 1 : 0;
}

void RepeatInterleaveTilingKernelNorm::CalcSimtSmallMPartition()
{
    // 小M快速路径门控: prefix 每核冗余驻留 UB(buf M+1 项 + groupSums W 项, 恒 uint32), 见方案一文档 §12;
    // kernel 按每线程 1 元素实现, 需保证 M ≤ threadNum, 与 UB 容量上限取 min
    int64_t simtUbSize = ubSize_ - static_cast<int64_t>(SIMT_DCACHE_SIZE);
    int64_t warpNum = (threadNum_ + SIMT_WARP_SIZE - 1) / SIMT_WARP_SIZE;
    int64_t ubNeed = (inputShape_.GetDim(axis_) + 1 + warpNum) * static_cast<int64_t>(sizeof(uint32_t));
    bool fitUb = (inputShape_.GetDim(axis_) <= std::min(SMALL_M_PREFIX_UB_MAX, threadNum_)) &&
                 (ubNeed + SIMT_UB_RESERVED <= simtUbSize);
    prefixInUb_ = fitUb ? 1 : 0;
    ubPrefixN_ = fitUb ? (inputShape_.GetDim(axis_) + 1) : 0;
}

ge::graphStatus RepeatInterleaveTilingKernelNorm::DoSimtOpTiling()
{
    // 边界校验(rank/R/M 门控, aclnn 层已滤, 此处为防御)
    OP_CHECK_IF(rank_ < 1 || rank_ > REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context_->GetNodeName(), "x", std::to_string(rank_).c_str(),
                                                         "simt path only supports rank in [1, 4]"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(yShape_.GetDim(axis_) > INT32_MAX_LIM,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "totalRepeatSum",
                                                      std::to_string(yShape_.GetDim(axis_)).c_str(),
                                                      "simt path requires repeat sum not greater than INT32_MAX"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(inputShape_.GetDim(axis_) > INT32_MAX_LIM,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "repeatAxisSize",
                                                      std::to_string(inputShape_.GetDim(axis_)).c_str(),
                                                      "simt path requires repeat axis size not greater than INT32_MAX"),
                return ge::GRAPH_FAILED);
    CalcSimtOutStrides();
    CalcSimtMainCopyPartition();
    // 主拷贝索引宽度: 输出元素总数与 x 视图跨度均 ≤ INT32_MAX 时用 32 位索引(key 301),
    // 否则 64 位(key 302, 仅 CopyMain 升宽); 扫描/展开路径的值域 ≤ R/M ≤ INT32_MAX 恒 32 位
    int64_t xSpan = 1;
    for (int64_t k = 0; k < rank_; k++) {
        xSpan += (inputShape_.GetDim(k) - 1) * xStrides_[k];
    }
    useInt64Idx_ = (totalOutSize_ > INT32_MAX_LIM) || (xSpan > INT32_MAX_LIM);
    CalcSimtScanPartition();
    CalcSimtSmallMPartition();
    return ge::GRAPH_SUCCESS;
}

void RepeatInterleaveTilingKernelNorm::SplitRepeatsShape()
{
    int64_t ratio = totalCoreNum_ / usedCoreNumBefore_;
    int64_t repeatsShape = repeatShape_.GetDim(0);
    normalRepeatsCount_ = CeilDiv(repeatsShape, ratio);
    repeatsSlice_ = CeilDiv(repeatsShape, normalRepeatsCount_);
    usedCoreNum_ = usedCoreNumBefore_ * repeatsSlice_;
    tailRepeatsCount_ = repeatsShape - normalRepeatsCount_ * (repeatsSlice_ - 1);
    isSplitShape_ = true;
    return;
}
void RepeatInterleaveTilingKernelNorm::SplitCP()
{
    int64_t ratio = totalCoreNum_ / usedCoreNum_;
    int64_t cpAxis = 2;
    int64_t cpDim = mergedDim_[cpAxis];
    int64_t cpMin = MIN_CP_THRESHOLD / ge::GetSizeByDataType(inputDtype_);
    normalCP_ = std::max(CeilDiv(cpDim, ratio), cpMin);
    cpSlice_ = CeilDiv(cpDim, normalCP_);
    usedCoreNum_ = usedCoreNum_ * cpSlice_;
    tailCP_ = cpDim - normalCP_ * (cpSlice_ - 1);
    isSplitCP_ = 1;
    return;
}
void RepeatInterleaveTilingKernelNorm::GetUbFactor()
{
    int64_t batchNum = mergedDim_[0];
    eachCoreBatchCount_ = CeilDiv(batchNum, totalCoreNum_);
    usedCoreNum_ = CeilDiv(batchNum, eachCoreBatchCount_);
    usedCoreNumBefore_ = usedCoreNum_;
    tailCoreBatchCount_ = batchNum - eachCoreBatchCount_ * (usedCoreNum_ - 1);
    totalRepeatSum_ = yShape_.GetDim(axis_);
    // 核数不满一半，继续切分CP轴
    int64_t cpAxis = 2;
    if ((usedCoreNum_ < totalCoreNum_ / DOUBLE) &&
        (mergedDim_[cpAxis] * ge::GetSizeByDataType(inputDtype_) > MIN_CP_THRESHOLD)) {
        SplitCP();
    }
    // CP轴切分后，核数还是不满，则切分repeats shape
    if ((usedCoreNum_ < totalCoreNum_ / DOUBLE) &&
        (repeatShape_.GetDim(0) > MIN_SHAPE_THRESHOLD || (mergedDim_[cpAxis] == 1 && repeatShape_.GetDim(0) != 1)) &&
        (totalRepeatSum_ > MIN_TOTAL_REPEATS_SUM)) {
        SplitRepeatsShape();
    }

    if (repeatShape_.GetDimNum() == 0 || repeatShape_.GetDim(0) == 1) {
        repeatsCount_ = yShape_.GetDim(axis_) / inputShape_.GetDim(axis_);
    }
    averageRepeatTime_ = yShape_.GetDim(axis_) / inputShape_.GetDim(axis_);
    int64_t ubFactor = 0;
    ge::DataType computeDtype;
    if (isUseInt64_ == 0) {
        computeDtype = ge::DataType::DT_INT32;
    } else if (isUseInt64_ == 1) {
        computeDtype = ge::DataType::DT_INT64;
    }
    if (isSplitShape_) {
        ubSize_ -= (totalCoreNum_ * ALIGN_COUNT * DOUBLE);
        ubFactor = (ubSize_ - REDUCE_SUM_BUFFER * ge::GetSizeByDataType(computeDtype)) /
                   (ge::GetSizeByDataType(inputDtype_) * DOUBLE + ge::GetSizeByDataType(repeatDtype_));
    } else {
        ubFactor = ubSize_ / DOUBLE /
                   (ge::GetSizeByDataType(inputDtype_) * DOUBLE + ge::GetSizeByDataType(repeatDtype_));
    }
    ubFactor_ = ubFactor / ALIGN_COUNT * ALIGN_COUNT;
    return;
}

void RepeatInterleaveTilingKernelNorm::UseInt64()
{
    uint64_t yShapeNum = 1;
    for (int i = 0; i < yShape_.GetDimNum(); i++) {
        yShapeNum *= yShape_.GetDim(i);
    }

    if (repeatDtype_ == ge::DataType::DT_INT64 || yShapeNum > INT32_MAX_LIM) {
        isUseInt64_ = 1;
    }
    return;
}
ge::graphStatus RepeatInterleaveTilingKernelNorm::DoOpTiling()
{
    if (isSimt_) {
        return DoSimtOpTiling();
    }
    MergDim();
    UseInt64();
    GetUbFactor();
    return ge::GRAPH_SUCCESS;
}

uint64_t RepeatInterleaveTilingKernelNorm::GetTilingKey() const
{
    if (isSimt_) {
        return static_cast<uint64_t>(useInt64Idx_ ? REPEAT_INTERLEAVE_SIMT_TILING_KEY_INT64 :
                                                    REPEAT_INTERLEAVE_SIMT_TILING_KEY);
    }
    if (isSplitShape_ && isUseInt64_ == 0) {
        return BATCH_TILING_SPLIT_REPEATS_SHAPE_INT32;
    } else if (isSplitShape_) {
        return BATCH_TILING_SPLIT_REPEATS_SHAPE_INT64;
    }
    if (repeatsCount_ > -1) {
        return BATCH_TILING_REPEAT_SCALAR;
    }
    return BATCH_TILING_REPEAT_TENSOR;
}

ge::graphStatus RepeatInterleaveTilingKernelNorm::GetWorkspaceSize()
{
    // 系统区(16MB) + 每核 cacheline, SIMT 路径追加用户区(rowMap/partials/prefix)
    ge::graphStatus ret = RepeatInterleaveBaseTiling::GetWorkspaceSize();
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context_->GetNodeName(), "Get workspace size failed."), return ret);
    if (!isSimt_) {
        return ge::GRAPH_SUCCESS;
    }
    int64_t rowMapSize = AlignUp(yShape_.GetDim(axis_) * static_cast<int64_t>(sizeof(int32_t)), ALIGN_COUNT);
    int64_t userSize = 0;
    if (prefixInUb_ != 0) {
        // 小M快速路径: prefix 每核驻留 UB, GM 用户区仅 rowMap
        rowMapOffset_ = 0;
        userSize = rowMapSize;
    } else {
        // 大M路径: [partials: G*4B] [prefix: (M+1)*4B] [rowMap: R*4B], 均 32B 对齐
        // (prefix/partials 值域 ≤ R ≤ INT32_MAX, 恒 uint32)
        int64_t partialsSize = AlignUp(scanChunkTotal_ * static_cast<int64_t>(sizeof(uint32_t)), ALIGN_COUNT);
        int64_t prefixSize = AlignUp((inputShape_.GetDim(axis_) + 1) * static_cast<int64_t>(sizeof(uint32_t)),
                                     ALIGN_COUNT);
        partialsOffset_ = 0;
        prefixOffset_ = partialsSize;
        rowMapOffset_ = partialsSize + prefixSize;
        userSize = partialsSize + prefixSize + rowMapSize;
    }
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    currentWorkspace[0] += static_cast<uint64_t>(userSize);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RepeatInterleaveTilingKernelNorm::PostTiling()
{
    if (isSimt_) {
        context_->SetBlockDim(static_cast<uint32_t>(usedCoreNum_));
        context_->SetLocalMemorySize(static_cast<uint64_t>(ubSize_ - static_cast<int64_t>(SIMT_DCACHE_SIZE)));
        RepeatInterleaveTilingKernelDataSimt tilingDataSimt;
        OP_CHECK_IF(tilingDataSimt.GetDataSize() > context_->GetRawTilingData()->GetCapacity(),
                    OP_LOGE(context_->GetNodeName(), "Tiling data capacity not enough."), return ge::GRAPH_FAILED);
        tilingDataSimt.set_usedCoreNum(usedCoreNum_);
        tilingDataSimt.set_formerCoreOutNum(formerCoreOutNum_);
        tilingDataSimt.set_tailCoreOutNum(tailCoreOutNum_);
        tilingDataSimt.set_threadNum(threadNum_);
        tilingDataSimt.set_rank(rank_);
        tilingDataSimt.set_axis(axis_);
        tilingDataSimt.set_repeatAxisSize(inputShape_.GetDim(axis_));
        tilingDataSimt.set_totalRepeatSum(yShape_.GetDim(axis_));
        tilingDataSimt.set_totalOutSize(totalOutSize_);
        tilingDataSimt.set_isRepeatScalar(isRepeatScalar_);
        tilingDataSimt.set_scanChunkTotal(scanChunkTotal_);
        tilingDataSimt.set_scanChunkRows(scanChunkRows_);
        tilingDataSimt.set_prefixInUb(prefixInUb_);
        tilingDataSimt.set_ubPrefixN(ubPrefixN_);
        tilingDataSimt.set_prefixOffset(prefixOffset_);
        tilingDataSimt.set_rowMapOffset(rowMapOffset_);
        tilingDataSimt.set_partialsOffset(partialsOffset_);
        tilingDataSimt.set_outStrides(outStrides_);
        tilingDataSimt.set_xStrides(xStrides_);
        tilingDataSimt.SaveToBuffer(context_->GetRawTilingData()->GetData(),
                                    context_->GetRawTilingData()->GetCapacity());
        context_->GetRawTilingData()->SetDataSize(tilingDataSimt.GetDataSize());
        return ge::GRAPH_SUCCESS;
    }
    context_->SetBlockDim(usedCoreNum_);
    context_->SetScheduleMode(1);
    context_->SetLocalMemorySize(ubSize_);
    if (isSplitShape_) {
        kernelTilingDataSmall_.set_totalCoreNum(totalCoreNum_);
        kernelTilingDataSmall_.set_usedCoreNum(usedCoreNum_);
        kernelTilingDataSmall_.set_eachCoreBatchCount(eachCoreBatchCount_);
        kernelTilingDataSmall_.set_tailCoreBatchCount(tailCoreBatchCount_);
        kernelTilingDataSmall_.set_normalRepeatsCount(normalRepeatsCount_);
        kernelTilingDataSmall_.set_tailRepeatsCount(tailRepeatsCount_);
        kernelTilingDataSmall_.set_repeatsSlice(repeatsSlice_);
        kernelTilingDataSmall_.set_ubFactor(ubFactor_);
        kernelTilingDataSmall_.set_totalRepeatSum(totalRepeatSum_);
        kernelTilingDataSmall_.set_averageRepeatTime(averageRepeatTime_);
        kernelTilingDataSmall_.set_mergedDims(mergedDim_);
        kernelTilingDataSmall_.SaveToBuffer(context_->GetRawTilingData()->GetData(),
                                            context_->GetRawTilingData()->GetCapacity());
        context_->GetRawTilingData()->SetDataSize(kernelTilingDataSmall_.GetDataSize());
        return ge::GRAPH_SUCCESS;
    }
    kernelTilingData_.set_totalCoreNum(totalCoreNum_);
    kernelTilingData_.set_usedCoreNum(usedCoreNum_);
    kernelTilingData_.set_eachCoreBatchCount(eachCoreBatchCount_);
    kernelTilingData_.set_tailCoreBatchCount(tailCoreBatchCount_);
    kernelTilingData_.set_isSplitCP(isSplitCP_);
    kernelTilingData_.set_normalCP(normalCP_);
    kernelTilingData_.set_tailCP(tailCP_);
    kernelTilingData_.set_cpSlice(cpSlice_);
    kernelTilingData_.set_ubFactor(ubFactor_);
    kernelTilingData_.set_repeatsCount(repeatsCount_);
    kernelTilingData_.set_totalRepeatSum(totalRepeatSum_);
    kernelTilingData_.set_mergedDims(mergedDim_);

    kernelTilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(),
                                   context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(kernelTilingData_.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

void RepeatInterleaveTilingKernelNorm::DumpTilingInfo()
{
    if (isSimt_) {
        std::ostringstream simtInfo;
        simtInfo << "simt tiling: usedCoreNum: " << usedCoreNum_;
        simtInfo << ", formerCoreOutNum: " << formerCoreOutNum_;
        simtInfo << ", tailCoreOutNum: " << tailCoreOutNum_;
        simtInfo << ", threadNum: " << threadNum_;
        simtInfo << ", rank: " << rank_;
        simtInfo << ", axis: " << axis_;
        simtInfo << ", repeatAxisSize: " << inputShape_.GetDim(axis_);
        simtInfo << ", totalRepeatSum: " << yShape_.GetDim(axis_);
        simtInfo << ", totalOutSize: " << totalOutSize_;
        simtInfo << ", isRepeatScalar: " << isRepeatScalar_;
        simtInfo << ", scanChunkTotal: " << scanChunkTotal_;
        simtInfo << ", scanChunkRows: " << scanChunkRows_;
        simtInfo << ", prefixInUb: " << prefixInUb_;
        simtInfo << ", ubPrefixN: " << ubPrefixN_;
        simtInfo << ", prefixOffset: " << prefixOffset_;
        simtInfo << ", rowMapOffset: " << rowMapOffset_;
        simtInfo << ", partialsOffset: " << partialsOffset_;
        simtInfo << ", indexWidth: " << (useInt64Idx_ ? 64 : 32);
        simtInfo << ", tilingKey: " << GetTilingKey();
        OP_LOGI(context_->GetNodeName(), "%s", simtInfo.str().c_str());
        return;
    }
    std::ostringstream info;
    info << "totalCoreNum: " << totalCoreNum_;
    info << ", usedCoreNum: " << usedCoreNum_;
    info << ", eachCoreBatchCount: " << eachCoreBatchCount_;
    info << ", tailCoreBatchCount: " << tailCoreBatchCount_;
    info << ", isSplitCP: " << isSplitCP_;
    info << ", normalCP: " << normalCP_;
    info << ", tailCP: " << tailCP_;
    info << ", cpSlice: " << cpSlice_;
    info << ", ubFactor: " << ubFactor_;
    info << ", repeatsCount: " << repeatsCount_;
    info << ", totalRepeatSum: " << totalRepeatSum_;
    info << ", isSplitShape: " << isSplitShape_;
    info << ", normalRepeatsCount: " << normalRepeatsCount_;
    info << ", tailRepeatsCount: " << tailRepeatsCount_;
    info << ", repeatsSlice: " << repeatsSlice_;
    info << ", tilingKey: " << GetTilingKey();
    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
    return;
}
} // namespace optiling
