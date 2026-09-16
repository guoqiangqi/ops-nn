/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file repeat_interleave_tiling_simt.cpp
 * \brief RepeatInterleave SIMT(非连续输入) tiling: 实现
 */

#include "repeat_interleave_tiling_simt.h"
#include "repeat_interleave_tiling_arch35.h"
#include "log/log.h"

namespace optiling {
namespace {
constexpr uint32_t INDEX_X_INPUT = 0;
constexpr uint32_t INDEX_REPEATS_INPUT = 1;
constexpr uint32_t OUTPUT_Y_INDEX = 0;
constexpr uint32_t AXIS_DEFAULT_VALUE = 1000;
constexpr uint32_t CACHELINE_SIZE = 128;
constexpr uint64_t SYS_WORKSPACE_SIZE = 16UL * 1024UL * 1024UL;
constexpr uint64_t SIMT_DCACHE_SIZE = 128UL * 1024UL;
constexpr int64_t SCAN_CHUNK_MAX = 4096;
constexpr int64_t INT32_MAX_BOUND = 2147483647;
constexpr int64_t ALIGN_32 = 32;
constexpr int64_t THREAD_NUM_MAX = 2048;
// 小M快速路径: prefix 冗余驻留 UB 的 M 上限(见方案一文档 §12)
constexpr int64_t SMALL_M_PREFIX_UB_MAX = 2048;
// warp 宽度(与 kernel 侧 SIMT_WARP_SIZE / 编译器内置 warpSize 一致)
constexpr int64_t SIMT_WARP_SIZE = 32;
// UB 中为参数区等预留的字节数(≥ kernel SIMT_PARAM_BUF_SIZE=128)
constexpr int64_t SIMT_UB_RESERVED = 256;

inline int64_t CeilDivInt64(int64_t a, int64_t b)
{
    if (b == 0) {
        return 0;
    }
    return (a + b - 1) / b;
}

inline int64_t AlignUpInt64(int64_t a, int64_t align) { return CeilDivInt64(a, align) * align; }
} // namespace

bool RepeatInterleaveTilingKernelSimt::IsStrideContiguous()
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

ge::graphStatus RepeatInterleaveTilingKernelSimt::GetPlatformInfo()
{
    auto compileInfo = reinterpret_cast<const RepeatInterleaveCompileInfo*>(context_->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context_, compileInfo);
    totalCoreNum_ = compileInfo->coreNumAscendc;
    ubSize_ = compileInfo->ubSizeAscendc - static_cast<int64_t>(SIMT_DCACHE_SIZE); // SIMT占用UB作DCache
    OP_CHECK_IF(
        totalCoreNum_ <= 0 || ubSize_ <= 0,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "coreNum/ubSize",
                                              (std::to_string(totalCoreNum_) + "/" + std::to_string(ubSize_)).c_str(),
                                              "coreNum and ubSize must be positive"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RepeatInterleaveTilingKernelSimt::GetShapeAttrsInfo()
{
    auto xShapePtr = context_->GetRequiredInputShape(INDEX_X_INPUT);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xShapePtr);

    auto repeatShapePtr = context_->GetRequiredInputShape(INDEX_REPEATS_INPUT);
    OP_CHECK_NULL_WITH_CONTEXT(context_, repeatShapePtr);
    repeatShape_ = repeatShapePtr->GetStorageShape(); // repeats 在 aclnn 层已保证连续

    auto yShapePtr = context_->GetOutputShape(OUTPUT_Y_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, yShapePtr);
    yShape_ = yShapePtr->GetStorageShape(); // 输出恒连续

    // 非连续检测: 仅当输入为视图且携带 stride 信息时按视图形状与 stride 处理
    isView_ = context_->InputIsView(INDEX_X_INPUT);
    auto xStridePtr = context_->GetInputStride(INDEX_X_INPUT);
    bool hasStride = isView_ && xStridePtr != nullptr && xStridePtr->GetDimNum() != 0;
    if (hasStride) {
        inputShape_ = xShapePtr->GetShape(); // 视图形状
        rank_ = static_cast<int64_t>(inputShape_.GetDimNum());
        for (int64_t i = 0; i < rank_ && i < REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM; i++) {
            xStrides_[i] = xStridePtr->GetStride(static_cast<size_t>(i));
        }
    } else {
        isView_ = false;
        inputShape_ = xShapePtr->GetStorageShape();
        rank_ = static_cast<int64_t>(inputShape_.GetDimNum());
        int64_t stride = 1;
        for (int64_t i = rank_ - 1; i >= 0; i--) {
            xStrides_[i] = stride;
            stride *= inputShape_.GetDim(i);
        }
    }

    auto* attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    auto* attrAxis = attrs->GetAttrPointer<int64_t>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrAxis);
    axis_ = *attrAxis;
    axis_ = axis_ < 0 ? axis_ + inputShape_.GetDimNum() : axis_;
    if (axis_ == AXIS_DEFAULT_VALUE) {
        axis_ = inputShape_.GetDimNum() - 1;
        isDefaultAxis_ = true;
    }

    auto inputXPtr = context_->GetRequiredInputDesc(INDEX_X_INPUT);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputXPtr);
    inputDtype_ = inputXPtr->GetDataType();
    auto repeatsPtr = context_->GetRequiredInputDesc(INDEX_REPEATS_INPUT);
    OP_CHECK_NULL_WITH_CONTEXT(context_, repeatsPtr);
    repeatDtype_ = repeatsPtr->GetDataType();

    ge::graphStatus ret = CheckShape();
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context_->GetNodeName(), "Check shape failed."), return ret);
    ret = CheckDtype();
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context_->GetNodeName(), "Check dtype failed."), return ret);
    return ge::GRAPH_SUCCESS;
}

bool RepeatInterleaveTilingKernelSimt::IsCapable()
{
    if (!isView_) {
        return false; // 非视图(连续)输入交由原有 VF 路径
    }
    if (!IsStrideContiguous()) {
        return true; // 确实非连续的视图
    }
    return false; // 仅带偏移的连续视图, 老路径可直接处理
}

void RepeatInterleaveTilingKernelSimt::CalcOutStrides()
{
    // 输出行主序 strides: 除 axis 维替换为 R 外, 其余与输入形状一致
    outStrides_[rank_ - 1] = 1;
    for (int64_t k = rank_ - 2; k >= 0; k--) {
        int64_t dim = (k == axis_) ? yShape_.GetDim(axis_) : inputShape_.GetDim(k + 1);
        outStrides_[k] = outStrides_[k + 1] * dim;
    }
}

void RepeatInterleaveTilingKernelSimt::CalcMainCopyPartition()
{
    totalOutSize_ = 1;
    for (int64_t k = 0; k < rank_; k++) {
        totalOutSize_ *= yShape_.GetDim(k);
    }
    // 每核线程数固定 2048(即 LAUNCH_BOUND 上限): kernel 侧寄存器预算按编译期 bound 分配,
    // 运行时降线程数换不来寄存器, 只会损失并行度
    threadNum_ = THREAD_NUM_MAX;
    if (totalOutSize_ <= 0) {
        // 空: Single-core idle run, ensuring kernel SyncAll semantics
        usedCoreNum_ = 1;
        formerCoreOutNum_ = 0;
        tailCoreOutNum_ = 0;
        return;
    }
    formerCoreOutNum_ = CeilDivInt64(totalOutSize_, totalCoreNum_);
    usedCoreNum_ = CeilDivInt64(totalOutSize_, formerCoreOutNum_);
    tailCoreOutNum_ = totalOutSize_ - formerCoreOutNum_ * (usedCoreNum_ - 1);
}

void RepeatInterleaveTilingKernelSimt::CalcScanPartition()
{
    int64_t repeatAxisSize = inputShape_.GetDim(axis_);
    scanChunkTotal_ = std::min(SCAN_CHUNK_MAX, repeatAxisSize);
    scanChunkRows_ = CeilDivInt64(repeatAxisSize, scanChunkTotal_);
    // repeats 为 0 维或单元素时按标量语义处理
    isRepeatScalar_ = (repeatShape_.GetDimNum() == 0 || repeatShape_.GetShapeSize() <= 1) ? 1 : 0;
}

void RepeatInterleaveTilingKernelSimt::CalcSmallMPartition()
{
    // 小M快速路径门控: prefix 每核冗余驻留 UB(buf M+1 项 + groupSums W 项, 恒 uint32), 见方案一文档 §12
    // kernel 按每线程 1 元素实现, 需保证 M ≤ threadNum, 与 UB 容量上限取 min
    int64_t warpNum = (threadNum_ + SIMT_WARP_SIZE - 1) / SIMT_WARP_SIZE;
    int64_t ubNeed = (inputShape_.GetDim(axis_) + 1 + warpNum) * static_cast<int64_t>(sizeof(uint32_t));
    bool fitUb = (inputShape_.GetDim(axis_) <= std::min(SMALL_M_PREFIX_UB_MAX, threadNum_)) &&
                 (ubNeed + SIMT_UB_RESERVED <= ubSize_);
    prefixInUb_ = fitUb ? 1 : 0;
    ubPrefixN_ = fitUb ? (inputShape_.GetDim(axis_) + 1) : 0;
}

ge::graphStatus RepeatInterleaveTilingKernelSimt::DoOpTiling()
{
    OP_CHECK_IF(rank_ < 1 || rank_ > REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context_->GetNodeName(), "x", std::to_string(rank_).c_str(),
                                                         "simt path only supports rank in [1, 4]"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(yShape_.GetDim(axis_) > INT32_MAX_BOUND,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "totalRepeatSum",
                                                      std::to_string(yShape_.GetDim(axis_)).c_str(),
                                                      "simt path requires repeat sum not greater than INT32_MAX"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(inputShape_.GetDim(axis_) > INT32_MAX_BOUND,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "repeatAxisSize",
                                                      std::to_string(inputShape_.GetDim(axis_)).c_str(),
                                                      "simt path requires repeat axis size not greater than INT32_MAX"),
                return ge::GRAPH_FAILED);
    // 主拷贝索引宽度: 输出元素总数与 x 视图跨度均 ≤ INT32_MAX 时用 32 位索引(key 301),
    // 否则 64 位(key 302, 仅 CopyMain 升宽); 扫描/展开路径的值域 ≤ R/M ≤ INT32_MAX 恒 32 位
    int64_t xSpan = 1;
    for (int64_t k = 0; k < rank_; k++) {
        xSpan += (inputShape_.GetDim(k) - 1) * xStrides_[k];
    }
    useInt64Idx_ = (totalOutSize_ > INT32_MAX_BOUND) || (xSpan > INT32_MAX_BOUND);
    CalcOutStrides();
    CalcMainCopyPartition();
    CalcScanPartition();
    CalcSmallMPartition();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RepeatInterleaveTilingKernelSimt::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

uint64_t RepeatInterleaveTilingKernelSimt::GetTilingKey() const
{
    return static_cast<uint64_t>(useInt64Idx_ ? REPEAT_INTERLEAVE_SIMT_TILING_KEY_INT64 :
                                                REPEAT_INTERLEAVE_SIMT_TILING_KEY);
}

ge::graphStatus RepeatInterleaveTilingKernelSimt::GetWorkspaceSize()
{
    int64_t rowMapSize = AlignUpInt64(yShape_.GetDim(axis_) * static_cast<int64_t>(sizeof(int32_t)), ALIGN_32);
    int64_t userSize = 0;
    if (prefixInUb_ != 0) {
        // 小M快速路径: prefix 每核驻留 UB, GM 用户区仅 rowMap
        rowMapOffset_ = 0;
        userSize = rowMapSize;
    } else {
        // 大M路径: [partials: G*4B] [prefix: (M+1)*4B] [rowMap: R*4B], 均 32B 对齐
        // (prefix/partials 值域 ≤ R ≤ INT32_MAX, 恒 uint32)
        int64_t partialsSize = AlignUpInt64(scanChunkTotal_ * static_cast<int64_t>(sizeof(uint32_t)), ALIGN_32);
        int64_t prefixSize = AlignUpInt64((inputShape_.GetDim(axis_) + 1) * static_cast<int64_t>(sizeof(uint32_t)),
                                          ALIGN_32);
        partialsOffset_ = 0;
        prefixOffset_ = partialsSize;
        rowMapOffset_ = partialsSize + prefixSize;
        userSize = partialsSize + prefixSize + rowMapSize;
    }

    uint64_t totalWorkspace = SYS_WORKSPACE_SIZE + static_cast<uint64_t>(totalCoreNum_) * CACHELINE_SIZE +
                              static_cast<uint64_t>(userSize);
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    currentWorkspace[0] = totalWorkspace;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RepeatInterleaveTilingKernelSimt::PostTiling()
{
    context_->SetBlockDim(static_cast<uint32_t>(usedCoreNum_));
    context_->SetLocalMemorySize(static_cast<uint64_t>(ubSize_));
    if (kernelTilingData_.GetDataSize() > context_->GetRawTilingData()->GetCapacity()) {
        return ge::GRAPH_FAILED;
    }
    kernelTilingData_.set_usedCoreNum(usedCoreNum_);
    kernelTilingData_.set_formerCoreOutNum(formerCoreOutNum_);
    kernelTilingData_.set_tailCoreOutNum(tailCoreOutNum_);
    kernelTilingData_.set_threadNum(threadNum_);
    kernelTilingData_.set_rank(rank_);
    kernelTilingData_.set_axis(axis_);
    kernelTilingData_.set_repeatAxisSize(inputShape_.GetDim(axis_));
    kernelTilingData_.set_totalRepeatSum(yShape_.GetDim(axis_));
    kernelTilingData_.set_totalOutSize(totalOutSize_);
    kernelTilingData_.set_isRepeatScalar(isRepeatScalar_);
    kernelTilingData_.set_scanChunkTotal(scanChunkTotal_);
    kernelTilingData_.set_scanChunkRows(scanChunkRows_);
    kernelTilingData_.set_prefixInUb(prefixInUb_);
    kernelTilingData_.set_ubPrefixN(ubPrefixN_);
    kernelTilingData_.set_prefixOffset(prefixOffset_);
    kernelTilingData_.set_rowMapOffset(rowMapOffset_);
    kernelTilingData_.set_partialsOffset(partialsOffset_);
    kernelTilingData_.set_outStrides(outStrides_);
    kernelTilingData_.set_xStrides(xStrides_);
    kernelTilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(),
                                   context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(kernelTilingData_.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

void RepeatInterleaveTilingKernelSimt::DumpTilingInfo()
{
    std::ostringstream info;
    info << "simt tiling: usedCoreNum: " << usedCoreNum_;
    info << ", formerCoreOutNum: " << formerCoreOutNum_;
    info << ", tailCoreOutNum: " << tailCoreOutNum_;
    info << ", threadNum: " << threadNum_;
    info << ", rank: " << rank_;
    info << ", axis: " << axis_;
    info << ", repeatAxisSize: " << inputShape_.GetDim(axis_);
    info << ", totalRepeatSum: " << yShape_.GetDim(axis_);
    info << ", totalOutSize: " << totalOutSize_;
    info << ", isRepeatScalar: " << isRepeatScalar_;
    info << ", scanChunkTotal: " << scanChunkTotal_;
    info << ", scanChunkRows: " << scanChunkRows_;
    info << ", prefixInUb: " << prefixInUb_;
    info << ", ubPrefixN: " << ubPrefixN_;
    info << ", prefixOffset: " << prefixOffset_;
    info << ", rowMapOffset: " << rowMapOffset_;
    info << ", partialsOffset: " << partialsOffset_;
    info << ", indexWidth: " << (useInt64Idx_ ? 64 : 32);
    info << ", tilingKey: " << GetTilingKey();
    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
    return;
}
} // namespace optiling
