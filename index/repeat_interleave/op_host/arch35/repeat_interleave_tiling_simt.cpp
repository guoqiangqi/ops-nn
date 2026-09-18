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
 * \file repeat_interleave_tiling_simt.cpp
 * \brief RepeatInterleave SIMT(非连续输入) tiling 分支逻辑实现:
 *        RepeatInterleaveTilingKernelNorm 的 SIMT 私有成员函数实现单放于此,
 *        由公共流程(TilingBaseClass::DoTiling)各阶段的 isSimt_ 分支调用, 无独立 tiling 流程
 */

#include "repeat_interleave_tiling_normal.h"
#include "log/log.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace optiling {
namespace {
constexpr int64_t INT32_MAX_BOUND = 2147483647;
constexpr int64_t ALIGN_32 = 32;
constexpr int64_t SCAN_CHUNK_MAX = 4096;
constexpr int64_t THREAD_NUM_MAX = 2048;
// 小M快速路径: prefix 冗余驻留 UB 的 M 上限(见方案一文档 §12)
constexpr int64_t SMALL_M_PREFIX_UB_MAX = 2048;
// warp 宽度(与 kernel 侧 SIMT_WARP_SIZE / 编译器内置 warpSize 一致)
constexpr int64_t SIMT_WARP_SIZE = 32;
// UB 中为参数区等预留的字节数(≥ kernel 参数区 32B/64B)
constexpr int64_t SIMT_UB_RESERVED = 256;
constexpr uint64_t SIMT_DCACHE_SIZE = 128UL * 1024UL; // SIMT占用UB作DCache
// 临时调试开关: 置 1 时全量用例(含连续输入/rank>4 稠密输入)强制路由 SIMT 路径, 默认关闭保持原调度语义
constexpr const char* SIMT_FORCE_ENV = "REPEAT_INTERLEAVE_FORCE_SIMT";

bool IsForceSimtEnvEnabled()
{
    const char* forceFlag = std::getenv(SIMT_FORCE_ENV);
    return (forceFlag != nullptr) && (strcmp(forceFlag, "1") == 0);
}
} // namespace

// 临时调试入口(IsCapable 槽位调用): 强制全量用例路由 SIMT。
// - rank≤4 非视图输入: xStrides_ 仅在视图分支被解析(默认全 0), 按稠密行主序补齐;
// - rank>4 稠密输入: 绕 axis 合并降维为 (N, M, C), 超出 kernel rank≤4 门控;
// - rank>4 视图输入: stride 仅捕获前 4 维无法安全合并, 维持原路径
bool RepeatInterleaveTilingKernelNorm::TryForceSimt()
{
    if (!IsForceSimtEnvEnabled()) {
        return false;
    }
    if (rank_ < 1) {
        return false;
    }
    if (rank_ > REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM) {
        if (isView_) {
            OP_LOGI(context_->GetNodeName(), "TryForceSimt: rank %ld view input not collapsible, keep norm path.",
                    rank_);
            return false;
        }
        CollapseSimtDimsAroundAxis();
    } else if (!isView_) {
        FillSimtDenseStrides();
    }
    isSimt_ = true;
    OP_LOGI(context_->GetNodeName(), "TryForceSimt: force simt, rank %ld, axis %ld, isView %d.", rank_, axis_,
            static_cast<int>(isView_));
    return true;
}

// 非视图输入为稠密行主序存储, 从 storage shape 补齐 xStrides_
void RepeatInterleaveTilingKernelNorm::FillSimtDenseStrides()
{
    xStrides_[rank_ - 1] = 1;
    for (int64_t k = rank_ - 2; k >= 0; k--) {
        xStrides_[k] = xStrides_[k + 1] * inputShape_.GetDim(k + 1);
    }
}

// rank>4 稠密输入降维: 输入折叠为 (N, M, C)/输出折叠为 (N, R, C), strides (M*C, C, 1)。
// 稠密行主序存储下与原 shape 的线性下标映射逐元素等价, axis 重定位到 1
void RepeatInterleaveTilingKernelNorm::CollapseSimtDimsAroundAxis()
{
    int64_t outer = 1;
    for (int64_t k = 0; k < axis_; k++) {
        outer *= inputShape_.GetDim(k);
    }
    int64_t repeatDim = inputShape_.GetDim(axis_);
    int64_t inner = 1;
    for (int64_t k = axis_ + 1; k < rank_; k++) {
        inner *= inputShape_.GetDim(k);
    }
    int64_t outRepeatDim = yShape_.GetDim(axis_);
    inputShape_.SetDimNum(3);
    inputShape_.SetDim(0, outer);
    inputShape_.SetDim(1, repeatDim);
    inputShape_.SetDim(2, inner);
    yShape_.SetDimNum(3);
    yShape_.SetDim(0, outer);
    yShape_.SetDim(1, outRepeatDim);
    yShape_.SetDim(2, inner);
    xStrides_[0] = repeatDim * inner;
    xStrides_[1] = inner;
    xStrides_[2] = 1;
    xStrides_[3] = 0;
    rank_ = 3;
    axis_ = 1;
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
    // 输出行主序 strides: 输出形状 = 输入形状 axis 维替换为 R; stride[k] = stride[k+1] × 输出dim[k+1]
    // (与 rowmap_sim/smallm_sim 同构)
    int64_t outDims[REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM] = {0};
    for (int64_t k = 0; k < rank_; k++) {
        outDims[k] = (k == axis_) ? yShape_.GetDim(axis_) : inputShape_.GetDim(k);
    }
    outStrides_[rank_ - 1] = 1;
    for (int64_t k = rank_ - 2; k >= 0; k--) {
        outStrides_[k] = outStrides_[k + 1] * outDims[k + 1];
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
        OP_LOGD(context_->GetNodeName(), "CalcSimtMainCopyPartition: empty output, single core idle run.");
        return;
    }
    formerCoreOutNum_ = CeilDiv(totalOutSize_, totalCoreNum_);
    usedCoreNum_ = CeilDiv(totalOutSize_, formerCoreOutNum_);
    tailCoreOutNum_ = totalOutSize_ - formerCoreOutNum_ * (usedCoreNum_ - 1);
    OP_LOGD(context_->GetNodeName(),
            "CalcSimtMainCopyPartition: totalOutSize %ld, totalCoreNum %ld, threadNum %ld, usedCoreNum %ld, "
            "formerCoreOutNum %ld, tailCoreOutNum %ld.",
            totalOutSize_, totalCoreNum_, threadNum_, usedCoreNum_, formerCoreOutNum_, tailCoreOutNum_);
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
    OP_LOGD(context_->GetNodeName(),
            "CalcSimtSmallMPartition: M %ld, warpNum %ld, ubNeed %ld, simtUbSize %ld, prefixInUb %ld.",
            inputShape_.GetDim(axis_), warpNum, ubNeed, simtUbSize, prefixInUb_);
}

ge::graphStatus RepeatInterleaveTilingKernelNorm::DoSimtOpTiling()
{
    // 边界校验(rank/R/M 门控, aclnn 层已滤, 此处为防御)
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
    CalcSimtOutStrides();
    CalcSimtMainCopyPartition();
    // 主拷贝索引宽度: 输出元素总数与 x 视图跨度均 ≤ INT32_MAX 时用 32 位索引(key 301),
    // 否则 64 位(key 302, 仅 CopyMain 升宽); 扫描/展开路径的值域 ≤ R/M ≤ INT32_MAX 恒 32 位
    int64_t xSpan = 1;
    for (int64_t k = 0; k < rank_; k++) {
        xSpan += (inputShape_.GetDim(k) - 1) * xStrides_[k];
    }
    useInt64Idx_ = (totalOutSize_ > INT32_MAX_BOUND) || (xSpan > INT32_MAX_BOUND);
    OP_LOGD(context_->GetNodeName(),
            "DoSimtOpTiling: repeatAxisSize(M) %ld, totalRepeatSum(R) %ld, totalOutSize %ld, xSpan %ld, "
            "useInt64Idx %d.",
            inputShape_.GetDim(axis_), yShape_.GetDim(axis_), totalOutSize_, xSpan, static_cast<int>(useInt64Idx_));
    CalcSimtScanPartition();
    CalcSimtSmallMPartition();
    return ge::GRAPH_SUCCESS;
}

int64_t RepeatInterleaveTilingKernelNorm::CalcSimtWorkspaceUserSize()
{
    int64_t rowMapSize = AlignUp(yShape_.GetDim(axis_) * static_cast<int64_t>(sizeof(int32_t)), ALIGN_32);
    if (prefixInUb_ != 0) {
        // 小M快速路径: prefix 每核驻留 UB, GM 用户区仅 rowMap
        rowMapOffset_ = 0;
        OP_LOGD(context_->GetNodeName(), "CalcSimtWorkspaceUserSize: smallM, rowMapSize %ld, userSize %ld.", rowMapSize,
                rowMapSize);
        return rowMapSize;
    }
    // 大M路径: [partials: G*4B] [prefix: (M+1)*4B] [rowMap: R*4B], 均 32B 对齐
    // (prefix/partials 值域 ≤ R ≤ INT32_MAX, 恒 uint32)
    int64_t partialsSize = AlignUp(scanChunkTotal_ * static_cast<int64_t>(sizeof(uint32_t)), ALIGN_32);
    int64_t prefixSize = AlignUp((inputShape_.GetDim(axis_) + 1) * static_cast<int64_t>(sizeof(uint32_t)), ALIGN_32);
    partialsOffset_ = 0;
    prefixOffset_ = partialsSize;
    rowMapOffset_ = partialsSize + prefixSize;
    OP_LOGD(context_->GetNodeName(),
            "CalcSimtWorkspaceUserSize: largeM, partialsSize %ld, prefixSize %ld, rowMapSize %ld, userSize %ld.",
            partialsSize, prefixSize, rowMapSize, partialsSize + prefixSize + rowMapSize);
    return partialsSize + prefixSize + rowMapSize;
}

ge::graphStatus RepeatInterleaveTilingKernelNorm::PostSimtTiling()
{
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
    tilingDataSimt.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingDataSimt.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

void RepeatInterleaveTilingKernelNorm::DumpSimtTilingInfo()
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
    info << ", outStrides: [" << outStrides_[0] << " " << outStrides_[1] << " " << outStrides_[2] << " "
         << outStrides_[3] << "]";
    info << ", xStrides: [" << xStrides_[0] << " " << xStrides_[1] << " " << xStrides_[2] << " " << xStrides_[3] << "]";
    info << ", indexWidth: " << (useInt64Idx_ ? 64 : 32);
    info << ", tilingKey: " << GetTilingKey();
    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
    return;
}
} // namespace optiling
