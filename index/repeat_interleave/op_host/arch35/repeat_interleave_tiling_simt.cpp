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

namespace optiling {
namespace {
constexpr int64_t INT32_MAX_BOUND = 2147483647;
constexpr int64_t ALIGN_32 = 32;
constexpr int64_t THREAD_NUM_MAX = 2048;
// SIMD 前缀和相位 repeats 双缓冲队列深度
constexpr int64_t REPEATS_QUEUE_DEPTH = 2;
// SIMD-UB 前缀和路由门槛(字节, PR #10057 isCumSumInUb 同款): M × dtype < 16KB(int32 → M < 4096)
// 走每核冗余一次性矩阵扫描(prefix 驻 UB); 否则走 SIMD-GM 多核分片版(任意 M 兜底)
constexpr int64_t SIMD_UB_REPEATS_BYTES = 16384;
// UB 中为参数区/strides 双缓冲等固定小开销预留的字节数
constexpr int64_t SIMT_UB_RESERVED = 512;
constexpr uint64_t SIMT_DCACHE_SIZE = 128UL * 1024UL; // SIMT占用UB作DCache
} // namespace

// 非视图输入为稠密行主序存储, 从 storage shape 补齐 xStrides_
// (xStrides_ 仅在视图分支被解析, 非视图时默认全 0, 强制 SIMT 路由前必须补齐)
void RepeatInterleaveTilingKernelNorm::FillSimtDenseStrides()
{
    xStrides_[rank_ - 1] = 1;
    for (int64_t k = rank_ - 2; k >= 0; k--) {
        xStrides_[k] = xStrides_[k + 1] * inputShape_.GetDim(k + 1);
    }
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
    // threadNum 下发 2048: 作为小M门控基准(M ≤ threadNum)与扫描相位线程上限;
    // kernel 侧各相位线程数按工作量自适应(scan/expand 按 M, copy 按本核 coreOutNum),
    // CopyMain 另按启用线程数选 LAUNCH_BOUND 分档实例化(≤512 低档, 每线程寄存器 ×4)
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

void RepeatInterleaveTilingKernelNorm::CalcSimtPrefixTile()
{
    // repeats 为 0 维或单元素时按标量语义处理
    isRepeatScalar_ = (repeatShape_.GetDimNum() == 0 || repeatShape_.GetShapeSize() <= 1) ? 1 : 0;
    // 大M SIMD 前缀和相位 tile 容量: repeats 双缓冲(2×dtype) + VECOUT tile(4B);
    // coreSum 暂存与 strides 缓冲均为小固定量, 计入 SIMT_UB_RESERVED(512B)
    int64_t coreSumStage = AlignUp(usedCoreNum_ * static_cast<int64_t>(sizeof(uint32_t)), ALIGN_32);
    int64_t availUb = ubSize_ - static_cast<int64_t>(SIMT_DCACHE_SIZE) - SIMT_UB_RESERVED - coreSumStage;
    int64_t bytesPerElem = REPEATS_QUEUE_DEPTH * ge::GetSizeByDataType(repeatDtype_) +
                           static_cast<int64_t>(sizeof(uint32_t));
    prefixTileNum_ = std::max(availUb / bytesPerElem, static_cast<int64_t>(1));
    OP_LOGD(context_->GetNodeName(),
            "CalcSimtPrefixTile: M %ld, repeatDtypeSize %ld, coreSumStage %ld, prefixTileNum %ld.",
            inputShape_.GetDim(axis_), ge::GetSizeByDataType(repeatDtype_), coreSumStage, prefixTileNum_);
}

void RepeatInterleaveTilingKernelNorm::CalcSimtPrefixRouting()
{
    // 前缀和 SIMD-UB/GM 路由(实测 SIMD 矩阵扫描优于 SIMT warp-scan, warp-scan 已退役):
    // UB 版门控 = int32 repeats(MatrixScanVf 限定, aclnn 已统一 cast; int64 直调旁路走 GM 兜底)
    //   + M × dtype < 16KB(PR #10057 同款门槛) + UB 预算(repeats 双缓冲 2×M×4B + 转置暂存 M×4B);
    // 不满足走 GM 版(多核分片 + 两遍式核间合并, 任意 M 合法)。R ≤ INT32_MAX 由 DoSimtOpTiling 全局强制
    int64_t simtUbSize = ubSize_ - static_cast<int64_t>(SIMT_DCACHE_SIZE);
    int64_t smallM = inputShape_.GetDim(axis_);
    int64_t simdUbNeed = (REPEATS_QUEUE_DEPTH * smallM + smallM) * static_cast<int64_t>(sizeof(int32_t));
    bool ubRoute = repeatDtype_ == ge::DT_INT32 &&
                   smallM * static_cast<int64_t>(ge::GetSizeByDataType(repeatDtype_)) < SIMD_UB_REPEATS_BYTES &&
                   (simdUbNeed + SIMT_UB_RESERVED <= simtUbSize);
    prefixInUb_ = ubRoute ? 1 : 0;
    OP_LOGD(context_->GetNodeName(), "CalcSimtPrefixRouting: M %ld, simdUbNeed %ld, simtUbSize %ld, prefixInUb %ld.",
            smallM, simdUbNeed, simtUbSize, prefixInUb_);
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
    CalcSimtPrefixTile();
    CalcSimtPrefixRouting();
    return ge::GRAPH_SUCCESS;
}

int64_t RepeatInterleaveTilingKernelNorm::CalcSimtWorkspaceUserSize()
{
    // M==1 广播退化: prefix 恒 [0,R]/srcRowTab 恒 0, 前缀和与展开机制全跳过, 免 workspace
    // (kernel 侧 Init/Process 按 repeatAxisSize==1 旁路, 不解引用任何 workspace 指针)
    if (inputShape_.GetDim(axis_) == 1) {
        prefixOffset_ = 0;
        coreSumOffset_ = 0;
        srcRowTabOffset_ = 0;
        OP_LOGD(context_->GetNodeName(), "CalcSimtWorkspaceUserSize: broadcast(M==1), userSize 0.");
        return 0;
    }
    int64_t srcRowTabSize = AlignUp(yShape_.GetDim(axis_) * static_cast<int64_t>(sizeof(int32_t)), ALIGN_32);
    // 前缀和引擎无关布局(三引擎 A/B, kernel 侧选择): 恒 [prefix: (M+1)*4B] [coreSum: 核数*4B]
    // [srcRowTab: R*4B], 均 32B 对齐 —— 小M多付 prefix+coreSum 区(≤ 8KB+160B, 可忽略),
    // 换取任意 M 可跑任意引擎(SIMD-GM 引擎对任意形状可用, 兜底)
    int64_t prefixSize = AlignUp((inputShape_.GetDim(axis_) + 1) * static_cast<int64_t>(sizeof(uint32_t)), ALIGN_32);
    int64_t coreSumSize = AlignUp(usedCoreNum_ * static_cast<int64_t>(sizeof(uint32_t)), ALIGN_32);
    prefixOffset_ = 0;
    coreSumOffset_ = prefixSize;
    srcRowTabOffset_ = prefixSize + coreSumSize;
    OP_LOGD(context_->GetNodeName(),
            "CalcSimtWorkspaceUserSize: prefixSize %ld, coreSumSize %ld, srcRowTabSize %ld, userSize %ld.", prefixSize,
            coreSumSize, srcRowTabSize, prefixSize + coreSumSize + srcRowTabSize);
    return prefixSize + coreSumSize + srcRowTabSize;
}

ge::graphStatus RepeatInterleaveTilingKernelNorm::PostSimtTiling()
{
    context_->SetBlockDim(static_cast<uint32_t>(usedCoreNum_));
    context_->SetLocalMemorySize(static_cast<uint64_t>(ubSize_ - static_cast<int64_t>(SIMT_DCACHE_SIZE)));
    RepeatInterleaveTilingKernelDataSimt tilingDataSimt;
    OP_CHECK_IF(tilingDataSimt.GetDataSize() > context_->GetRawTilingData()->GetCapacity(),
                OP_LOGE(context_->GetNodeName(), "Tiling data capacity not enough."), return ge::GRAPH_FAILED);
    tilingDataSimt.set_usedCoreNum(static_cast<uint32_t>(usedCoreNum_));
    tilingDataSimt.set_formerCoreOutNum(formerCoreOutNum_);
    tilingDataSimt.set_tailCoreOutNum(tailCoreOutNum_);
    tilingDataSimt.set_threadNum(static_cast<uint32_t>(threadNum_));
    tilingDataSimt.set_rank(static_cast<uint32_t>(rank_));
    tilingDataSimt.set_axis(static_cast<uint32_t>(axis_));
    tilingDataSimt.set_repeatAxisSize(static_cast<uint32_t>(inputShape_.GetDim(axis_)));
    tilingDataSimt.set_totalRepeatSum(static_cast<uint32_t>(yShape_.GetDim(axis_)));
    tilingDataSimt.set_totalOutSize(totalOutSize_);
    tilingDataSimt.set_isRepeatScalar(static_cast<uint32_t>(isRepeatScalar_));
    tilingDataSimt.set_prefixInUb(static_cast<uint32_t>(prefixInUb_));
    tilingDataSimt.set_prefixTileNum(static_cast<uint32_t>(prefixTileNum_));
    tilingDataSimt.set_prefixOffset(prefixOffset_);
    tilingDataSimt.set_srcRowTabOffset(srcRowTabOffset_);
    tilingDataSimt.set_coreSumOffset(coreSumOffset_);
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
    info << ", broadcast: " << (inputShape_.GetDim(axis_) == 1 ? 1 : 0);
    info << ", totalRepeatSum: " << yShape_.GetDim(axis_);
    info << ", totalOutSize: " << totalOutSize_;
    info << ", isRepeatScalar: " << isRepeatScalar_;
    info << ", prefixInUb: " << prefixInUb_;
    info << ", prefixTileNum: " << prefixTileNum_;
    info << ", prefixOffset: " << prefixOffset_;
    info << ", coreSumOffset: " << coreSumOffset_;
    info << ", srcRowTabOffset: " << srcRowTabOffset_;
    info << ", outStrides: [" << outStrides_[0] << " " << outStrides_[1] << " " << outStrides_[2] << " "
         << outStrides_[3] << "]";
    info << ", xStrides: [" << xStrides_[0] << " " << xStrides_[1] << " " << xStrides_[2] << " " << xStrides_[3] << "]";
    info << ", indexWidth: " << (useInt64Idx_ ? 64 : 32);
    info << ", tilingKey: " << GetTilingKey();
    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
    return;
}
} // namespace optiling
