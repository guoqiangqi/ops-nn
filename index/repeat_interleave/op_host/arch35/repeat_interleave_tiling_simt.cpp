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

namespace optiling {
namespace {
constexpr int64_t INT32_MAX_BOUND = 2147483647;
constexpr int64_t ALIGN_32 = 32;
constexpr int64_t THREAD_NUM_MAX = 2048;
// SIMD 前缀和相位 repeats 双缓冲队列深度
constexpr int64_t REPEATS_QUEUE_DEPTH = 2;
// 小M快速路径: prefix 冗余驻留 UB 的 M 上限(见方案一文档 §12)
constexpr int64_t SMALL_M_PREFIX_UB_MAX = 2048;
// warp 宽度(与 kernel 侧 SIMT_WARP_SIZE / 编译器内置 warpSize 一致)
constexpr int64_t SIMT_WARP_SIZE = 32;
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

void RepeatInterleaveTilingKernelNorm::CalcSimtSmallMPartition()
{
    // 小M快速路径门控: prefix 每核冗余驻留 UB(buf M+1 项 + groupSums W 项, 恒 uint32), 见方案一文档 §12;
    // kernel 按每线程 1 元素实现, 需保证 M ≤ threadNum, 与 UB 容量上限取 min
    int64_t simtUbSize = ubSize_ - static_cast<int64_t>(SIMT_DCACHE_SIZE);
    int64_t warpNum = (threadNum_ + SIMT_WARP_SIZE - 1) / SIMT_WARP_SIZE;
    int64_t smallM = inputShape_.GetDim(axis_);
    int64_t ubNeed = (smallM + 1 + warpNum) * static_cast<int64_t>(sizeof(uint32_t));
    bool fitUb = (smallM <= std::min(SMALL_M_PREFIX_UB_MAX, threadNum_)) && (ubNeed + SIMT_UB_RESERVED <= simtUbSize);
    prefixInUb_ = fitUb ? 1 : 0;
    ubPrefixN_ = fitUb ? (smallM + 1) : 0;
    // 小M扫描引擎 A/B 开关(研究态, 正式 MR 前移除): REPEAT_INTERLEAVE_SIMT_SCAN_ENGINE=1 时
    // prefixInUb 编码 2 —— 扫描改用 SIMD 矩阵双扫描引擎(与大M相位同源, PR #10057 isCumSumInUb 同款):
    // 每核 DMA repeats 进 UB + 一次性原位扫描(inclusive 驻留), 后接 UB 版 srcRowTab 展开;
    // 与默认 warp-scan(编码 1)下游完全一致, 仅供真机 A/B。
    // 门控: int32 repeats(矩阵引擎限定, aclnn 已统一 cast) + R ≤ INT32_MAX(inclusive 值域)
    // + 变体 UB 预算(repeats 双缓冲 + 转置暂存); 任一不满足回落 warp-scan
    const char* scanEngineEnv = std::getenv("REPEAT_INTERLEAVE_SIMT_SCAN_ENGINE");
    if (fitUb && scanEngineEnv != nullptr && atoi(scanEngineEnv) == 1 && repeatDtype_ == ge::DT_INT32 &&
        yShape_.GetDim(axis_) <= INT32_MAX_BOUND) {
        int64_t simdUbNeed = (REPEATS_QUEUE_DEPTH * smallM + smallM) * static_cast<int64_t>(sizeof(int32_t));
        if (simdUbNeed + SIMT_UB_RESERVED <= simtUbSize) {
            prefixInUb_ = 2;
        }
    }
    OP_LOGD(context_->GetNodeName(),
            "CalcSimtSmallMPartition: M %ld, warpNum %ld, ubNeed %ld, simtUbSize %ld, prefixInUb %ld.", smallM, warpNum,
            ubNeed, simtUbSize, prefixInUb_);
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
    CalcSimtSmallMPartition();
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
    if (prefixInUb_ != 0) {
        // 小M快速路径: prefix 每核驻留 UB, GM 用户区仅 srcRowTab
        srcRowTabOffset_ = 0;
        OP_LOGD(context_->GetNodeName(), "CalcSimtWorkspaceUserSize: smallM, srcRowTabSize %ld, userSize %ld.",
                srcRowTabSize, srcRowTabSize);
        return srcRowTabSize;
    }
    // 大M路径(SIMD 前缀和相位): [prefix: (M+1)*4B] [coreSum: 核数*4B] [srcRowTab: R*4B], 均 32B 对齐
    // (prefix/coreSum 值域 ≤ R ≤ INT32_MAX, 恒 int32)
    int64_t prefixSize = AlignUp((inputShape_.GetDim(axis_) + 1) * static_cast<int64_t>(sizeof(uint32_t)), ALIGN_32);
    int64_t coreSumSize = AlignUp(usedCoreNum_ * static_cast<int64_t>(sizeof(uint32_t)), ALIGN_32);
    prefixOffset_ = 0;
    coreSumOffset_ = prefixSize;
    srcRowTabOffset_ = prefixSize + coreSumSize;
    OP_LOGD(context_->GetNodeName(),
            "CalcSimtWorkspaceUserSize: largeM, prefixSize %ld, coreSumSize %ld, srcRowTabSize %ld, userSize %ld.",
            prefixSize, coreSumSize, srcRowTabSize, prefixSize + coreSumSize + srcRowTabSize);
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
    tilingDataSimt.set_ubPrefixN(static_cast<uint32_t>(ubPrefixN_));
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
    info << ", ubPrefixN: " << ubPrefixN_;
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
