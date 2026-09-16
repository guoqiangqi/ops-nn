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
 * \brief RepeatInterleave SIMT(非连续输入) tiling: 函数化实现(无 tiling 类),
 *        由 RepeatInterleaveTilingForAscendC 入口经 IsSimtNonContiguousView 前置判断后调用 DoSimtTiling
 */

#include "repeat_interleave_tiling_simt.h"
#include "repeat_interleave_tiling_arch35.h"
#include "log/log.h"

#include <algorithm>

namespace optiling {
namespace {
constexpr uint32_t SIMT_X_INPUT = 0;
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
// UB 中为参数区等预留的字节数(≥ kernel 参数区 32B/64B)
constexpr int64_t SIMT_UB_RESERVED = 256;

// SIMT tiling 中间状态
struct SimtTilingState {
    int64_t totalCoreNum = 0;
    int64_t ubSize = 0;
    int64_t usedCoreNum = 0;
    int64_t outStrides[REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM] = {0};
    int64_t totalOutSize = 0;
    int64_t formerCoreOutNum = 0;
    int64_t tailCoreOutNum = 0;
    int64_t threadNum = 0;
    int64_t isRepeatScalar = 0;
    int64_t prefixInUb = 0;
    int64_t ubPrefixN = 0;
    int64_t scanChunkTotal = 0;
    int64_t scanChunkRows = 0;
    int64_t prefixOffset = 0;
    int64_t rowMapOffset = 0;
    int64_t partialsOffset = 0;
    bool useInt64Idx = false;
};

// 输出行主序 strides: 除 axis 维替换为 R 外, 其余与输入形状一致
void CalcOutStrides(const RepeatInterleaveInputMeta& meta, SimtTilingState& s)
{
    s.outStrides[meta.rank - 1] = 1;
    for (int64_t k = meta.rank - 2; k >= 0; k--) {
        int64_t dim = (k == meta.axis) ? meta.yShape.GetDim(meta.axis) : meta.inputShape.GetDim(k + 1);
        s.outStrides[k] = s.outStrides[k + 1] * dim;
    }
}

// 分核(former/tail) + 每核线程数固定 2048(即 LAUNCH_BOUND 上限): 寄存器预算由编译期 bound
// 分配, 运行时降线程数换不来寄存器, 只会损失并行度
void CalcMainCopyPartition(const RepeatInterleaveInputMeta& meta, SimtTilingState& s)
{
    s.totalOutSize = 1;
    for (int64_t k = 0; k < meta.rank; k++) {
        s.totalOutSize *= meta.yShape.GetDim(k);
    }
    s.threadNum = THREAD_NUM_MAX;
    if (s.totalOutSize <= 0) {
        // 空: 单核空跑, 保证 kernel SyncAll 语义
        s.usedCoreNum = 1;
        s.formerCoreOutNum = 0;
        s.tailCoreOutNum = 0;
        return;
    }
    s.formerCoreOutNum = CeilDiv(s.totalOutSize, s.totalCoreNum);
    s.usedCoreNum = CeilDiv(s.totalOutSize, s.formerCoreOutNum);
    s.tailCoreOutNum = s.totalOutSize - s.formerCoreOutNum * (s.usedCoreNum - 1);
}

// 大M扫描分块: G = min(4096, M), 每块 chunkRows 行; repeats 为 0 维或单元素时按标量语义处理
void CalcScanPartition(const RepeatInterleaveInputMeta& meta, SimtTilingState& s)
{
    int64_t repeatAxisSize = meta.inputShape.GetDim(meta.axis);
    s.scanChunkTotal = std::min(SCAN_CHUNK_MAX, repeatAxisSize);
    s.scanChunkRows = CeilDiv(repeatAxisSize, s.scanChunkTotal);
    s.isRepeatScalar = (meta.repeatShape.GetDimNum() == 0 || meta.repeatShape.GetShapeSize() <= 1) ? 1 : 0;
}

// 小M快速路径门控: prefix 每核冗余驻留 UB(buf M+1 项 + groupSums W 项, 恒 uint32), 见方案一文档 §12;
// kernel 按每线程 1 元素实现, 需保证 M ≤ threadNum, 与 UB 容量上限取 min
void CalcSmallMPartition(const RepeatInterleaveInputMeta& meta, SimtTilingState& s)
{
    int64_t warpNum = (s.threadNum + SIMT_WARP_SIZE - 1) / SIMT_WARP_SIZE;
    int64_t ubNeed = (meta.inputShape.GetDim(meta.axis) + 1 + warpNum) * static_cast<int64_t>(sizeof(uint32_t));
    bool fitUb = (meta.inputShape.GetDim(meta.axis) <= std::min(SMALL_M_PREFIX_UB_MAX, s.threadNum)) &&
                 (ubNeed + SIMT_UB_RESERVED <= s.ubSize);
    s.prefixInUb = fitUb ? 1 : 0;
    s.ubPrefixN = fitUb ? (meta.inputShape.GetDim(meta.axis) + 1) : 0;
}
} // namespace

bool IsSimtNonContiguousView(gert::TilingContext* context)
{
    // 轻量前置判断(不解析不校验): 视图 + 携带 stride + stride 非连续 + rank ∈ [1, 4]
    if (!context->InputIsView(SIMT_X_INPUT)) {
        return false;
    }
    auto xStridePtr = context->GetInputStride(SIMT_X_INPUT);
    if (xStridePtr == nullptr || xStridePtr->GetDimNum() == 0) {
        return false;
    }
    auto xShapePtr = context->GetRequiredInputShape(SIMT_X_INPUT);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShapePtr);
    gert::Shape viewShape = xShapePtr->GetShape();
    int64_t rank = static_cast<int64_t>(viewShape.GetDimNum());
    if (rank < 1 || rank > REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM) {
        return false;
    }
    // stride 非连续判定(跳过 size 为 1 的维度): 首个不匹配即非连续
    int64_t validStride = 1;
    for (int64_t i = rank - 1; i >= 0; i--) {
        if (viewShape.GetDim(i) == 1) {
            continue;
        }
        if (validStride != xStridePtr->GetStride(static_cast<size_t>(i))) {
            return true;
        }
        validStride *= viewShape.GetDim(i);
    }
    return false; // 仅带偏移的连续视图, 老路径可直接处理
}

ge::graphStatus DoSimtTiling(gert::TilingContext* context)
{
    // 解析与校验(与 Norm 共用同一份实现, 等价于原框架的 GetShapeAttrsInfo)
    RepeatInterleaveInputMeta meta;
    ge::graphStatus ret = ParseRepeatInterleaveInputs(context, meta);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context->GetNodeName(), "Parse inputs failed."), return ret);
    ret = CheckRepeatInterleaveShape(context, meta);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context->GetNodeName(), "Check shape failed."), return ret);
    ret = CheckRepeatInterleaveDtype(context, meta);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context->GetNodeName(), "Check dtype failed."), return ret);

    // 平台信息(等价于原 GetPlatformInfo)
    auto compileInfo = reinterpret_cast<const RepeatInterleaveCompileInfo*>(context->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    SimtTilingState s;
    s.totalCoreNum = compileInfo->coreNumAscendc;
    s.ubSize = compileInfo->ubSizeAscendc - static_cast<int64_t>(SIMT_DCACHE_SIZE); // SIMT占用UB作DCache
    OP_CHECK_IF(
        s.totalCoreNum <= 0 || s.ubSize <= 0,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "coreNum/ubSize",
                                              (std::to_string(s.totalCoreNum) + "/" + std::to_string(s.ubSize)).c_str(),
                                              "coreNum and ubSize must be positive"),
        return ge::GRAPH_FAILED);

    // 边界校验(rank/R/M 门控, aclnn 层已滤, 此处为防御)
    OP_CHECK_IF(meta.rank < 1 || meta.rank > REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "x", std::to_string(meta.rank).c_str(),
                                                         "simt path only supports rank in [1, 4]"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(meta.yShape.GetDim(meta.axis) > INT32_MAX_BOUND,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "totalRepeatSum",
                                                      std::to_string(meta.yShape.GetDim(meta.axis)).c_str(),
                                                      "simt path requires repeat sum not greater than INT32_MAX"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(meta.inputShape.GetDim(meta.axis) > INT32_MAX_BOUND,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "repeatAxisSize",
                                                      std::to_string(meta.inputShape.GetDim(meta.axis)).c_str(),
                                                      "simt path requires repeat axis size not greater than INT32_MAX"),
                return ge::GRAPH_FAILED);

    // 分块计算 + 主拷贝索引宽度选择(输出元素总数与 x 视图跨度均 ≤ INT32_MAX 时用 32 位索引
    // key 301, 否则 64 位 key 302 仅 CopyMain 升宽; 扫描/展开路径值域 ≤ R/M ≤ INT32_MAX 恒 32 位)
    CalcOutStrides(meta, s);
    CalcMainCopyPartition(meta, s);
    int64_t xSpan = 1;
    for (int64_t k = 0; k < meta.rank; k++) {
        xSpan += (meta.inputShape.GetDim(k) - 1) * meta.xStrides[k];
    }
    s.useInt64Idx = (s.totalOutSize > INT32_MAX_BOUND) || (xSpan > INT32_MAX_BOUND);
    CalcScanPartition(meta, s);
    CalcSmallMPartition(meta, s);

    // workspace: 小M路径仅 rowMap; 大M路径 [partials: G*4B][prefix: (M+1)*4B][rowMap: R*4B]
    int64_t rowMapSize = AlignUp(meta.yShape.GetDim(meta.axis) * static_cast<int64_t>(sizeof(int32_t)), ALIGN_32);
    int64_t userSize = 0;
    if (s.prefixInUb != 0) {
        s.rowMapOffset = 0;
        userSize = rowMapSize;
    } else {
        int64_t partialsSize = AlignUp(s.scanChunkTotal * static_cast<int64_t>(sizeof(uint32_t)), ALIGN_32);
        int64_t prefixSize = AlignUp((meta.inputShape.GetDim(meta.axis) + 1) * static_cast<int64_t>(sizeof(uint32_t)),
                                     ALIGN_32);
        s.partialsOffset = 0;
        s.prefixOffset = partialsSize;
        s.rowMapOffset = partialsSize + prefixSize;
        userSize = partialsSize + prefixSize + rowMapSize;
    }
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = SYS_WORKSPACE_SIZE + static_cast<uint64_t>(s.totalCoreNum) * CACHELINE_SIZE +
                          static_cast<uint64_t>(userSize);

    // 下发 tiling data
    context->SetBlockDim(static_cast<uint32_t>(s.usedCoreNum));
    context->SetLocalMemorySize(static_cast<uint64_t>(s.ubSize));
    RepeatInterleaveTilingKernelDataSimt kernelTilingData;
    OP_CHECK_IF(kernelTilingData.GetDataSize() > context->GetRawTilingData()->GetCapacity(),
                OP_LOGE(context->GetNodeName(), "Tiling data capacity not enough."), return ge::GRAPH_FAILED);
    kernelTilingData.set_usedCoreNum(s.usedCoreNum);
    kernelTilingData.set_formerCoreOutNum(s.formerCoreOutNum);
    kernelTilingData.set_tailCoreOutNum(s.tailCoreOutNum);
    kernelTilingData.set_threadNum(s.threadNum);
    kernelTilingData.set_rank(meta.rank);
    kernelTilingData.set_axis(meta.axis);
    kernelTilingData.set_repeatAxisSize(meta.inputShape.GetDim(meta.axis));
    kernelTilingData.set_totalRepeatSum(meta.yShape.GetDim(meta.axis));
    kernelTilingData.set_totalOutSize(s.totalOutSize);
    kernelTilingData.set_isRepeatScalar(s.isRepeatScalar);
    kernelTilingData.set_scanChunkTotal(s.scanChunkTotal);
    kernelTilingData.set_scanChunkRows(s.scanChunkRows);
    kernelTilingData.set_prefixInUb(s.prefixInUb);
    kernelTilingData.set_ubPrefixN(s.ubPrefixN);
    kernelTilingData.set_prefixOffset(s.prefixOffset);
    kernelTilingData.set_rowMapOffset(s.rowMapOffset);
    kernelTilingData.set_partialsOffset(s.partialsOffset);
    kernelTilingData.set_outStrides(s.outStrides);
    kernelTilingData.set_xStrides(meta.xStrides);
    kernelTilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(kernelTilingData.GetDataSize());
    context->SetTilingKey(static_cast<uint64_t>(s.useInt64Idx ? REPEAT_INTERLEAVE_SIMT_TILING_KEY_INT64 :
                                                                REPEAT_INTERLEAVE_SIMT_TILING_KEY));

    std::ostringstream info;
    info << "simt tiling: usedCoreNum: " << s.usedCoreNum;
    info << ", formerCoreOutNum: " << s.formerCoreOutNum;
    info << ", tailCoreOutNum: " << s.tailCoreOutNum;
    info << ", threadNum: " << s.threadNum;
    info << ", rank: " << meta.rank;
    info << ", axis: " << meta.axis;
    info << ", repeatAxisSize: " << meta.inputShape.GetDim(meta.axis);
    info << ", totalRepeatSum: " << meta.yShape.GetDim(meta.axis);
    info << ", totalOutSize: " << s.totalOutSize;
    info << ", isRepeatScalar: " << s.isRepeatScalar;
    info << ", scanChunkTotal: " << s.scanChunkTotal;
    info << ", scanChunkRows: " << s.scanChunkRows;
    info << ", prefixInUb: " << s.prefixInUb;
    info << ", ubPrefixN: " << s.ubPrefixN;
    info << ", prefixOffset: " << s.prefixOffset;
    info << ", rowMapOffset: " << s.rowMapOffset;
    info << ", partialsOffset: " << s.partialsOffset;
    info << ", indexWidth: " << (s.useInt64Idx ? 64 : 32);
    info << ", tilingKey: " << context->GetTilingKey();
    OP_LOGI(context->GetNodeName(), "%s", info.str().c_str());
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling
