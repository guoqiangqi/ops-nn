/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file rms_norm_s_dynamic_mx_quant_full_load_tiling.cpp
 * \brief Full-load tiling class implementation (IsCapable / DoOpTiling / PostTiling)
 */

#include "rms_norm_s_dynamic_mx_quant_tiling_arch35.h"
#include "op_host/tiling_templates_registry.h"   // REGISTER_OPS_TILING_TEMPLATE 来自这里
#include <algorithm>
#include "log/log.h"
#include "tiling/tiling_api.h"

using namespace ge;

namespace optiling {

namespace {
constexpr int64_t HEAD_DIM_MAX     = 16384;
constexpr int64_t MX_BLK           = 32;
constexpr int64_t DB_NUM           = 2;
constexpr int64_t BLOCK_BYTES      = 32;
constexpr int64_t VL_FP32_TILING   = 64;
constexpr int64_t BLK_B32_TILING   = 8;

inline int64_t CeilAlign(int64_t x, int64_t a) { return (x + a - 1) / a * a; }
inline int64_t CeilDiv(int64_t x, int64_t a)   { return (x + a - 1) / a; }
}  // namespace

bool RmsNormSDmqRegbaseTilingFullLoad::IsCapable()
{
    // 1. headDim 上限
    OP_CHECK_IF(tilingParams.headDim > HEAD_DIM_MAX,
        OP_LOGI(nodeName.c_str(), "FullLoad not capable: headDim=%ld > %ld",
                tilingParams.headDim, HEAD_DIM_MAX),
        return false);

    // 2. colFlodFactor = 2^floor(log2(headDimAligned - 1))
    int64_t hdA = tilingParams.headDimAligned;
    if (hdA <= 1) {
        tilingParams.colFlodFactor = 1;
    } else {
        int64_t v = hdA - 1;
        int64_t r = 1;
        while (r <= v) r <<= 1;
        tilingParams.colFlodFactor = r >> 1;
    }

    // 2.5. firstVcaddNumCeilAlign = CeilAlign(CeilDiv(colFlodFactor, VL_FP32), BLK_B32)
    int64_t firstVcaddNum = CeilDiv(tilingParams.colFlodFactor, VL_FP32_TILING);
    tilingParams.firstVcaddNumCeilAlign = CeilAlign(firstVcaddNum, BLK_B32_TILING);

    // 3. UB 占用估算
    int64_t hd      = tilingParams.headDim;
    int64_t qrl     = tilingParams.quantRowLen;
    int64_t nMx     = tilingParams.nMxBlock;
    int64_t qrAligned = nMx * MX_BLK;
    int64_t xElem   = tilingParams.xElemSize;
    int64_t headNum = tilingParams.headNum;

    // inQueueX 只装 raw x 输入；不再复用，所以不再 ceil 到 quantRowFp32Aligned
    int64_t xBufElems = (hd == hdA) ? qrl : (headNum * hdA);
    int64_t xBufSize  = CeilAlign(xBufElems * xElem, BLOCK_BYTES);

    int64_t normOutBufSize = CeilAlign(qrAligned * xElem, BLOCK_BYTES);

    // xTmpBuf: headNum × firstVcaddNumCeilAlign × 4
    int64_t xTmpBufSize = CeilAlign(headNum * tilingParams.firstVcaddNumCeilAlign * 4, BLOCK_BYTES);

    int64_t gammaBufSize  = CeilAlign(hdA * tilingParams.gammaDtypeSize, BLOCK_BYTES);
    int64_t workBufSize   = 256 * 2 * 4;  // 2048 B
    int64_t smoothBufSize = tilingParams.hasSmoothScale
                              ? CeilAlign(qrl * xElem, BLOCK_BYTES) : 0;

    int64_t yBufSize      = CeilAlign(std::max(qrl, qrAligned), BLOCK_BYTES);
    int64_t scaleBufSize  = CeilAlign(((nMx + 1) / 2 * 2) * 2, BLOCK_BYTES);
    int64_t maxExpBufSize = scaleBufSize;

    // normOutBuf / xTmpBuf 随 curM 行数线性增长 → 归到 perRowUbSize 里
    int64_t fixedUbSize = gammaBufSize + workBufSize + smoothBufSize;
    int64_t perRowUbSize = DB_NUM * xBufSize
                         + DB_NUM * yBufSize
                         + DB_NUM * scaleBufSize
                         + maxExpBufSize    // maxExpBuf (per-row)
                         + maxExpBufSize    // invScaleBuf (per-row)
                         + normOutBufSize   // 每行 quantRowFp32Aligned 的紧凑 DX 缓冲
                         + xTmpBufSize;     // 每行 headNum * firstVcaddNumCeilAlign * 4

    int64_t avail = static_cast<int64_t>(tilingParams.maxUbSize) - fixedUbSize;
    OP_CHECK_IF(avail <= 0,
        OP_LOGE(nodeName.c_str(),
                "RmsNormSDynamicMxQuant: shape not supported. headNum=%ld headDim=%ld: "
                "fixed buffers (gamma+smooth+work=%ld B) already exceed UB (%lu B). "
                "Reduce headDim or disable smooth_scale.",
                headNum, hd, fixedUbSize, tilingParams.maxUbSize),
        return false);

    int64_t rowFactorMaxByUb = (perRowUbSize > 0) ? (avail / perRowUbSize) : 0;
    OP_CHECK_IF(rowFactorMaxByUb < 1,
        OP_LOGE(nodeName.c_str(),
                "RmsNormSDynamicMxQuant: shape not supported. headNum=%ld headDim=%ld "
                "quantRowLen=%ld xElemSize=%ld: per-row UB need %ld B, avail %ld B "
                "(maxUb %lu - fixedUb %ld). FullLoad template requires the entire "
                "quant-row to fit in UB; column-axis split is not implemented. "
                "Please reduce headNum*headDim.",
                headNum, hd, qrl, xElem, perRowUbSize, avail,
                tilingParams.maxUbSize, fixedUbSize),
        return false);

    tilingParams.rowFactorMaxByUb = rowFactorMaxByUb;
    return true;
}

ge::graphStatus RmsNormSDmqRegbaseTilingFullLoad::DoOpTiling()
{
    int64_t coreNum = tilingParams.totalCoreNum > 0 ? tilingParams.totalCoreNum : 1;
    tilingParams.blockFactor = CeilDiv(tilingParams.batchSize, coreNum);
    tilingParams.usedCoreNum = CeilDiv(tilingParams.batchSize, tilingParams.blockFactor);

    int64_t rf = std::min(static_cast<int64_t>(tilingParams.blockFactor),
                          tilingParams.rowFactorMaxByUb);
    if (rf < 1) {
        rf = 1;
    }
    if (rf > 1 && tilingParams.blockFactor % rf != 0) {
        while (rf > 1 && tilingParams.blockFactor % rf != 0) {
            rf--;
        }
    }
    tilingParams.rowFactor = rf;
    // mUbFactor 与 rowFactor 当前语义一致（UB 批量化一次处理的 quant 行数），
    // 后续 kernel 改造（Process 批量化）会直接消费 mUbFactor 字段。
    tilingParams.mUbFactor = rf;

    SetTilingData();
    PrintTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RmsNormSDmqRegbaseTilingFullLoad::PostTiling()
{
    context_->SetBlockDim(static_cast<uint32_t>(tilingParams.usedCoreNum));

    // Workspace allocation.
    // Ascend 950 requires a 16MB reserved "system workspace" tail for runtime
    // lib-API scratch (profiling / DMA tracking). See reference
    // norm/rms_norm/op_host/rms_norm_tiling.cpp:53 (SYS_WORKSPACE_SIZE).
    // Our kernel's per-core scratch is laid out at workspace[0 .. realBytes);
    // the system uses [realBytes .. realBytes + 16MB).
    constexpr size_t kSysWorkspaceSize = 16ULL * 1024ULL * 1024ULL;
    size_t* ws = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, ws);
    {
        int64_t mUbFactor = tilingParams.mUbFactor > 0 ? tilingParams.mUbFactor : 1;
        int64_t headNum = tilingParams.headNum > 0 ? tilingParams.headNum : 1;
        int64_t headDimAligned = tilingParams.headDimAligned > 0 ? tilingParams.headDimAligned : 1;
        int64_t xElemSize = tilingParams.xElemSize > 0 ? tilingParams.xElemSize : 1;
        size_t perCoreBytes = static_cast<size_t>(mUbFactor) *
                              static_cast<size_t>(headNum) *
                              static_cast<size_t>(headDimAligned) *
                              static_cast<size_t>(xElemSize);
        perCoreBytes = (perCoreBytes + 31) / 32 * 32;
        int64_t cores = tilingParams.usedCoreNum > 0 ? tilingParams.usedCoreNum : 1;
        size_t realBytes = perCoreBytes * static_cast<size_t>(cores);
        ws[0] = realBytes + kSysWorkspaceSize;
    }

    auto* raw = context_->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context_, raw);
    tilingData.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(tilingData.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

void RmsNormSDmqRegbaseTilingFullLoad::SetTilingData()
{
    tilingData.set_batchSize(static_cast<uint64_t>(tilingParams.batchSize));
    tilingData.set_headNum(static_cast<uint64_t>(tilingParams.headNum));
    tilingData.set_headDim(static_cast<uint64_t>(tilingParams.headDim));
    tilingData.set_headDimAligned(static_cast<uint64_t>(tilingParams.headDimAligned));
    tilingData.set_quantRowLen(static_cast<uint64_t>(tilingParams.quantRowLen));
    tilingData.set_nMxBlock(static_cast<uint64_t>(tilingParams.nMxBlock));
    tilingData.set_blockFactor(static_cast<uint32_t>(tilingParams.blockFactor));
    tilingData.set_usedCoreNum(static_cast<uint32_t>(tilingParams.usedCoreNum));
    tilingData.set_epsilon(tilingParams.epsilon);
    tilingData.set_avgFactor(tilingParams.avgFactor);
    tilingData.set_scaleAlg(tilingParams.scaleAlg);
    tilingData.set_roundMode(tilingParams.roundMode);
    tilingData.set_rowFactor(static_cast<uint32_t>(tilingParams.rowFactor));
    tilingData.set_colFlodFactor(static_cast<uint64_t>(tilingParams.colFlodFactor));
    tilingData.set_firstVcaddNumCeilAlign(static_cast<uint64_t>(tilingParams.firstVcaddNumCeilAlign));
    tilingData.set_nMxBlockAligned(static_cast<uint64_t>(tilingParams.nMxBlockAligned));
    tilingData.set_mUbFactor(static_cast<uint64_t>(tilingParams.mUbFactor));
}

void RmsNormSDmqRegbaseTilingFullLoad::PrintTilingData()
{
    OP_LOGI(nodeName.c_str(),
        "TilingData: batch=%ld headNum=%ld headDim=%ld hdA=%ld quantRowLen=%ld nMxBlock=%ld "
        "nMxBlockAligned=%ld blockFactor=%ld usedCoreNum=%ld epsilon=%f avgFactor=%f "
        "scaleAlg=%ld roundMode=%ld rowFactor=%ld mUbFactor=%ld colFlodFactor=%ld "
        "firstVcaddNumCeilAlign=%ld",
        tilingParams.batchSize, tilingParams.headNum, tilingParams.headDim,
        tilingParams.headDimAligned, tilingParams.quantRowLen, tilingParams.nMxBlock,
        tilingParams.nMxBlockAligned, tilingParams.blockFactor, tilingParams.usedCoreNum,
        tilingParams.epsilon, tilingParams.avgFactor,
        tilingParams.scaleAlg, tilingParams.roundMode,
        tilingParams.rowFactor, tilingParams.mUbFactor, tilingParams.colFlodFactor,
        tilingParams.firstVcaddNumCeilAlign);
}

REGISTER_OPS_TILING_TEMPLATE(RmsNormSDynamicMxQuant, RmsNormSDmqRegbaseTilingFullLoad, 100);

}  // namespace optiling
