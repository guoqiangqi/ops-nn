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
constexpr int64_t NUM_TWO          = 2;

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
    int64_t nMxBlockAligned = (nMx + 1) / 2 * 2;
    int64_t qrAligned = nMxBlockAligned * MX_BLK;
    int64_t xElem   = tilingParams.xElemSize;
    int64_t headNum = tilingParams.headNum;

    int64_t xBufElems = (hd == hdA) ? qrl : (headNum * hdA);
    int64_t xBufSize  = CeilAlign(xBufElems * xElem, BLOCK_BYTES);

    // normOutBuf per-row: max(computeYReach, compactReach), 对齐到 DINTLV B16 加载粒度（256 DX 元素）。
    int64_t computeYPerRowElems = headNum * hdA;
    int64_t normOutPerRowElems  = std::max(computeYPerRowElems, qrAligned);
    int64_t loadElemsPerDintlv  = VL_FP32_TILING * static_cast<int64_t>(sizeof(float)) / xElem * NUM_TWO;
    normOutPerRowElems = CeilAlign(normOutPerRowElems, loadElemsPerDintlv);
    int64_t normOutPerRowSize   = normOutPerRowElems * xElem;  // 256*2=512B, 天然 32B 对齐

    int64_t nloopsMaxForReach = CeilDiv(hd, VL_FP32_TILING);
    int64_t slackElems        = nloopsMaxForReach * VL_FP32_TILING - hdA;
    int64_t normOutTailSlackSize = (slackElems > 0)
        ? CeilAlign(slackElems * xElem, BLOCK_BYTES) : 0;

    // xTmpBuf: headNum × firstVcaddNumCeilAlign × 4
    int64_t xTmpBufSize = CeilAlign(headNum * tilingParams.firstVcaddNumCeilAlign * 4, BLOCK_BYTES);

    int64_t compactBufSize = CeilAlign(qrAligned * xElem, BLOCK_BYTES);

    int64_t gammaBufSize  = CeilAlign(hdA * tilingParams.gammaDtypeSize, BLOCK_BYTES);

    // workLocalBuf: per-row hn*4 + fixed floor 2048 (safe upper bound of kernel Init).
    int64_t workPerRowSize = headNum * static_cast<int64_t>(sizeof(float));
    int64_t workFloorSize  = 256 * 2 * 4 + BLOCK_BYTES;

    int64_t smoothBufSize = tilingParams.hasSmoothScale
                              ? CeilAlign(qrl * xElem, BLOCK_BYTES) : 0;

    int64_t yBufSize      = CeilAlign(std::max(qrl, qrAligned), BLOCK_BYTES);
    int64_t scaleBufSize  = CeilAlign(nMxBlockAligned * 2, BLOCK_BYTES);
    int64_t maxExpBufSize = scaleBufSize;

    // normOutBuf / xTmpBuf / compactBuf / workLocalBuf 随 curM 行数线性增长 → 归到 perRowUbSize
    int64_t fixedUbSize = gammaBufSize + workFloorSize + smoothBufSize
                        + normOutTailSlackSize;
    int64_t perRowUbSize = DB_NUM * xBufSize
                         + DB_NUM * yBufSize
                         + DB_NUM * scaleBufSize
                         + maxExpBufSize    // maxExpBuf (per-row)
                         + maxExpBufSize    // invScaleBuf (per-row)
                         + normOutPerRowSize // 每行 max(headNum*hdA, qrAligned) * xElem
                         + compactBufSize   // 每行 CompactAndTailPad 的独立 scratch
                         + xTmpBufSize      // 每行 headNum * firstVcaddNumCeilAlign * 4
                         + workPerRowSize;  // 每行 headNum * 4 (workLocalBuf)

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
    tilingParams.normOutPerRowElems = normOutPerRowElems;
    return true;
}

ge::graphStatus RmsNormSDmqRegbaseTilingFullLoad::DoOpTiling()
{
    int64_t coreNum = tilingParams.totalCoreNum > 0 ? tilingParams.totalCoreNum : 1;
    tilingParams.blockFactor = CeilDiv(tilingParams.batchSize, coreNum);
    tilingParams.usedCoreNum = CeilDiv(tilingParams.batchSize, tilingParams.blockFactor);

    int64_t ubBatchRows = std::min(static_cast<int64_t>(tilingParams.blockFactor),
                                    tilingParams.rowFactorMaxByUb);
    tilingParams.mUbFactor = ubBatchRows;

    SetTilingData();
    PrintTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RmsNormSDmqRegbaseTilingFullLoad::PostTiling()
{
    context_->SetBlockDim(static_cast<uint32_t>(tilingParams.usedCoreNum));

    constexpr size_t kSysWorkspaceSize = 16ULL * 1024ULL * 1024ULL;
    size_t* ws = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, ws);
    ws[0] = kSysWorkspaceSize;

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
    tilingData.set_colFlodFactor(static_cast<uint64_t>(tilingParams.colFlodFactor));
    tilingData.set_firstVcaddNumCeilAlign(static_cast<uint64_t>(tilingParams.firstVcaddNumCeilAlign));
    tilingData.set_nMxBlockAligned(static_cast<uint64_t>(tilingParams.nMxBlockAligned));
    tilingData.set_mUbFactor(static_cast<uint64_t>(tilingParams.mUbFactor));
    tilingData.set_normOutPerRowElems(static_cast<uint64_t>(tilingParams.normOutPerRowElems));
}

void RmsNormSDmqRegbaseTilingFullLoad::PrintTilingData()
{
    OP_LOGI(nodeName.c_str(),
        "TilingData: batch=%ld headNum=%ld headDim=%ld hdA=%ld quantRowLen=%ld nMxBlock=%ld "
        "nMxBlockAligned=%ld blockFactor=%ld usedCoreNum=%ld epsilon=%f avgFactor=%f "
        "scaleAlg=%ld roundMode=%ld mUbFactor=%ld colFlodFactor=%ld "
        "firstVcaddNumCeilAlign=%ld normOutPerRowElems=%ld",
        tilingParams.batchSize, tilingParams.headNum, tilingParams.headDim,
        tilingParams.headDimAligned, tilingParams.quantRowLen, tilingParams.nMxBlock,
        tilingParams.nMxBlockAligned, tilingParams.blockFactor, tilingParams.usedCoreNum,
        tilingParams.epsilon, tilingParams.avgFactor,
        tilingParams.scaleAlg, tilingParams.roundMode,
        tilingParams.mUbFactor, tilingParams.colFlodFactor,
        tilingParams.firstVcaddNumCeilAlign, tilingParams.normOutPerRowElems);
}

REGISTER_OPS_TILING_TEMPLATE(RmsNormSDynamicMxQuant, RmsNormSDmqRegbaseTilingFullLoad, 100);

}  // namespace optiling
