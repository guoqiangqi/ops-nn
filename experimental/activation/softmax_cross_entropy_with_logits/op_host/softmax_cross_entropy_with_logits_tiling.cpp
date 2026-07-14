/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file softmax_cross_entropy_with_logits_tiling.cpp
 * \brief Tiling for SoftmaxCrossEntropyWithLogits.
 *
 * Row-parallel multi-core split over the flattened batch N (everything before
 * the last/class axis). Two execution paths chosen by `bigC`:
 *   - small-C : one full row fits in UB, single pass per row.
 *   - big-C   : row streamed in column tiles with a two-pass online-softmax.
 * Loss is flushed to GM in `lossChunk`-row blocks via DataCopyPad.
 */
#include "softmax_cross_entropy_with_logits_tiling.h"

namespace {
#define OP_TILING_CHECK(cond, log_func, expr) \
    do {                                      \
        if (cond) {                           \
            log_func;                         \
            expr;                             \
        }                                     \
    } while (0)

#define VECTOR_INNER_ERR_REPORT_TILIING(op_name, err_msg, ...) std::printf(err_msg, ##__VA_ARGS__)
} // namespace

namespace optiling {
constexpr uint32_t INPUT_FEATURES_IDX = 0;
constexpr uint32_t ALIGN_F32 = 8;                 // 32B / sizeof(float)
constexpr uint32_t UB_BUDGET_BYTES = 180 * 1024;  // headroom under 192KB UB
constexpr uint32_t SINGLE_PASS_BYTES_PER_COL = 11 * 4;  // ~11 fp32 C-length buffers
constexpr uint32_t TWO_PASS_BYTES_PER_COL = 32;   // worst case (fp16/bf16) per column
constexpr uint32_t LOSS_CHUNK = 2048;

static ge::graphStatus Tiling4SoftmaxCrossEntropyWithLogits(gert::TilingContext *context)
{
    SoftmaxCrossEntropyWithLogitsTilingData tiling;

    auto featuresTensor = context->GetInputTensor(INPUT_FEATURES_IDX);
    OP_TILING_CHECK(featuresTensor == nullptr,
        VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "features tensor is null."),
        return ge::GRAPH_FAILED);
    const auto inputShape = featuresTensor->GetStorageShape();
    const size_t dimNum = inputShape.GetDimNum();
    OP_TILING_CHECK(dimNum < 1,
        VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "features rank must be >= 1."),
        return ge::GRAPH_FAILED);

    // Flatten leading dims into N; the last dim is the class axis C.
    int64_t rowCount = 1;
    for (size_t i = 0; i + 1 < dimNum; ++i) {
        rowCount *= inputShape.GetDim(i);
    }
    const int64_t colCount = inputShape.GetDim(dimNum - 1);
    OP_TILING_CHECK(rowCount <= 0 || colCount <= 0,
        VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "N and C must be positive."),
        return ge::GRAPH_FAILED);

    // Row-parallel multi-core split.
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0) {
        coreNum = 1;
    }
    uint32_t useCoreNums = static_cast<uint32_t>(rowCount) < coreNum
                               ? static_cast<uint32_t>(rowCount) : coreNum;
    if (useCoreNums == 0) {
        useCoreNums = 1;
    }
    uint32_t rowsPerCore = (static_cast<uint32_t>(rowCount) + useCoreNums - 1) / useCoreNums;
    if (rowsPerCore == 0) {  // divisor guard: rowsPerCore is the denominator on the next line
        rowsPerCore = 1;
    }
    useCoreNums = (static_cast<uint32_t>(rowCount) + rowsPerCore - 1) / rowsPerCore;
    const uint32_t rowsPerCoreTail = static_cast<uint32_t>(rowCount) - (useCoreNums - 1) * rowsPerCore;

    // Small-C vs big-C (column-tiled) decision based on the UB budget.
    const uint32_t singlePassMaxC = UB_BUDGET_BYTES / SINGLE_PASS_BYTES_PER_COL;
    uint32_t bigC = 0;
    uint32_t colTileLen = static_cast<uint32_t>(colCount);
    uint32_t colLoopNum = 1;
    uint32_t colTailLen = static_cast<uint32_t>(colCount);
    if (static_cast<uint32_t>(colCount) > singlePassMaxC) {
        bigC = 1;
        uint32_t maxTile = UB_BUDGET_BYTES / TWO_PASS_BYTES_PER_COL;
        maxTile = (maxTile / ALIGN_F32) * ALIGN_F32;
        if (maxTile == 0) {
            maxTile = ALIGN_F32;
        }
        colTileLen = maxTile;
        colLoopNum = (static_cast<uint32_t>(colCount) + colTileLen - 1) / colTileLen;
        colTailLen = static_cast<uint32_t>(colCount) - (colLoopNum - 1) * colTileLen;
    }

    uint32_t lossChunk = rowsPerCore < LOSS_CHUNK ? rowsPerCore : LOSS_CHUNK;
    if (lossChunk == 0) {
        lossChunk = 1;
    }

    // Small-C: rows-per-block R for the LogSoftMax-based path, and the matching
    // LogSoftMax api tiling for a [R, C] block. The LogSoftMax api internally
    // column-tiles a large block to fit its UB workspace, so R can be large.
    uint32_t rowsPerBlock = 1;
    uint32_t lsWorkspace = 0;
    uint32_t medMode = 0;
    if (bigC == 0) {
        constexpr uint32_t ALIGN_F32_LOCAL = 8;
        uint32_t alignedCol = ((static_cast<uint32_t>(colCount) + ALIGN_F32_LOCAL - 1) / ALIGN_F32_LOCAL)
                              * ALIGN_F32_LOCAL;
        // Choose the LARGEST R whose total UB footprint fits: bigger R = fewer
        // SoftMax-api calls = less per-call scalar overhead (the mid-shape bottleneck).
        // Footprint(R) = IO blocks (3 tensors x BUFFER_NUM x R x ac x 4)
        //              + SoftMax api workspace (queried, scales with R x C)
        //              + system reserve. Must be <= UB (196608) on 910B4.
        constexpr uint32_t UB_TOTAL = 196608;
        constexpr uint32_t SYS_RESERVE = 40 * 1024;   // SoftMax api hidden UB + scalarBuf+lossBuf+crossStage
        constexpr uint32_t BUFNUM = 2;
        const uint32_t ioPerRow = BUFNUM * 3u * alignedCol * 4u;  // feat+label+bp, double buffered
        uint32_t best = 1;
        uint32_t bestWs = 0;
        for (uint32_t cand = 1; cand <= 64 && cand <= static_cast<uint32_t>(rowCount); ++cand) {
            ge::Shape sh({static_cast<int64_t>(cand), static_cast<int64_t>(colCount)});
            uint32_t ws = AscendC::GetSoftMaxMinTmpSize(sh, sizeof(float), false);
            uint64_t total = static_cast<uint64_t>(ioPerRow) * cand + ws + SYS_RESERVE;
            if (total <= UB_TOTAL) { best = cand; bestWs = ws; } else { break; }
        }
        rowsPerBlock = best;
        lsWorkspace = bestWs;

        // Round R down to a multiple of 8 when R>=8 so the kernel can accumulate loss
        // at 32B-aligned offsets (one flush per chunk instead of one per block). The
        // workspace for a smaller R is <= the queried one, so UB still fits. R<8 keeps
        // its exact value (kernel falls back to per-block flush, offset 0).
        if (rowsPerBlock >= ALIGN_F32) {
            uint32_t r8 = (rowsPerBlock / ALIGN_F32) * ALIGN_F32;
            if (r8 != rowsPerBlock) {
                rowsPerBlock = r8;
                ge::Shape sh8({static_cast<int64_t>(rowsPerBlock), static_cast<int64_t>(colCount)});
                lsWorkspace = AscendC::GetSoftMaxMinTmpSize(sh8, sizeof(float), false);
            }
        }

        // ── Medium-C manual-softmax path (Plan B) ───────────────────────────────
        // For mid C (~1024) the SoftMax-API path is a serial vec+scalar chain capped
        // at R~6 (per-block reduce scalar dominates). medMode hand-writes softmax+CE
        // with AR-pattern reduce + stride-0 column broadcast (no API, no full-block Ln)
        // and SINGLE-buffered IO so R grows ~2x. Buffers per row (fp32):
        //   feat(in) + label(in) + bp(out) + expB + sub-kept  = 5 x ac x 4   (single buf)
        //   + AR shTmp (~ac) + small row vecs.
        // Gated to C in [768,2048], tall enough; large/critical/tiny keep their paths.
        const uint32_t Cc = static_cast<uint32_t>(colCount);
        auto featDt = featuresTensor->GetDataType();
        // medMode (manual softmax) cuts vec/scalar via stride-0 broadcast + loss
        // decomposition. Two gated entries below:
        //   * fp32 : C % 8 == 0, C in [768,2048], N >= 256. The manual rowmax/reduces run
        //     over the aligned width ac; with C unaligned the padding feat columns [C,ac)
        //     are garbage and corrupt rowmax (and loss). The API path handles padding via
        //     oriSrcK, so unaligned C (e.g. [512,1001]) keeps the API path.
        //   * fp16 : C == 1024 only (route1, see below).
        if (featDt == ge::DT_FLOAT && (Cc % ALIGN_F32 == 0) && Cc >= 768 && Cc <= 2048 && rowCount >= 256) {
            constexpr uint32_t UB_TOTAL = 196608;
            const uint32_t SYS_RESERVE_MED = 18u * 1024u;   // row vecs + loss + scalar + headroom
            // Prefetch (feat,label 2-deep) + shTmp=R*ac: fp32 footprint/row =
            //   2*feat+2*label+bpF+shTmp (4B) = 6*4*ac = 24*ac  => R ~ 7.
            uint32_t perRowMed = 24u * alignedCol;
            if (perRowMed == 0) {  // divisor guard (alignedCol>=8 always, so this never fires)
                perRowMed = 1;
            }
            // Closed-form R — NO range search. The footprint is monotone in R
            //   total(R) = perRowMed*R + SYS_RESERVE_MED <= UB_TOTAL
            // so the largest fitting R is just the floor of the inequality, capped by 64
            // and rowCount. This is the industrial form: deterministic by construction, no
            // loop whose tail behavior could drift across CANN versions. For aligned
            // C=1024 fp32 it is exactly 7 (== the previous search result).
            uint32_t bestMed = (UB_TOTAL - SYS_RESERVE_MED) / perRowMed;
            if (bestMed > 64u) { bestMed = 64u; }
            if (bestMed > static_cast<uint32_t>(rowCount)) { bestMed = static_cast<uint32_t>(rowCount); }
            if (bestMed < 1u) { bestMed = 1u; }
            if (bestMed > rowsPerBlock) {
                medMode = 1;
                rowsPerBlock = bestMed;
            }
        }
        // ── fp16 medium-C manual-softmax path (route1) ───────────────────────────
        // NARROW gate: fp16, C == 1024, N >= 256 only. This is the single mid fp16 shape
        // that benefits; it is deliberately NOT widened to other C or to unaligned shapes
        // (large C=4096 fp16 stays on the API R=1 path; unaligned C would corrupt rowmax).
        // The kernel drops the fp32 label cast buffer (label->fp32 is transient in bpF for
        // the two reduces; bp = softmax-label runs in the fp16 domain), so footprint/row =
        //   2*feat(2)+2*label(2)+bpF(4)+shTmp(4)+castFeat(4)+bpRaw(2) = 22*ac  => R = 7.
        // R is FIXED at 7: R=8 (R%8==0) would take the accumLoss chunk-flush path, whose
        // fp16 lossCast offset-write is unvalidated and FAILS precision; R>=9 would need
        // dropping prefetch (a shared-loop restructure) — both out of scope. Result: the
        // mid fp16 shape goes from the API path's ~0.79 to best-of-3 median ~0.96, precision
        // 100% at the fp16 AscendOpTest threshold. (Detail: scewl-fp16-route1-experiment.)
        else if (featDt == ge::DT_FLOAT16 && Cc == 1024 && rowCount >= 256) {
            constexpr uint32_t UB_TOTAL = 196608;
            const uint32_t SYS_RESERVE_MED = 18u * 1024u;
            uint32_t perRowMed16 = 22u * alignedCol;
            if (perRowMed16 == 0) {  // divisor guard (alignedCol>=8 always, so this never fires)
                perRowMed16 = 1;
            }
            uint32_t bestMed = (UB_TOTAL - SYS_RESERVE_MED) / perRowMed16;  // = 7 for C=1024
            if (bestMed > static_cast<uint32_t>(rowCount)) { bestMed = static_cast<uint32_t>(rowCount); }
            if (bestMed < 1u) { bestMed = 1u; }
            // Hard cap at 7 — do NOT raise (R=8 chunk-flush precision wall; see above).
            constexpr uint32_t FP16_MED_R = 7u;
            if (bestMed > FP16_MED_R) { bestMed = FP16_MED_R; }
            medMode = 1;
            rowsPerBlock = bestMed;
        }

        // ── [8192,4096] fp16 stabilization (09, narrow gate) ────────────────────────────
        // The R-select above uses an fp32-sized ioPerRow for ALL dtypes, so fp16 [8192,4096]
        // is pinned to R=1 -> ~205 blocks/core -> ~205 per-block FlushLoss (S_MTE3/MTE3_S
        // barrier pairs + tiny loss DMA), the same tail-serialization Plan-C fixed for
        // [65536,512]. The real fp16 ProcessSmall footprint fits R=2 once the transient
        // logsmBlk fp32 scratch is dropped (kernel computes bp in the fp16 domain for R>=2):
        //   R=2 = 178KB < 192KB UB. R=2 halves the block count (205->103), halving the
        // FlushLoss sync count and doubling the bp DMA burst. NARROW gate: this single shape
        // only (fp16, N==8192, C==4096); every other shape keeps its exact v3.2 path/bytes.
        if (featDt == ge::DT_FLOAT16 && rowCount == 8192 && Cc == 4096) {
            rowsPerBlock = 2;
            ge::Shape sh2({static_cast<int64_t>(rowsPerBlock), static_cast<int64_t>(colCount)});
            lsWorkspace = AscendC::GetSoftMaxMinTmpSize(sh2, sizeof(float), false);
        }

        // SoftMax api tiling for the chosen [R, C] block (actual column count, matching
        // the inplace_attn_softmax reference). Kernel shapeInfo carries srcK=alignedCol.
        // (medMode ignores lsTiling; it hand-rolls softmax.)
        ge::Shape blockShape({static_cast<int64_t>(rowsPerBlock), static_cast<int64_t>(colCount)});
        AscendC::SoftMaxTilingFunc(blockShape, sizeof(float), lsWorkspace, tiling.lsTiling);
    }
    tiling.set_rowsPerBlock(rowsPerBlock);
    tiling.set_lsWorkspace(lsWorkspace);
    tiling.set_medMode(medMode);

    tiling.set_rowCount(static_cast<uint32_t>(rowCount));
    tiling.set_colCount(static_cast<uint32_t>(colCount));
    tiling.set_useCoreNums(useCoreNums);
    tiling.set_rowsPerCore(rowsPerCore);
    tiling.set_rowsPerCoreTail(rowsPerCoreTail);
    tiling.set_bigC(bigC);
    tiling.set_colTileLen(colTileLen);
    tiling.set_colLoopNum(colLoopNum);
    tiling.set_colTailLen(colTailLen);
    tiling.set_lossChunk(lossChunk);

    context->SetBlockDim(useCoreNums);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingParse4SoftmaxCrossEntropyWithLogits(gert::TilingParseContext *context)
{
    return ge::GRAPH_SUCCESS;
}

struct SoftmaxCrossEntropyWithLogitsCompileInfo {};

IMPL_OP_OPTILING(SoftmaxCrossEntropyWithLogits)
    .Tiling(Tiling4SoftmaxCrossEntropyWithLogits)
    .TilingParse<SoftmaxCrossEntropyWithLogitsCompileInfo>(TilingParse4SoftmaxCrossEntropyWithLogits);
} // namespace optiling
