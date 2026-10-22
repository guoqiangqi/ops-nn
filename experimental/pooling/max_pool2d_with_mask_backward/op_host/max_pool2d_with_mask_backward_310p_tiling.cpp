/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "max_pool2d_with_mask_backward_tiling.h"
#include <algorithm>

namespace optiling {
class Tiling310P : public MaxPool2dWithMaskBackwardTilingBase {
public:
    explicit Tiling310P(gert::TilingContext* context) : MaxPool2dWithMaskBackwardTilingBase(context) {}
    ge::graphStatus Run()
    {
        OP_CHECK_IF(GetShapeAttrsInfo() != ge::GRAPH_SUCCESS, OP_LOGE(context_, "Invalid 310P pooling inputs."),
                    return ge::GRAPH_FAILED);
        auto& p = maxPoolGradParams;
        auto dtype = context_->GetInputDesc(0)->GetDataType();
        OP_CHECK_IF(dtype != ge::DT_FLOAT16 && dtype != ge::DT_FLOAT,
                    OP_LOGE(context_, "310P supports FP16 and FP32; native BF16 is unavailable."),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(p.diDim != 1 || p.doDim != 1 || p.kd != 1 || p.sd != 1 || p.pDTop != 0 || p.dilationD != 1 ||
                        p.dilationH != 1 || p.dilationW != 1,
                    OP_LOGE(context_, "310P branch requires 2D pooling with dilation=1."), return ge::GRAPH_FAILED);
        auto platform = platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
        uint64_t ub = 0;
        platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
        const uint64_t cores = platform.GetCoreNumAic();
        OP_CHECK_IF(cores == 0 || ub < 98304, OP_LOGE(context_, "310P platform lacks required AI cores or 96KiB UB."),
                    return ge::GRAPH_FAILED);
        // A stripe ends on a pooling-row boundary. With no overlap/padding,
        // every argmax belongs to exactly one stripe and scatter has no conflicts.
        const bool largeScatter = p.wiDim >= 192 && ub >= 245760;
        const uint64_t pipelineRows = (25600 / p.wiDim) / p.sh * p.sh;
        const bool pipelineFloat = largeScatter && dtype == ge::DT_FLOAT && p.wiDim % 8 == 0 && p.ncDim % cores == 0 &&
                                   pipelineRows > 0 && p.hiDim >= 2 * pipelineRows;
        const uint64_t scatterCapacity = pipelineFloat ? 25600 : (largeScatter ? 32768 : 16384);
        const uint64_t scatterRows = (scatterCapacity / p.wiDim) / p.sh * p.sh;
        if (p.kh <= p.sh && p.kw <= p.sw && p.pHTop == 0 && p.pWTop == 0 && !(p.kh == 1 && p.kw == 1) &&
            p.wiDim >= 16 && scatterRows > 0 && p.hiDim * p.wiDim < (1ULL << 31) && ub >= 196608) {
            p.totalCnt = p.ncDim * ((p.hiDim + scatterRows - 1) / scatterRows);
            p.usedCoreNum = std::min<uint64_t>(cores, p.totalCnt);
            p.baseNc = 1;
            p.baseHo = scatterRows;
            p.baseWo = scatterCapacity;
            SetBaseTilingData();
            tilingData.set_totalUBSize(largeScatter ? 245760 : 196608);
            context_->SetTilingKey(pipelineFloat ? 20045 :
                                                   (dtype == ge::DT_FLOAT16 ? 20040 : 20041) + (largeScatter ? 2 : 0));
            return GetWorkspaceSize();
        }
        // Small N*C uses C8 and a larger spatial block, preserving Normal flow.
        // Both channel blocks fit in the reserved 240 KiB including scratch.
        const bool anisotropic = p.sh == 1 && p.sw > 1 && p.hiDim * p.wiDim >= 16384;
        const uint64_t channelBlock = p.ncDim > 4 && p.hiDim * p.wiDim < 16384 ? 16 : 8;
        struct TileChoice {
            uint64_t w, h, cuts;
        };
        auto chooseTile = [&](uint64_t inputCapacity, uint64_t outputCapacity, bool tightBounds = false,
                              uint64_t forcedWidth = 0) {
            const bool dense96 = channelBlock == 8 && dtype == ge::DT_FLOAT && p.ncDim <= 8 && p.sh == 1 && p.sw == 1 &&
                                 p.kh <= 3 && p.kw <= 3 && p.hiDim * p.wiDim >= 65536 && p.wiDim % 96 == 0;
            uint64_t tileW = p.sh > 1 && p.sw > 1 ? 256 : (anisotropic ? 128 : (dense96 ? 96 : 64));
            if (forcedWidth)
                tileW = forcedWidth;
            uint64_t cuts = 1, tileH = 0;
            do {
                cuts = std::max<uint64_t>(1, p.wiDim / tileW);
                const uint64_t maxWidth = p.wiDim - (cuts - 1) * tileW;
                const uint64_t outputPitch = (maxWidth + 15) / 16 * 16;
                const uint64_t maxCols = (maxWidth + p.kw - 2 + (tightBounds ? 0 : p.sw - 1)) / p.sw + 1;
                const uint64_t alignment = channelBlock == 8 && dtype == ge::DT_FLOAT ? 8 : 16;
                const uint64_t inputPitch = (maxCols + alignment - 1) / alignment * alignment;
                tileH = outputCapacity / outputPitch;
                // The index buffer stages one 32B output tail per channel/row.
                const uint64_t storeBlock = dtype == ge::DT_FLOAT ? 8 : 16;
                if (maxWidth % storeBlock != 0)
                    tileH = std::min<uint64_t>(tileH, inputCapacity / 8);
                while (tileH &&
                       ((tileH + p.kh - 2 + (tightBounds ? 0 : p.sh - 1)) / p.sh + 1) * inputPitch > inputCapacity)
                    --tileH;
                if (tileH || tileW == 64)
                    break;
                tileW /= 2;
            } while (true);
            return TileChoice{tileW, tileH, cuts};
        };
        auto chosen = chooseTile(8192 / channelBlock, 12288 / channelBlock);
        uint64_t layout = 0;
        const bool sparseC8 = channelBlock == 8 && p.sh > 1 && p.sw > 1;
        const bool denseC8 = channelBlock == 8 && p.sh == 1 && p.sw == 1 && p.kh <= 3 && p.kw <= 3 &&
                             p.hiDim * p.wiDim >= 65536;
        if (sparseC8 || denseC8) {
            auto candidate = sparseC8 ? chooseTile(6144 / channelBlock, 16384 / channelBlock) :
                                        chooseTile(10240 / channelBlock, 8192 / channelBlock);
            // A wide absorbed tail can make the smaller input buffer slower.
            // Change layout only when the actual number of output tiles falls.
            if (candidate.h && (!chosen.h || ((p.hiDim + candidate.h - 1) / candidate.h) * candidate.cuts <
                                                 ((p.hiDim + chosen.h - 1) / chosen.h) * chosen.cuts)) {
                chosen = candidate;
                layout = sparseC8 ? 1 : 2;
            }
        }
        if (sparseC8 && dtype == ge::DT_FLOAT) {
            auto candidate = chooseTile(4096 / channelBlock, 20480 / channelBlock);
            if (candidate.h && (!chosen.h || ((p.hiDim + candidate.h - 1) / candidate.h) * candidate.cuts <
                                                 ((p.hiDim + chosen.h - 1) / chosen.h) * chosen.cuts)) {
                chosen = candidate;
                layout = 3;
            }
        }
        // An interval of H+KH-1 integer origins contains at most ceil((H+KH-1)/SH) grid points.
        if (sparseC8 && dtype == ge::DT_FLOAT &&
            ((p.kh == 3 && p.kw == 5 && p.sh == 2 && p.sw == 3 && p.hiDim * p.wiDim >= 65536) ||
             ((p.kh == 5 || p.kh == 7) && p.kw == 3 && p.sh == 4 && p.sw == 2))) {
            auto candidate = chooseTile(4608 / channelBlock, 20480 / channelBlock, true);
            if (candidate.h && ((p.hiDim + candidate.h - 1) / candidate.h) * candidate.cuts <
                                   ((p.hiDim + chosen.h - 1) / chosen.h) * chosen.cuts) {
                chosen = candidate;
                layout = 4;
            }
        }
        // FP32 K3/S2: use the exact integer-origin bound and 17K output layout.
        // 4*6144*4 + 2*17408*4 + 6144/8 + 768*4 + 192 = 241600B.
        if (sparseC8 && dtype == ge::DT_FLOAT && p.kh == 3 && p.kw == 3 && p.sh == 2 && p.sw == 2) {
            auto candidate = chooseTile(6144 / channelBlock, 17408 / channelBlock, true);
            if (candidate.h && (!chosen.h || ((p.hiDim + candidate.h - 1) / candidate.h) * candidate.cuts <
                                                 ((p.hiDim + chosen.h - 1) / chosen.h) * chosen.cuts)) {
                chosen = candidate;
                layout = 5;
            }
        }
        // FP16 K4/S3: shrink planar input staging and clear/cast it in one call.
        // Preserve fixed per-channel strides; no per-channel small Cast calls.
        // gp is sized for the larger of FP32 input and FP16 output lifetimes.
        if (sparseC8 && dtype == ge::DT_FLOAT16 && p.kh == 4 && p.kw == 4 && p.sh == 3 && p.sw == 3) {
            auto candidate = chooseTile(4096 / channelBlock, 19200 / channelBlock, true);
            if (candidate.h && (!chosen.h || ((p.hiDim + candidate.h - 1) / candidate.h) * candidate.cuts <
                                                 ((p.hiDim + chosen.h - 1) / chosen.h) * chosen.cuts)) {
                chosen = candidate;
                layout = 6;
            }
            candidate = chooseTile(3072 / channelBlock, 20480 / channelBlock, true);
            if (candidate.h && (!chosen.h || ((p.hiDim + candidate.h - 1) / candidate.h) * candidate.cuts <
                                                 ((p.hiDim + chosen.h - 1) / chosen.h) * chosen.cuts)) {
                chosen = candidate;
                layout = 7;
            }
        }
        // Input staging and planar output have disjoint lifetimes. Share them,
        // retaining a separate 8-channel x 32-row x 32-byte tail staging area.
        // UB = 114688 + 114688 + 8192 + 896 + 3584 + 192 = 242240B.
        if (sparseC8 && dtype == ge::DT_FLOAT &&
            ((p.kh == 3 && p.kw == 3 && p.sh == 2 && p.sw == 2) ||
             ((p.kh == 5 || p.kh == 7) && p.kw == 3 && p.sh == 4 && p.sw == 2))) {
            auto candidate = chooseTile(7168 / channelBlock, 28672 / channelBlock, true);
            if (candidate.h && candidate.h <= 32 &&
                (!chosen.h || ((p.hiDim + candidate.h - 1) / candidate.h) * candidate.cuts <
                                  ((p.hiDim + chosen.h - 1) / chosen.h) * chosen.cuts)) {
                chosen = candidate;
                layout = 8;
            }
        }
        // Half output conversion reuses the dead interleaved FP32 accumulator.
        // Shared planar output and input stages need max(4*6144*4,28672*4).
        // UB = 114688 + 114688 + 8192 + 768 + 3072 + 192 = 241600B.
        if (sparseC8 && dtype == ge::DT_FLOAT16 && p.wiDim % 16 != 0 && p.kh == 4 && p.kw == 4 && p.sh == 3 &&
            p.sw == 3) {
            auto candidate = chooseTile(6144 / channelBlock, 28672 / channelBlock, true);
            if (candidate.h && candidate.h <= 32 &&
                (!chosen.h || ((p.hiDim + candidate.h - 1) / candidate.h) * candidate.cuts <
                                  ((p.hiDim + chosen.h - 1) / chosen.h) * chosen.cuts)) {
                chosen = candidate;
                layout = 9;
            }
        }
        // Rebalance shared staging for K3/S2: seven padded input rows and
        // twelve 272-position output rows fit together in 244768 bytes.
        if (sparseC8 && dtype == ge::DT_FLOAT && p.kh == 3 && p.kw == 3 && p.sh == 2 && p.sw == 2) {
            auto candidate = chooseTile(7936 / channelBlock, 26112 / channelBlock, true);
            if (candidate.h && candidate.h <= 32 &&
                (!chosen.h || ((p.hiDim + candidate.h - 1) / candidate.h) * candidate.cuts <
                                  ((p.hiDim + chosen.h - 1) / chosen.h) * chosen.cuts)) {
                chosen = candidate;
                layout = 10;
            }
        }
        // Reuse dead buffers for output tails and bound the ramp to 192 positions.
        // Shared planar storage dominates UB; smaller input stages reduce clear/cast work.
        if (sparseC8 && p.kw == 3 && p.sh == 4 && p.sw == 2 && (p.kh == 5 || p.kh == 7) && dtype == ge::DT_FLOAT) {
            auto candidate = chooseTile(5632 / channelBlock, 30464 / channelBlock, true);
            const uint64_t width = p.wiDim - (candidate.cuts - 1) * candidate.w;
            const uint64_t inputPitch = (((width + 1) / 2 + 1 + 7) / 8) * 8;
            if (candidate.h && candidate.h <= 32 && inputPitch <= 192) {
                chosen = candidate;
                layout = 13;
            }
        }
        if (sparseC8 && dtype == ge::DT_FLOAT16 && p.wiDim % 16 != 0 && p.kh == 4 && p.kw == 4 && p.sh == 3 &&
            p.sw == 3) {
            auto candidate = chooseTile(4608 / channelBlock, 30464 / channelBlock, true);
            const uint64_t width = p.wiDim - (candidate.cuts - 1) * candidate.w;
            const uint64_t inputPitch = (((width + 2) / 3 + 1 + 15) / 16) * 16;
            if (candidate.h && candidate.h <= 32 && inputPitch <= 192) {
                chosen = candidate;
                layout = 14;
            }
        }
        // K7/S4 full-width computation reduces column-cut Add/DMA setup calls.
        // It retains ordinary row stores (no packing/Gather). UB is exactly 245760B.
        if (sparseC8 && dtype == ge::DT_FLOAT && p.kh == 7 && p.kw == 3 && p.sh == 4 && p.sw == 2 && p.wiDim > 256) {
            auto candidate = chooseTile(6400 / channelBlock, 30464 / channelBlock, true, p.wiDim);
            const uint64_t inputPitch = (((p.wiDim + 1) / 2 + 1 + 7) / 8) * 8;
            if (candidate.h && candidate.h <= 32 && candidate.cuts == 1 && inputPitch <= 264) {
                chosen = candidate;
                layout = 15;
            }
        }
        const uint64_t tileW = chosen.w, tileH = chosen.h, cuts = chosen.cuts;
        // Store requires at least one 32-byte block, including overlapping tails.
        const uint64_t minVectorWidth = dtype == ge::DT_FLOAT ? 8 : 16;
        const bool vectorFits = p.wiDim >= minVectorWidth && p.kw <= 16 && p.sw <= 127 && tileH > 0 &&
                                p.kh * p.wiDim + p.kw < (1 << 24) && !(p.kh == 1 && p.kw == 1) && ub >= 245760;
        if (vectorFits) {
            p.totalCnt = ((p.ncDim + channelBlock - 1) / channelBlock) * ((p.hiDim + tileH - 1) / tileH) * cuts;
            p.usedCoreNum = std::min<uint64_t>(cores, p.totalCnt);
            p.baseNc = channelBlock;
            p.baseHo = tileH;
            p.baseWo = tileW;
            SetBaseTilingData();
            tilingData.set_totalUBSize(245760);
            const bool cache5x5 = dtype == ge::DT_FLOAT && layout == 3 && p.kh == 5 && p.kw == 5 && p.sh == 4 &&
                                  p.sw == 4;
            const bool cache3x5 = dtype == ge::DT_FLOAT && layout == 1 && p.kh == 3 && p.kw == 5 && p.sh == 2 &&
                                  p.sw == 3;
            context_->SetTilingKey(
                layout == 15 ? 20071 :
                layout == 13 ? (p.kh == 5 ? 20073 : 20069) :
                layout == 14 ? 20068 :
                layout == 10 ? 20063 :
                layout == 9  ? 20062 :
                layout == 8  ? 20061 :
                layout == 6  ? 20056 :
                layout == 7  ? 20058 :
                layout == 5  ? 20055 :
                layout == 4  ? ((p.kh == 5 && p.kw == 3 && p.sh == 4 && p.sw == 2) ?
                                    20057 :
                                    ((p.kh == 7 && p.kw == 3 && p.sh == 4 && p.sw == 2) ? 20059 : 20053)) :
                               (cache5x5 ? 20047 :
                                           (cache3x5 ? 20049 :
                                                       (layout ? (dtype == ge::DT_FLOAT16 ? 20032 : 20033) + 2 * layout :
                                                                 (dtype == ge::DT_FLOAT16 ? 20030 : 20031) +
                                                                    (channelBlock == 8 ? 2 : 0)))));
            return GetWorkspaceSize();
        }
        // The last tile absorbs a remainder, so a short tail never belongs to
        // another core. Maximum tile is 8191 elements; total UB < 96KiB.
        constexpr uint64_t tile = 4096;
        const uint64_t total = p.ncDim * p.hiDim * p.wiDim;
        p.usedCoreNum = std::min(cores, std::max<uint64_t>(1, total / tile));
        p.totalCnt = std::max<uint64_t>(1, total / tile);
        p.baseWo = tile;
        SetBaseTilingData();
        tilingData.set_totalUBSize(98304);
        tilingData.set_baseWo(tile);
        tilingData.set_totalCnt(p.totalCnt);
        context_->SetTilingKey(dtype == ge::DT_FLOAT16 ? 20020 : 20021);
        return GetWorkspaceSize();
    }
};

ge::graphStatus TilingMaxPool2dWithMaskBackward310P(gert::TilingContext* context) { return Tiling310P(context).Run(); }
} // namespace optiling
