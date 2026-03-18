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
 * \file add_rms_norm_dynamic_mx_quant_tiling_arch35.cpp
 * \brief Tiling implementation: selects full-load vs recompute mode and one of 12 TilingKeys.
 */
#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_ADD_RMS_NORM_DYNAMIC_MX_QUANT_ARCH35_H_
#define OPS_BUILT_IN_OP_TILING_RUNTIME_ADD_RMS_NORM_DYNAMIC_MX_QUANT_ARCH35_H_

#include <iostream>
#include <algorithm>
#include "register/op_impl_registry.h"
#include "add_rms_norm_dynamic_mx_quant_tiling.h"
#include "op_common/op_host/util/platform_util.h"

namespace optiling {

constexpr uint32_t ULONG_BIT_LEN = 64;
constexpr uint32_t FLOAT_BLOCK_ALIGN_NUM = 8;
constexpr uint32_t FLOAT_PER_REPEAT = 64;
constexpr uint32_t BYTE_SIZE_2_BLOCK_ALIGN_NUM = 16;
constexpr uint32_t FLOAT_BYTE_SIZE = 4;
constexpr uint32_t DOUBLE_BUFFER_NUM = 2;
constexpr uint32_t NUM_2 = 2;
constexpr uint32_t UB_RESERVE_BYTES = 5120; // 5KB for rstd, work buffers

template <typename T>
auto CeilDiv(T x, T y) -> T
{
    return y == 0 ? x : (x + y - 1) / y;
}

template <typename T>
auto CeilAlign(T x, T y) -> T
{
    return CeilDiv(x, y) * y;
}

// Determine the TilingKey based on dst_type, scale_alg, and full_load/recompute mode
static uint32_t SelectTilingKey(int64_t dstType, int64_t scaleAlg, bool isFullLoad)
{
    uint32_t baseKey = isFullLoad ? 1000 : 2000;

    if (dstType == DT_FP4_E2M1) {
        return baseKey + 0;    // 1000 or 2000
    } else if (dstType == DT_FP4_E1M2) {
        return baseKey + 1;    // 1001 or 2001
    } else if (dstType == DT_FP8_E4M3FN) {
        if (scaleAlg == 1) {
            return baseKey + 4;  // 1004 or 2004
        }
        return baseKey + 2;      // 1002 or 2002
    } else {
        // DT_FP8_E5M2
        if (scaleAlg == 1) {
            return baseKey + 5;  // 1005 or 2005
        }
        return baseKey + 3;      // 1003 or 2003
    }
}

static ge::graphStatus TilingAddRmsNormDynamicMxQuant(gert::TilingContext* context)
{
    OP_LOGD(context, "TilingAddRmsNormDynamicMxQuant enter");

    // Get platform info
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t numCore = ascendcPlatform.GetCoreNumAiv();
    uint64_t ubSize;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    uint64_t ubBlockSize = Ops::Base::GetUbBlockSize(context);
    uint64_t vRegSize = Ops::Base::GetVRegSize(context);
    uint64_t vlfp32 = vRegSize / sizeof(float);

    // Get shapes
    const gert::Shape xShape = context->GetInputShape(X1_INDEX)->GetStorageShape();
    const gert::Shape gammaShape = context->GetInputShape(GAMMA_INDEX)->GetStorageShape();

    // Detect optional beta input
    bool hasBeta = (context->GetInputShape(BETA_INDEX) != nullptr);

    // Detect optional rstd output via output_rstd attr
    const bool* outputRstdPtr = context->GetAttrs()->GetBool(OUTPUT_RSTD_ATTR_INDEX);
    bool hasRstd = (outputRstdPtr != nullptr) ? *outputRstdPtr : false;

    // Get attrs
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const float* epsilon = attrs->GetFloat(EPS_ATTR_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, epsilon);
    const int64_t* dstTypePtr = attrs->GetInt(DST_TYPE_ATTR_INDEX);
    int64_t dstType = (dstTypePtr != nullptr) ? *dstTypePtr : DT_FP4_E2M1;
    const int64_t* scaleAlgPtr = attrs->GetInt(SCALE_ALG_ATTR_INDEX);
    int64_t scaleAlg = (scaleAlgPtr != nullptr) ? *scaleAlgPtr : 0;

    // Read round_mode attr (string -> int conversion)
    const char* roundModeStr = attrs->GetAttrPointer<char>(ROUND_MODE_ATTR_INDEX);
    int64_t roundMode = ROUND_MODE_RINT;  // default
    if (roundModeStr != nullptr) {
        std::string rmStr(roundModeStr);
        if (rmStr == "floor") {
            roundMode = ROUND_MODE_FLOOR;
        } else if (rmStr == "round") {
            roundMode = ROUND_MODE_ROUND;
        }
    }

    // Validate round_mode: Ascend950 vcvt f32->f8 only supports ROUND_R (rint)
    bool isFp8 = (dstType == DT_FP8_E4M3FN || dstType == DT_FP8_E5M2);
    if (isFp8 && roundMode != ROUND_MODE_RINT) {
        OP_LOGE(context, "FP8 output only supports round_mode='rint' on Ascend950 "
            "(hardware vcvt f32->f8 constraint). Got round_mode=%ld.", roundMode);
        return ge::GRAPH_FAILED;
    }

    // Determine if FP4
    bool isFp4 = (dstType == DT_FP4_E2M1 || dstType == DT_FP4_E1M2);

    // Compute numRow and numCol
    uint64_t numCol = gammaShape.GetShapeSize();
    float avgFactor = (numCol == 0U) ? 0.0f : 1.0f / static_cast<float>(numCol);
    size_t xDimNum = xShape.GetDimNum();
    size_t gammaDimNum = gammaShape.GetDimNum();
    uint64_t numRow = 1;
    for (size_t i = 0; i < xDimNum - gammaDimNum; i++) {
        numRow *= xShape.GetDim(i);
    }

    // Get input dtype size
    auto dataType = context->GetInputDesc(0)->GetDataType();
    uint32_t curElementByte = (dataType == ge::DT_FLOAT) ? 4 : 2;

    // Scale dimensions
    uint64_t scaleNum = CeilDiv(numCol, static_cast<uint64_t>(MX_BLOCK_SIZE));
    uint64_t scaleNumAlign = CeilAlign(scaleNum, static_cast<uint64_t>(2));

    // Column alignment (32B boundary)
    uint64_t numColAlign = CeilDiv(numCol * curElementByte, ubBlockSize) * ubBlockSize / curElementByte;

    // Binary-add quotient
    uint64_t binAddQuotient = numColAlign == 0 ? 1 : (1UL << (ULONG_BIT_LEN - 1 - __builtin_clzl(numColAlign)));
    binAddQuotient = (binAddQuotient == numColAlign) ? binAddQuotient / NUM_2 : binAddQuotient;
    uint64_t ubfp32 = ubBlockSize / sizeof(float);
    uint64_t binAddBufferOneline = CeilAlign((binAddQuotient + vlfp32 - 1) / vlfp32, ubfp32);

    // Core distribution
    // When hasRstd, each core's rstd GM region must be >= 32 bytes (BLOCK_SIZE) apart,
    // because DataCopyPad writes a minimum of 32 bytes. With rstd being float32 (4 bytes/row),
    // blockFactor must be >= 8 to avoid adjacent blocks' DMA writes overlapping.
    uint32_t effectiveNumCore = numCore;
    if (hasRstd && numRow < static_cast<uint64_t>(numCore) * 8) {
        effectiveNumCore = std::max(static_cast<uint32_t>(numRow / 8), 1U);
    }
    uint64_t blockFactor = CeilDiv(numRow, static_cast<uint64_t>(effectiveNumCore));
    uint32_t useCoreNum = static_cast<uint32_t>(CeilDiv(numRow, blockFactor));
    context->SetBlockDim(useCoreNum);

    // Workspace
    size_t sysWorkspaceSize = 16UL * 1024UL * 1024UL;
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 256 + sysWorkspaceSize;

    // Compute full-load UB requirement per row
    uint64_t binaryAddElemtMaxLen = vlfp32 * vlfp32 * NUM_2 * NUM_2;

    uint64_t flMxscaleBufSize = CeilAlign(scaleNumAlign, ubBlockSize);
    // VF functions use POST_MODE_UPDATE DataCopy writing vlForT elements (= vRegSize bytes) per loop.
    // With scaleLoopNum loops, total write = scaleLoopNum * vRegSize. Size buffers accordingly
    // to prevent overflow when scaleNumAlign > vlForT (i.e., numCol > 4096).
    uint64_t vlForNormT_host = vRegSize / 2;  // NormT is always 2 bytes (half or bf16)
    uint64_t flScaleLoopNum = CeilDiv(scaleNumAlign, vlForNormT_host);
    uint64_t flMaxExpBufSize = flScaleLoopNum * vRegSize;
    uint64_t flInvScaleBufSize = flScaleLoopNum * vRegSize;

    // FP4 output: y UB stride per row.
    // The kernel's vfComputeDataFP4 writes dataLoopNum*2*OUT_ELE_NUM_ONE_BLK bytes per row via
    // DIST_PACK4_B32 (minimum 2*64=128 bytes). normOut is always bf16, so vlForBF16=vRegSize/2.
    // For small numCol (e.g., 96 -> nominal 48 bytes), the actual write exceeds numColAlign/2,
    // so use the larger value to avoid UB overflow in rowFactor computation.
    constexpr uint64_t OUT_ELE_NUM_ONE_BLK_HOST = 64;
    uint64_t vlForBF16_host = vRegSize / 2; // bfloat16_t is 2 bytes
    uint64_t dataLoopNum_host = CeilDiv(numCol, vlForBF16_host * 2);
    uint64_t fp4WriteStride_host = dataLoopNum_host * 2 * OUT_ELE_NUM_ONE_BLK_HOST;
    uint64_t fp4NominalStride_host = numColAlign / 2;
    uint64_t fp8WriteStride_host = dataLoopNum_host * 4 * OUT_ELE_NUM_ONE_BLK_HOST; // FP8: 4 calls×64B/loop
    uint64_t yBytesPerRow = isFp4 ? (fp4WriteStride_host > fp4NominalStride_host ? fp4WriteStride_host : fp4NominalStride_host)
                                   : fp8WriteStride_host;

    // Per-row cost (buffers multiplied by rowFactor):
    uint64_t fullLoadPerRow =
        numColAlign * curElementByte * DOUBLE_BUFFER_NUM +     // x1
        numColAlign * curElementByte * DOUBLE_BUFFER_NUM +     // x2
        numColAlign * curElementByte * DOUBLE_BUFFER_NUM +     // xOut
        yBytesPerRow * DOUBLE_BUFFER_NUM +                     // y (fp4 or fp8)
        flMxscaleBufSize * DOUBLE_BUFFER_NUM +                  // mxscale (block-aligned)
        numColAlign * sizeof(float) +                          // fp32 intermediate
        std::max(numColAlign, vRegSize / 2 * 2) * 2 +          // normOut (always bf16, sized for VF DIST_DINTLV_B16 read stride)
        sizeof(float);                                         // rstd per row

    // Fixed cost (allocated once, not per rowFactor):
    uint64_t fullLoadFixedCost =
        numColAlign * curElementByte +                         // gamma (single buffer)
        (hasBeta ? numColAlign * curElementByte : 0) +         // beta (single buffer, optional)
        flMaxExpBufSize +                                      // maxExp
        flInvScaleBufSize;                                     // invScale

    int64_t ubAvail = static_cast<int64_t>(ubSize) - UB_RESERVE_BYTES;
    uint64_t rowFactor = 0;
    if (ubAvail > 0 && numColAlign <= binaryAddElemtMaxLen) {
        int64_t ubForRows = ubAvail - static_cast<int64_t>(fullLoadFixedCost);
        if (ubForRows > 0 && fullLoadPerRow > 0) {
            rowFactor = static_cast<uint64_t>(ubForRows) / fullLoadPerRow;
        }
    }

    if (rowFactor >= 1) {
        // Full-load mode
        rowFactor = std::min(rowFactor, blockFactor);

        AddRmsNormDynamicMxQuantFullLoadTilingData tiling;
        tiling.set_numRow(numRow);
        tiling.set_numCol(numCol);
        tiling.set_numColAlign(numColAlign);
        tiling.set_blockFactor(blockFactor);
        tiling.set_rowFactor(rowFactor);
        tiling.set_binAddQuotient(binAddQuotient);
        tiling.set_scaleNum(scaleNum);
        tiling.set_scaleNumAlign(scaleNumAlign);
        tiling.set_epsilon(*epsilon);
        tiling.set_avgFactor(avgFactor);
        tiling.set_dstType(dstType);
        tiling.set_scaleAlg(scaleAlg);
        tiling.set_isFp4(isFp4 ? 1 : 0);
        tiling.set_roundMode(roundMode);
        tiling.set_hasBeta(hasBeta ? 1 : 0);
        tiling.set_hasRstd(hasRstd ? 1 : 0);

        uint32_t tilingKey = SelectTilingKey(dstType, scaleAlg, true);

        OP_LOGI(context,
            "FullLoad: numRow=%lu, numCol=%lu, numColAlign=%lu, blockFactor=%lu, "
            "rowFactor=%lu, binAddQuotient=%lu, scaleNum=%lu, scaleNumAlign=%lu, "
            "epsilon=%f, avgFactor=%f, dstType=%ld, scaleAlg=%ld, isFp4=%u, tilingKey=%u",
            numRow, numCol, numColAlign, blockFactor,
            rowFactor, binAddQuotient, scaleNum, scaleNumAlign,
            *epsilon, avgFactor, dstType, scaleAlg, isFp4 ? 1U : 0U, tilingKey);

        tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
        context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
        context->SetTilingKey(tilingKey);
    } else {
        // Recompute mode: split along column dimension
        // Compute baseN: max columns per UB tile, must be multiple of MX_BLOCK_SIZE=32
        uint64_t baseN = 64; // start from minimum
        uint64_t baseNAlign;
        while (true) {
            uint64_t nextBaseN = baseN * 2;
            baseNAlign = CeilDiv(nextBaseN * curElementByte, ubBlockSize) * ubBlockSize / curElementByte;
            uint64_t baseScaleNum = CeilDiv(nextBaseN, static_cast<uint64_t>(MX_BLOCK_SIZE));
            uint64_t baseScaleAlign = CeilAlign(baseScaleNum, static_cast<uint64_t>(2));

            uint64_t mxscaleBufSize = CeilAlign(baseScaleAlign, ubBlockSize);
            uint64_t rcVlForNormT = vRegSize / 2;
            uint64_t rcScaleLoopNum = CeilDiv(baseScaleAlign, rcVlForNormT);
            uint64_t maxExpBufSize = rcScaleLoopNum * vRegSize;
            uint64_t invScaleBufSize = rcScaleLoopNum * vRegSize;

            // FP4 output: actual y UB bytes per tile (accounting for DIST_PACK4_B32 minimum write).
            // normOut is always bf16, so vlForBF16=vRegSize/2.
            uint64_t vlForBF16_r = vRegSize / 2;
            uint64_t dataLoopNum_r = CeilDiv(nextBaseN, vlForBF16_r * 2);
            uint64_t yTileBufSize;
            if (isFp4) {
                uint64_t fp4WriteStride_r = dataLoopNum_r * 2 * OUT_ELE_NUM_ONE_BLK_HOST;
                uint64_t fp4NominalStride_r = baseNAlign / 2;
                yTileBufSize = fp4WriteStride_r > fp4NominalStride_r ? fp4WriteStride_r : fp4NominalStride_r;
            } else {
                // FP8: vfComputeDataFP8 writes 4 DataCopy calls × 64B per loop = 256B/loop
                yTileBufSize = dataLoopNum_r * 4 * OUT_ELE_NUM_ONE_BLK_HOST;
            }

            uint64_t neededUb =
                baseNAlign * curElementByte * DOUBLE_BUFFER_NUM * 2 + // x1+x2 double buffer
                baseNAlign * curElementByte * DOUBLE_BUFFER_NUM * 2 + // x1_fold+x2_fold double buffer (pass 1)
                baseNAlign * curElementByte * DOUBLE_BUFFER_NUM +     // gamma double buffer
                (hasBeta ? baseNAlign * curElementByte * DOUBLE_BUFFER_NUM : 0) + // beta double buffer (optional)
                baseNAlign * curElementByte * DOUBLE_BUFFER_NUM +     // xOut double buffer
                yTileBufSize * DOUBLE_BUFFER_NUM +                    // y fp4/fp8 double buffer
                mxscaleBufSize * DOUBLE_BUFFER_NUM +                   // mxscale double buffer (block-aligned)
                baseNAlign * sizeof(float) +                          // fp32 intermediate
                std::max(baseNAlign, vRegSize / 2 * 2) * 2 +         // normOut (always bf16, sized for VF read stride)
                maxExpBufSize +                                       // maxExp (block-aligned)
                invScaleBufSize +                                     // invScale (block-aligned)
                UB_RESERVE_BYTES;                                     // rstd + cache + binAdd work

            if (neededUb > static_cast<uint64_t>(ubAvail) || nextBaseN > numCol) {
                break;
            }
            baseN = nextBaseN;
        }

        // Ensure baseN is multiple of MX_BLOCK_SIZE
        baseN = (baseN / MX_BLOCK_SIZE) * MX_BLOCK_SIZE;
        if (baseN < MX_BLOCK_SIZE) {
            baseN = MX_BLOCK_SIZE;
        }

        baseNAlign = CeilDiv(baseN * curElementByte, ubBlockSize) * ubBlockSize / curElementByte;

        uint64_t nUbLoops = CeilDiv(numCol, baseN);

        // Recompute binary-add for baseN
        uint64_t recomputeBinAdd = baseNAlign == 0 ? 1 : (1UL << (ULONG_BIT_LEN - 1 - __builtin_clzl(baseNAlign)));
        recomputeBinAdd = (recomputeBinAdd == baseNAlign) ? recomputeBinAdd / NUM_2 : recomputeBinAdd;

        // PowerSplit for UB-inter binary accumulation
        uint64_t powerSplit = 1;
        while (powerSplit * 2 <= nUbLoops) {
            powerSplit *= 2;
        }

        // Inter-tile fold: tiles [0, powerSplit) each fold with tile [powerSplit, nUbLoops)
        uint64_t totalFoldPartners = nUbLoops - powerSplit;
        uint64_t lastTileCols = numCol - (nUbLoops - 1) * baseN;
        uint64_t foldTail = 0;
        uint64_t mainFoldCount = totalFoldPartners;
        if (totalFoldPartners > 0 && lastTileCols < baseN) {
            mainFoldCount = totalFoldPartners - 1;
            foldTail = lastTileCols;
        }

        // Core distribution (same rstd alignment constraint as FullLoad path)
        uint32_t recomputeNumCore = numCore;
        if (hasRstd && numRow < static_cast<uint64_t>(numCore) * 8) {
            recomputeNumCore = std::max(static_cast<uint32_t>(numRow / 8), 1U);
        }
        uint64_t mPerCore = CeilDiv(numRow, static_cast<uint64_t>(recomputeNumCore));
        uint64_t mLastCore = numRow - (recomputeNumCore - 1) * mPerCore;
        if (mLastCore > mPerCore) {
            mLastCore = mPerCore;
        }

        AddRmsNormDynamicMxQuantRecomputeTilingData tiling;
        tiling.set_numM(numRow);
        tiling.set_numN(numCol);
        tiling.set_baseM(1);
        tiling.set_baseN(baseN);
        tiling.set_mPerCore(mPerCore);
        tiling.set_mLastCore(mLastCore);
        tiling.set_nUbLoops(nUbLoops);
        tiling.set_binAddQuotient(recomputeBinAdd);
        tiling.set_powerSplit(powerSplit);
        tiling.set_powerSplitLog2(static_cast<uint64_t>(__builtin_ctzl(powerSplit)));
        tiling.set_mainFoldCount(mainFoldCount);
        tiling.set_foldTail(foldTail);
        tiling.set_scaleNum(scaleNum);
        tiling.set_scaleNumAlign(scaleNumAlign);
        tiling.set_epsilon(*epsilon);
        tiling.set_avgFactor(avgFactor);
        tiling.set_dstType(dstType);
        tiling.set_scaleAlg(scaleAlg);
        tiling.set_isFp4(isFp4 ? 1 : 0);
        tiling.set_roundMode(roundMode);
        tiling.set_hasBeta(hasBeta ? 1 : 0);
        tiling.set_hasRstd(hasRstd ? 1 : 0);

        uint32_t tilingKey = SelectTilingKey(dstType, scaleAlg, false);

        OP_LOGI(context,
            "Recompute: numM=%lu, numN=%lu, baseN=%lu, mPerCore=%lu, mLastCore=%lu, "
            "nUbLoops=%lu, binAddQuotient=%lu, powerSplit=%lu, mainFoldCount=%lu, "
            "foldTail=%lu, scaleNum=%lu, scaleNumAlign=%lu, epsilon=%f, avgFactor=%f, "
            "dstType=%ld, scaleAlg=%ld, isFp4=%u, tilingKey=%u",
            numRow, numCol, baseN, mPerCore, mLastCore,
            nUbLoops, recomputeBinAdd, powerSplit, mainFoldCount,
            foldTail, scaleNum, scaleNumAlign, *epsilon, avgFactor,
            dstType, scaleAlg, isFp4 ? 1U : 0U, tilingKey);

        tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
        context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
        context->SetTilingKey(tilingKey);
    }

    OP_LOGD(context, "TilingAddRmsNormDynamicMxQuant done");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepare4AddRmsNormDynamicMxQuant(gert::TilingParseContext* context)
{
    OP_LOGD(context->GetNodeName(), "TilingPrepare4AddRmsNormDynamicMxQuant entering.");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(AddRmsNormDynamicMxQuant)
    .Tiling(TilingAddRmsNormDynamicMxQuant)
    .TilingParse<AddRmsNormDynamicMxQuantCompileInfo>(TilingPrepare4AddRmsNormDynamicMxQuant);

} // namespace optiling

#endif // OPS_BUILT_IN_OP_TILING_RUNTIME_ADD_RMS_NORM_DYNAMIC_MX_QUANT_ARCH35_H_
