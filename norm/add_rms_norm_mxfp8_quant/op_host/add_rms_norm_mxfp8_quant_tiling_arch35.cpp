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
 * \file add_rms_norm_mxfp8_quant_tiling_arch35.cpp
 * \brief
 */
#include <iostream>
#include <algorithm>
#include "register/op_impl_registry.h"
#include "add_rms_norm_mxfp8_quant_tiling.h"
#include "tiling_base/tiling_util.h"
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

static ge::graphStatus TilingAddRmsNormMxfp8Quant(gert::TilingContext* context)
{
    OP_LOGD(context, "TilingAddRmsNormMxfp8Quant enter");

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

    // Get attrs
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const float* epsilon = attrs->GetFloat(EPS_ATTR_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, epsilon);
    const int64_t* dstTypePtr = attrs->GetInt(DST_TYPE_ATTR_INDEX);
    int64_t dstType = (dstTypePtr != nullptr) ? *dstTypePtr : static_cast<int64_t>(ge::DT_FLOAT8_E4M3FN);
    bool isE4M3 = (dstType == static_cast<int64_t>(ge::DT_FLOAT8_E4M3FN));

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
    uint64_t blockFactor = CeilDiv(numRow, static_cast<uint64_t>(numCore));
    uint32_t useCoreNum = static_cast<uint32_t>(CeilDiv(numRow, blockFactor));
    context->SetBlockDim(useCoreNum);

    // Workspace
    size_t sysWorkspaceSize = 16UL * 1024UL * 1024UL;
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 256 + sysWorkspaceSize;

    // Compute full-load UB requirement per row:
    // x1_buf(T,double) + x2_buf(T,double) + gamma_buf(T,single) +
    // xOut_buf(T,double) + y_buf(fp8,double) + yScale_buf(e8m0,double) +
    // fp32_buf(float) + normOut_buf(T) + maxExp_buf(uint16) + invScale_buf(uint16) +
    // rstd + binAdd work
    uint64_t binaryAddElemtMaxLen = vlfp32 * vlfp32 * NUM_2 * NUM_2;

    uint64_t flYScaleBufSize = CeilAlign(scaleNumAlign, ubBlockSize);
    uint64_t flMaxExpBufSize = CeilAlign(scaleNumAlign * sizeof(uint16_t), ubBlockSize);
    uint64_t flInvScaleBufSize = CeilAlign(scaleNumAlign * sizeof(uint16_t), ubBlockSize);

    // Per-row cost (buffers multiplied by rowFactor):
    uint64_t fullLoadPerRow =
        numColAlign * curElementByte * DOUBLE_BUFFER_NUM +     // x1
        numColAlign * curElementByte * DOUBLE_BUFFER_NUM +     // x2
        numColAlign * curElementByte * DOUBLE_BUFFER_NUM +     // xOut
        numColAlign * 1 * DOUBLE_BUFFER_NUM +                  // y (fp8, 1 byte)
        flYScaleBufSize * DOUBLE_BUFFER_NUM +                  // yScale (block-aligned)
        numColAlign * sizeof(float) +                          // fp32 intermediate
        numColAlign * curElementByte +                         // normOut (T)
        sizeof(float);                                         // rstd per row

    // Fixed cost (allocated once, not per rowFactor):
    uint64_t fullLoadFixedCost =
        numColAlign * curElementByte +                         // gamma (single buffer)
        flMaxExpBufSize +                                      // maxExp (block-aligned)
        flInvScaleBufSize +                                    // invScale (block-aligned)
        binAddBufferOneline * sizeof(float);                   // binAdd work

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

        AddRmsNormMxfp8QuantFullLoadTilingData tiling;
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

        OP_LOGI(context,
            "FullLoad: numRow=%lu, numCol=%lu, numColAlign=%lu, blockFactor=%lu, "
            "rowFactor=%lu, binAddQuotient=%lu, scaleNum=%lu, scaleNumAlign=%lu, "
            "epsilon=%f, avgFactor=%f, dstType=%ld",
            numRow, numCol, numColAlign, blockFactor,
            rowFactor, binAddQuotient, scaleNum, scaleNumAlign,
            *epsilon, avgFactor, dstType);

        tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
        context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
        context->SetTilingKey(isE4M3 ? TILING_KEY_FULL_LOAD_E4M3 : TILING_KEY_FULL_LOAD_E5M2);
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

            uint64_t yScaleBufSize = CeilAlign(baseScaleAlign, ubBlockSize);
            uint64_t maxExpBufSize = CeilAlign(baseScaleAlign * sizeof(uint16_t), ubBlockSize);
            uint64_t invScaleBufSize = CeilAlign(baseScaleAlign * sizeof(uint16_t), ubBlockSize);

            uint64_t neededUb =
                baseNAlign * curElementByte * DOUBLE_BUFFER_NUM * 2 + // x1+x2 double buffer
                baseNAlign * curElementByte * DOUBLE_BUFFER_NUM * 2 + // x1_fold+x2_fold double buffer (pass 1)
                baseNAlign * curElementByte * DOUBLE_BUFFER_NUM +     // gamma double buffer
                baseNAlign * curElementByte * DOUBLE_BUFFER_NUM +     // xOut double buffer
                baseNAlign * 1 * DOUBLE_BUFFER_NUM +                  // y fp8 double buffer
                yScaleBufSize * DOUBLE_BUFFER_NUM +                   // yScale double buffer (block-aligned)
                baseNAlign * sizeof(float) +                          // fp32 intermediate
                baseNAlign * curElementByte +                         // normOut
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
        // The last tile may be partial (numCol not evenly divisible by baseN)
        uint64_t totalFoldPartners = nUbLoops - powerSplit; // could be 0
        uint64_t lastTileCols = numCol - (nUbLoops - 1) * baseN;
        uint64_t foldTail = 0;
        uint64_t mainFoldCount = totalFoldPartners;
        if (totalFoldPartners > 0 && lastTileCols < baseN) {
            // Last fold partner is partial
            mainFoldCount = totalFoldPartners - 1;
            foldTail = lastTileCols;
        }

        // Core distribution
        uint64_t mPerCore = CeilDiv(numRow, static_cast<uint64_t>(numCore));
        uint64_t mLastCore = numRow - (numCore - 1) * mPerCore;
        if (mLastCore > mPerCore) {
            mLastCore = mPerCore;
        }

        AddRmsNormMxfp8QuantRecomputeTilingData tiling;
        tiling.set_numM(numRow);
        tiling.set_numN(numCol);
        tiling.set_baseM(1);
        tiling.set_baseN(baseN);
        tiling.set_mPerCore(mPerCore);
        tiling.set_mLastCore(mLastCore);
        tiling.set_nUbLoops(nUbLoops);
        tiling.set_binAddQuotient(recomputeBinAdd);
        tiling.set_powerSplit(powerSplit);
        tiling.set_mainFoldCount(mainFoldCount);
        tiling.set_foldTail(foldTail);
        tiling.set_scaleNum(scaleNum);
        tiling.set_scaleNumAlign(scaleNumAlign);
        tiling.set_epsilon(*epsilon);
        tiling.set_avgFactor(avgFactor);

        OP_LOGI(context,
            "Recompute: numM=%lu, numN=%lu, baseN=%lu, mPerCore=%lu, mLastCore=%lu, "
            "nUbLoops=%lu, binAddQuotient=%lu, powerSplit=%lu, mainFoldCount=%lu, "
            "foldTail=%lu, scaleNum=%lu, scaleNumAlign=%lu, epsilon=%f, avgFactor=%f, dstType=%ld",
            numRow, numCol, baseN, mPerCore, mLastCore,
            nUbLoops, recomputeBinAdd, powerSplit, mainFoldCount,
            foldTail, scaleNum, scaleNumAlign, *epsilon, avgFactor, dstType);

        tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
        context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
        context->SetTilingKey(isE4M3 ? TILING_KEY_RECOMPUTE_E4M3 : TILING_KEY_RECOMPUTE_E5M2);
    }

    OP_LOGD(context, "TilingAddRmsNormMxfp8Quant done");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepareAddRmsNormMxfp8Quant(gert::TilingParseContext* context)
{
    OP_CHECK_IF(nullptr == context, OP_LOGE("AddRmsNormMxfp8Quant", "Context is null"), return ge::GRAPH_FAILED);
    OP_LOGD(context, "Enter TilingPrepareAddRmsNormMxfp8Quant.");
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_IF(
        platformInfoPtr == nullptr, OP_LOGE("AddRmsNormMxfp8Quant", "PlatformInfoPtr is null"),
        return ge::GRAPH_FAILED);

    auto compileInfoPtr = context->GetCompiledInfo<AddRmsNormMxfp8QuantCompileInfo>();
    OP_CHECK_IF(
        compileInfoPtr == nullptr, OP_LOGE("AddRmsNormMxfp8Quant", "CompileInfoPtr is null"),
        return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->totalUbSize);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(AddRmsNormMxfp8Quant)
    .Tiling(TilingAddRmsNormMxfp8Quant)
    .TilingParse<AddRmsNormMxfp8QuantCompileInfo>(TilingPrepareAddRmsNormMxfp8Quant);

} // namespace optiling
