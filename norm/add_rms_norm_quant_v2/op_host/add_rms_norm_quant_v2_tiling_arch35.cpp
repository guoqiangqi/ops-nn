/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file add_rms_norm_quant_v2_tiling_arch35.cpp
 * \brief V2 regbase tiling for arch35 (Ascend 950) with res_out support.
 */

#include "add_rms_norm_quant_v2_tiling.h"
#include "norm/norm_common/op_host/norm_tiling_check_common.h"
#include <iostream>

namespace optiling {
using namespace NormCheck;

constexpr uint32_t V2_BLOCK_SIZE = 32;
constexpr uint32_t V2_B32_BLOCK_NUM = 8;
constexpr uint32_t V2_LOG_2 = 2;
constexpr uint32_t V2_B32_BLOCK_NUM_CONST = 8;
constexpr uint32_t V2_BLOCK_SIZE_CONST = 32;
constexpr uint32_t V2_DOUBLE_BUFFER = 2;
constexpr uint32_t V2_MULTI_FACTOR_2 = 2;
constexpr uint32_t V2_CONST_ZERO = 0;
constexpr uint32_t V2_CONST_ONE = 1;
constexpr uint32_t V2_CONST_TWO = 2;
constexpr uint32_t V2_CONST_THREE = 3;
constexpr uint32_t V2_LEVEL_BUFFER_CNT = 3;
constexpr uint32_t V2_ONCE_VECTOR_SIZE = 256;
constexpr uint32_t V2_ALIGN_SPACE = 256;
constexpr uint32_t V2_FULL_LOAD_R_MAX = 16384;

void AddRmsNormQuantV2RegbaseTiling::CheckResOut()
{
    OP_LOGD(nodeName.c_str(), "Enter AddRmsNormQuantV2RegbaseTiling CheckResOut.");
    const gert::StorageShape* resOutShape = context_->GetOutputShape(RES_OUT_INDEX);
    tilingParams.hasResOut = (resOutShape != nullptr);
}

/**
 * @brief: V2 independent CalUBTotalSize — fully decoupled from V1's CalUBTotalSize.
 *         Adds resOut buffer (baseNB8Align * xDtypeSize) when hasResOut is true.
 *         Formula mirrors V1 but is independently maintained:
 *         totalSize = 3 * baseNReduceAlign * xDtypeSize (x1/x2/xout) +
 *                     reduceBufLenAlign * sizeof(float) (reduceBuf) +
 *                     baseNDtypeAlign * xDtypeSize (gamma) +
 *                     [beta] * baseNDtypeAlign * xDtypeSize +
 *                     (1 + quantBufCnt) * baseNQuantAlign * quantDtypeSize (scales/zp) +
 *                     baseNB8Align * sizeof(int8_t) (y1) +
 *                     [y2] * baseNB8Align * sizeof(int8_t) +
 *                     [resOut] * baseNB8Align * xDtypeSize +
 *                     rstd / levelbuf / tempBuf (by tilingType)
 */
uint64_t AddRmsNormQuantV2RegbaseTiling::CalUBTotalSizeV2(
    uint64_t baseM, uint64_t baseN, const uint32_t tilingType)
{
    std::cout << "[V2-CALUB-INDEPENDENT] === CalUBTotalSizeV2 START (decoupled from V1) ===" << std::endl;
    std::cout << "[V2-CALUB-INDEPENDENT] baseM=" << baseM << " baseN=" << baseN
              << " tilingType=" << tilingType << std::endl;
    std::cout << "[V2-CALUB-INDEPENDENT] hasResOut=" << tilingParams.hasResOut
              << " hasY2=" << tilingParams.hasY2
              << " hasBeta=" << tilingParams.hasBeta
              << " quantBufCnt=" << tilingParams.quantBufCnt << std::endl;

    uint64_t baseMB32Align = Ops::Base::CeilAlign(baseM, static_cast<uint64_t>(V2_B32_BLOCK_NUM));
    uint64_t baseNB8Align = Ops::Base::CeilAlign(baseN, static_cast<uint64_t>(V2_BLOCK_SIZE_CONST));
    uint64_t baseNReduceAlign = Ops::Base::CeilAlign(baseN, tilingParams.xReduceAlignNum);
    uint64_t baseNDtypeAlign = Ops::Base::CeilAlign(baseN, tilingParams.xDtypeAlignNum);
    uint64_t baseNQuantAlign = Ops::Base::CeilAlign(baseN, tilingParams.quantDtypeAlignNum);
    uint64_t reduceBufLen = baseNReduceAlign / (V2_MULTI_FACTOR_2 * tilingParams.vecLength);
    uint64_t reduceBufLenAlign = Ops::Base::CeilAlign(reduceBufLen, static_cast<uint64_t>(V2_B32_BLOCK_NUM));

    std::cout << "[V2-CALUB-INDEPENDENT] baseMB32Align=" << baseMB32Align
              << " baseNB8Align=" << baseNB8Align
              << " baseNReduceAlign=" << baseNReduceAlign
              << " baseNDtypeAlign=" << baseNDtypeAlign
              << " baseNQuantAlign=" << baseNQuantAlign
              << " reduceBufLenAlign=" << reduceBufLenAlign << std::endl;

    uint64_t totalSize =
        V2_CONST_THREE * baseNReduceAlign * tilingParams.xDtypeSize +                                // x1/x2/xout
        V2_CONST_ONE * reduceBufLenAlign * sizeof(float) +                                            // reduceBuf
        V2_CONST_ONE * baseNDtypeAlign * tilingParams.xDtypeSize +                                    // gamma
        (tilingParams.hasBeta ? V2_CONST_ONE : V2_CONST_ZERO) * baseNDtypeAlign * tilingParams.xDtypeSize + // beta
        (V2_CONST_ONE + tilingParams.quantBufCnt) * baseNQuantAlign * tilingParams.quantDtypeSize +   // scales/zeropoints
        V2_CONST_ONE * baseNB8Align * sizeof(int8_t);                                                 // y1

    std::cout << "[V2-CALUB-INDEPENDENT] base_totalSize(without y2/resOut/rstd)=" << totalSize << std::endl;

    if (tilingParams.hasY2) {
        totalSize += V2_CONST_ONE * baseNB8Align * sizeof(int8_t); // y2
        std::cout << "[V2-CALUB-INDEPENDENT] +y2(" << (baseNB8Align * sizeof(int8_t)) << ") totalSize=" << totalSize << std::endl;
    }

    // V2 specific: resOut buffer (the key difference from V1)
    if (tilingParams.hasResOut) {
        uint64_t resOutBufSize = baseNB8Align * tilingParams.xDtypeSize;
        totalSize += resOutBufSize;
        std::cout << "[V2-CALUB-INDEPENDENT] +resOut(" << resOutBufSize << ") totalSize=" << totalSize << std::endl;
    }

    if (TILING_TYPE_NORMAL == tilingType) {
        totalSize += V2_CONST_ONE * baseMB32Align * sizeof(float); // rstd
        std::cout << "[V2-CALUB-INDEPENDENT] +rstd_NORMAL(" << (baseMB32Align * sizeof(float)) << ") totalSize=" << totalSize << std::endl;
    } else {
        totalSize += V2_CONST_ONE * V2_B32_BLOCK_NUM * sizeof(float);                 // rstd (reused for split/perf)
        totalSize += V2_LEVEL_BUFFER_CNT * V2_ONCE_VECTOR_SIZE * sizeof(float);        // levelbuf
        totalSize += V2_CONST_ONE * tilingParams.vecLength * sizeof(float);             // tempBuf
        std::cout << "[V2-CALUB-INDEPENDENT] +rstd_split/perf("
                  << (V2_B32_BLOCK_NUM * sizeof(float))
                  << " + levelbuf=" << (V2_LEVEL_BUFFER_CNT * V2_ONCE_VECTOR_SIZE * sizeof(float))
                  << " + tempBuf=" << (tilingParams.vecLength * sizeof(float))
                  << ") totalSize=" << totalSize << std::endl;
    }

    std::cout << "[V2-CALUB-INDEPENDENT] FINAL totalSize=" << totalSize << std::endl;
    std::cout << "[V2-CALUB-INDEPENDENT] maxUbSize=" << tilingParams.maxUbSize << std::endl;
    std::cout << "[V2-CALUB-INDEPENDENT] === CalUBTotalSizeV2 END ===" << std::endl;
    return totalSize;
}

int64_t AddRmsNormQuantV2RegbaseTiling::CalFullLoadBaseMV2(uint64_t baseN, int64_t& tmpPower)
{
    std::cout << "[V2-CALFULL-INDEPENDENT] === CalFullLoadBaseMV2 START (decoupled) ===" << std::endl;
    uint64_t baseNB8Align = Ops::Base::CeilAlign(baseN, static_cast<uint64_t>(V2_BLOCK_SIZE_CONST));
    uint64_t baseNDtypeAlign = Ops::Base::CeilAlign(baseN, tilingParams.xDtypeAlignNum);
    tmpPower = std::floor(std::log(baseNDtypeAlign - 1) / std::log(V2_LOG_2));
    tmpPower = std::pow(V2_LOG_2, tmpPower);
    int64_t firstVcaddLength = Ops::Base::CeilDiv(
        Ops::Base::CeilDiv(tmpPower, static_cast<int64_t>(tilingParams.vecLength)),
        static_cast<int64_t>(V2_BLOCK_SIZE_CONST)) * V2_BLOCK_SIZE_CONST;
    int64_t scalesNum = tilingParams.hasScales2 ? V2_CONST_TWO : V2_CONST_ONE;
    int64_t zeroPointsNum = (tilingParams.hasZeroPoints1 ? V2_CONST_ONE : V2_CONST_ZERO)
                           + (tilingParams.hasZeroPoints2 ? V2_CONST_ONE : V2_CONST_ZERO);
    int64_t betaNum = tilingParams.hasBeta ? V2_CONST_ONE : V2_CONST_ZERO;
    int64_t yNum = tilingParams.hasY2 ? V2_CONST_TWO : V2_CONST_ONE;

    std::cout << "[V2-CALFULL-INDEPENDENT] baseNB8Align=" << baseNB8Align
              << " baseNDtypeAlign=" << baseNDtypeAlign
              << " scalesNum=" << scalesNum
              << " zeroPointsNum=" << zeroPointsNum
              << " betaNum=" << betaNum
              << " yNum=" << yNum
              << " hasResOut=" << tilingParams.hasResOut << std::endl;

    // V2 uses maxUbSize directly (no subtract/add resOut trick needed — CalUBTotalSizeV2 handles resOut)
    int64_t LastUbSize =
        tilingParams.maxUbSize - baseNDtypeAlign * tilingParams.xDtypeSize -
        betaNum * baseNDtypeAlign * tilingParams.xDtypeSize -
        scalesNum * baseNDtypeAlign * tilingParams.quantDtypeSize -
        zeroPointsNum * baseNDtypeAlign * tilingParams.zeroPointDtypeSize -
        V2_ALIGN_SPACE;

    std::cout << "[V2-CALFULL-INDEPENDENT] LastUbSize=" << LastUbSize
              << " (maxUbSize=" << tilingParams.maxUbSize << " minus static buffers)" << std::endl;

    int64_t mutilBaseM = V2_DOUBLE_BUFFER * V2_CONST_THREE * baseNDtypeAlign * tilingParams.xDtypeSize +
                         baseNDtypeAlign * sizeof(float) +
                         V2_DOUBLE_BUFFER * yNum * baseNB8Align * ge::GetSizeByDataType(context_->GetOutputDesc(Y1_INDEX)->GetDataType()) +
                         sizeof(float) +
                         firstVcaddLength * sizeof(float);

    if (tilingParams.hasResOut) {
        mutilBaseM += V2_DOUBLE_BUFFER * baseNDtypeAlign * tilingParams.xDtypeSize;
        std::cout << "[V2-CALFULL-INDEPENDENT] +resOut_per_baseM(" << (V2_DOUBLE_BUFFER * baseNDtypeAlign * tilingParams.xDtypeSize) << ")" << std::endl;
    }

    std::cout << "[V2-CALFULL-INDEPENDENT] mutilBaseM=" << mutilBaseM << std::endl;

    int64_t fullLoadBaseM = LastUbSize / mutilBaseM;
    std::cout << "[V2-CALFULL-INDEPENDENT] fullLoadBaseM=" << fullLoadBaseM << std::endl;
    std::cout << "[V2-CALFULL-INDEPENDENT] === CalFullLoadBaseMV2 END ===" << std::endl;
    return fullLoadBaseM;
}

ge::graphStatus AddRmsNormQuantV2RegbaseTiling::SetTilingParamsV2()
{
    OP_LOGD(nodeName.c_str(), "Enter AddRmsNormQuantV2RegbaseTiling SetTilingParamsV2.");
    std::cout << "[V2-SETPARAMS-INDEPENDENT] === SetTilingParamsV2 START ===" << std::endl;
    std::cout << "[V2-SETPARAMS-INDEPENDENT] numM=" << tilingParams.numM
              << " numN=" << tilingParams.numN
              << " mPerCore=" << tilingParams.mPerCore
              << " maxUbSize=" << tilingParams.maxUbSize << std::endl;
    uint64_t tmpUBSize;
    tilingParams.powerLoop = 1;

    // 1. Perf (full load) path
    int64_t tmpPower = 0;
    int64_t fullLoadBaseM = CalFullLoadBaseMV2(tilingParams.numN, tmpPower);
    std::cout << "[V2-SETPARAMS-INDEPENDENT] Perf path: fullLoadBaseM=" << fullLoadBaseM
              << " numN=" << tilingParams.numN
              << " FULL_LOAD_R_MAX=" << V2_FULL_LOAD_R_MAX << std::endl;
    if (fullLoadBaseM >= 1 && tilingParams.numN <= V2_FULL_LOAD_R_MAX) {
        tilingParams.baseN = tilingParams.numN;
        tilingParams.baseM = std::min(fullLoadBaseM, static_cast<int64_t>(tilingParams.mPerCore));
        tilingParams.powerSplit = tmpPower;
        tilingParams.tilingType = TILING_TYPE_PERF;
        std::cout << "[V2-SETPARAMS-INDEPENDENT] Selected PERF: baseM=" << tilingParams.baseM
                  << " baseN=" << tilingParams.baseN
                  << " powerSplit=" << tilingParams.powerSplit << std::endl;
        std::cout << "[V2-SETPARAMS-INDEPENDENT] === SetTilingParamsV2 END ===" << std::endl;
        return ge::GRAPH_SUCCESS;
    }

    // 2. Normal path
    tmpUBSize = CalUBTotalSizeV2(1, tilingParams.numN, TILING_TYPE_NORMAL);
    std::cout << "[V2-SETPARAMS-INDEPENDENT] Normal path: tmpUBSize(1,numN)=" << tmpUBSize
              << " maxUbSize=" << tilingParams.maxUbSize << std::endl;
    if (tmpUBSize <= tilingParams.maxUbSize) {
        tilingParams.baseN = tilingParams.numN;
        uint64_t justNUBSize = CalUBTotalSizeV2(0, tilingParams.baseN, TILING_TYPE_NORMAL);
        uint64_t rstdRemainUBSize = V2_BLOCK_SIZE_CONST;
        uint64_t rstdCount = 1;
        tilingParams.baseM = 1;
        std::cout << "[V2-SETPARAMS-INDEPENDENT] Normal: justNUBSize=" << justNUBSize
                  << " rstdRemainUBSize=" << rstdRemainUBSize << std::endl;
        if (rstdRemainUBSize + justNUBSize <= tilingParams.maxUbSize) {
            tilingParams.baseM = (tilingParams.maxUbSize - rstdRemainUBSize - justNUBSize) /
                                 (tmpUBSize - rstdRemainUBSize - justNUBSize + rstdCount * sizeof(float));
            tilingParams.baseM = std::min(tilingParams.baseM, tilingParams.mPerCore);
        }
        tilingParams.tilingType = TILING_TYPE_NORMAL;
        std::cout << "[V2-SETPARAMS-INDEPENDENT] Selected NORMAL: baseM=" << tilingParams.baseM
                  << " baseN=" << tilingParams.baseN << std::endl;
        std::cout << "[V2-SETPARAMS-INDEPENDENT] === SetTilingParamsV2 END ===" << std::endl;
        return ge::GRAPH_SUCCESS;
    }

    // 3. SplitReduce path
    tmpUBSize = CalUBTotalSizeV2(1, tilingParams.xReduceAlignNum, TILING_TYPE_SPILT);
    std::cout << "[V2-SETPARAMS-INDEPENDENT] SplitReduce path: tmpUBSize(1,xReduceAlignNum)=" << tmpUBSize
              << " xReduceAlignNum=" << tilingParams.xReduceAlignNum << std::endl;
    if (tmpUBSize <= tilingParams.maxUbSize) {
        uint64_t tmpPowerSize = tilingParams.xReduceAlignNum;
        while (CalUBTotalSizeV2(1, tmpPowerSize * V2_MULTI_FACTOR_2, TILING_TYPE_SPILT) <= tilingParams.maxUbSize) {
            tmpPowerSize *= V2_MULTI_FACTOR_2;
        }
        tilingParams.powerSplit = tmpPowerSize;
        tilingParams.baseM = 1;
        tilingParams.baseN = tilingParams.powerSplit;
        uint64_t tmpLoop = 1;
        while (tmpLoop * V2_MULTI_FACTOR_2 * tilingParams.powerSplit <= tilingParams.numN) {
            tmpLoop *= V2_MULTI_FACTOR_2;
        }
        tilingParams.powerLoop = tmpLoop;
        tilingParams.tilingType = TILING_TYPE_SPILT;
        std::cout << "[V2-SETPARAMS-INDEPENDENT] Selected SPILT: baseM=" << tilingParams.baseM
                  << " baseN=" << tilingParams.baseN
                  << " powerSplit=" << tilingParams.powerSplit
                  << " powerLoop=" << tilingParams.powerLoop << std::endl;
        std::cout << "[V2-SETPARAMS-INDEPENDENT] === SetTilingParamsV2 END ===" << std::endl;
        return ge::GRAPH_SUCCESS;
    }

    std::cout << "[V2-SETPARAMS-INDEPENDENT] FAILED: no tiling path found!" << std::endl;
    OP_LOGE(nodeName.c_str(), "Can not find one tiling.");
    return ge::GRAPH_FAILED;
}

ge::graphStatus AddRmsNormQuantV2RegbaseTiling::DoOpTiling()
{
    OP_LOGD(nodeName.c_str(), "Enter AddRmsNormQuantV2RegbaseTiling DoOpTiling.");
    std::cout << "[V2-REBUILD-MARKER-0618] === REBUILD V2_0618 DOOP_TILING ===" << std::endl;
    std::cout << "[V2-DOOPTILING-INDEPENDENT] === DoOpTiling START (no resOut subtract/add trick) ===" << std::endl;
    if (tilingParams.needGetCompileInfo) {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
        tilingParams.totalCoreNum = ascendcPlatform.GetCoreNumAiv();
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, tilingParams.maxUbSize);
    }

    CheckResOut();
    std::cout << "[V2-DOOPTILING-INDEPENDENT] hasResOut=" << tilingParams.hasResOut
              << " maxUbSize=" << tilingParams.maxUbSize << std::endl;

    tilingParams.mPerCore = Ops::Base::CeilDiv(tilingParams.numM, tilingParams.totalCoreNum);
    tilingParams.usedCoreNum = Ops::Base::CeilDiv(tilingParams.numM, tilingParams.mPerCore);
    tilingParams.mLastCore = tilingParams.numM - (tilingParams.usedCoreNum - 1) * tilingParams.mPerCore;

    // V2 no longer subtracts resOut from maxUbSize — CalUBTotalSizeV2 includes resOut directly
    ge::graphStatus res = SetTilingParamsV2();
    OP_CHECK_IF(ge::GRAPH_SUCCESS != res, , return res);

    tilingParams.baseNDtypeAlign = Ops::Base::CeilAlign(tilingParams.baseN, tilingParams.xDtypeAlignNum);
    tilingParams.baseNQuantAlign = Ops::Base::CeilAlign(tilingParams.baseN, tilingParams.quantDtypeAlignNum);
    tilingParams.baseNB8Align = Ops::Base::CeilAlign(tilingParams.baseN, static_cast<uint64_t>(V2_BLOCK_SIZE_CONST));
    tilingParams.baseNReduceAlign = Ops::Base::CeilAlign(tilingParams.baseN, tilingParams.xReduceAlignNum);
    uint64_t reduceBufLen = tilingParams.baseNReduceAlign / (2 * tilingParams.vecLength);
    tilingParams.reduceBufLenAlign = Ops::Base::CeilAlign(reduceBufLen, static_cast<uint64_t>(V2_B32_BLOCK_NUM));

    std::cout << "[V2-DOOPTILING-INDEPENDENT] baseN=" << tilingParams.baseN
              << " baseM=" << tilingParams.baseM
              << " tilingType=" << tilingParams.tilingType
              << " usedCoreNum=" << tilingParams.usedCoreNum << std::endl;
    std::cout << "[V2-DOOPTILING-INDEPENDENT] === DoOpTiling END ===" << std::endl;

    if (TILING_TYPE_NORMAL == tilingParams.tilingType) {
        uint64_t tmpPower = std::floor(std::log(tilingParams.baseNReduceAlign) / std::log(2));
        tilingParams.powerSplit = std::pow(2, tmpPower);
    }

    SetTilingData();
    PrintTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AddRmsNormQuantV2RegbaseTiling::PostTiling()
{
    OP_LOGD(nodeName.c_str(), "V2 Tiling usedCoreNum is %lu.", tilingParams.usedCoreNum);
    context_->SetBlockDim(tilingParams.usedCoreNum);
    v2TilingData.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(v2TilingData.GetDataSize());
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
    size_t usrWorkspaceSize = tilingParams.workspaceSize;
    size_t sysWorkSpaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    currentWorkspace[0] = usrWorkspaceSize + sysWorkSpaceSize;
    return ge::GRAPH_SUCCESS;
}

void AddRmsNormQuantV2RegbaseTiling::SetTilingData()
{
    std::cout << "[V2-SET-TILING] === V2 SetTilingData override START (decoupled) ===" << std::endl;
    v2TilingData.set_numM(tilingParams.numM);
    v2TilingData.set_numN(tilingParams.numN);
    v2TilingData.set_baseM(tilingParams.baseM);
    v2TilingData.set_baseN(tilingParams.baseN);
    v2TilingData.set_baseNReduceAlign(tilingParams.baseNReduceAlign);
    v2TilingData.set_baseNDtypeAlign(tilingParams.baseNDtypeAlign);
    v2TilingData.set_powerSplit(tilingParams.powerSplit);
    v2TilingData.set_powerLoop(tilingParams.powerLoop);
    v2TilingData.set_epsilon(tilingParams.epsilon);
    v2TilingData.set_avgFactor(tilingParams.avgFactor);
    v2TilingData.set_mPerCore(tilingParams.mPerCore);
    v2TilingData.set_mLastCore(tilingParams.mLastCore);
    v2TilingData.set_divMode(tilingParams.divMode ? 1 : 0);

    // resOutGmAddr removed from tiling data — kernel receives resOut address via GM_ADDR kernel argument,
    // not from tiling data. HAS_RES_OUT is determined by TILING_KEY/1000 == 2 at compile time.
    std::cout << "[V2-SET-TILING] hasResOut=" << tilingParams.hasResOut << " (encoded in TILING_KEY)" << std::endl;
    std::cout << "[V2-SET-TILING] === V2 SetTilingData override END ===" << std::endl;
}

void AddRmsNormQuantV2RegbaseTiling::PrintTilingData()
{
    OP_LOGI(
        nodeName.c_str(),
        "V2 TilingData numM: %lu, numN: %lu, baseM: %lu, baseN: %lu, "
        "baseNDtypeAlign: %lu, baseNReduceAlign: %lu, powerSplit: %lu, powerLoop: %lu, "
        "mPerCore: %lu, mLastCore: %lu, "
        "epsilon: %f, avgFactor: %f, divMode: %u.",
        v2TilingData.get_numM(), v2TilingData.get_numN(), v2TilingData.get_baseM(), v2TilingData.get_baseN(),
        v2TilingData.get_baseNDtypeAlign(), v2TilingData.get_baseNReduceAlign(), v2TilingData.get_powerSplit(),
        v2TilingData.get_powerLoop(), v2TilingData.get_mPerCore(), v2TilingData.get_mLastCore(), v2TilingData.get_epsilon(),
        v2TilingData.get_avgFactor(), v2TilingData.get_divMode());
}

uint64_t AddRmsNormQuantV2RegbaseTiling::GetTilingKey() const
{
    std::cout << "[V2-TILING-DEBUG] === V2 GetTilingKey START ===" << std::endl;
    uint64_t tilingKey = AddRmsNormQuantRegbaseTiling::GetTilingKey();
    std::cout << "[V2-TILING-DEBUG] V1 base tilingKey=" << tilingKey << std::endl;
    std::cout << "[V2-TILING-DEBUG] hasResOut=" << tilingParams.hasResOut
              << " TILING_OFFSET_HAS_RES_OUT=" << TILING_OFFSET_HAS_RES_OUT << std::endl;
    if (tilingParams.hasResOut) {
        tilingKey += TILING_OFFSET_HAS_RES_OUT;
        std::cout << "[V2-TILING-DEBUG] Added RES_OUT offset, tilingKey=" << tilingKey << std::endl;
    }
    std::cout << "[V2-TILING-DEBUG] Final V2 tilingKey=" << tilingKey << std::endl;
    OP_LOGI(nodeName.c_str(), "V2 TilingKey is %lu.", tilingKey);
    return tilingKey;
}

ge::graphStatus Tiling4AddRmsNormQuantV2Regbase(gert::TilingContext* context)
{
    AddRmsNormQuantV2RegbaseTiling v2Tiling(context);
    return v2Tiling.DoTiling();
}

} // namespace optiling
