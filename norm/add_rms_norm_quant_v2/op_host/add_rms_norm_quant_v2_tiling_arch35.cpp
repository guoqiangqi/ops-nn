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
constexpr uint32_t V2_CONST_ONE = 1;
constexpr uint32_t V2_CONST_TWO = 2;
constexpr uint32_t V2_ALIGN_SPACE = 256;
constexpr uint32_t V2_FULL_LOAD_R_MAX = 16384;

void AddRmsNormQuantV2RegbaseTiling::CheckResOut()
{
    OP_LOGD(nodeName.c_str(), "Enter AddRmsNormQuantV2RegbaseTiling CheckResOut.");
    const gert::StorageShape* resOutShape = context_->GetOutputShape(RES_OUT_INDEX);
    tilingParams.hasResOut = (resOutShape != nullptr);
}

uint64_t AddRmsNormQuantV2RegbaseTiling::CalUBTotalSizeV2(
    uint64_t baseM, uint64_t baseN, const uint32_t tilingType)
{
    return CalUBTotalSize(baseM, baseN, tilingType);
}

int64_t AddRmsNormQuantV2RegbaseTiling::CalFullLoadBaseMV2(uint64_t baseN, int64_t& tmpPower)
{
    uint64_t baseNB8Align = Ops::Base::CeilAlign(baseN, static_cast<uint64_t>(V2_BLOCK_SIZE_CONST));
    uint64_t baseNDtypeAlign = Ops::Base::CeilAlign(baseN, tilingParams.xDtypeAlignNum);
    tmpPower = std::floor(std::log(baseNDtypeAlign - 1) / std::log(V2_LOG_2));
    tmpPower = std::pow(V2_LOG_2, tmpPower);
    int64_t firstVcaddLength = Ops::Base::CeilDiv(
        Ops::Base::CeilDiv(tmpPower, static_cast<int64_t>(tilingParams.vecLength)),
        static_cast<int64_t>(V2_BLOCK_SIZE_CONST)) * V2_BLOCK_SIZE_CONST;
    int64_t scalesNum = tilingParams.hasScales2 ? V2_CONST_TWO : V2_CONST_ONE;
    int64_t zeroPointsNum = (tilingParams.hasZeroPoints1 ? V2_CONST_ONE : 0)
                           + (tilingParams.hasZeroPoints2 ? V2_CONST_ONE : 0);
    int64_t betaNum = tilingParams.hasBeta ? V2_CONST_ONE : 0;
    int64_t yNum = tilingParams.hasY2 ? V2_CONST_TWO : V2_CONST_ONE;

    uint64_t effectiveMaxUb = tilingParams.maxUbSize;
    if (tilingParams.hasResOut) {
        uint64_t numNB8Align = Ops::Base::CeilAlign(tilingParams.numN, static_cast<uint64_t>(V2_BLOCK_SIZE));
        effectiveMaxUb += numNB8Align * tilingParams.xDtypeSize;
    }

    int64_t LastUbSize =
        effectiveMaxUb - baseNDtypeAlign * tilingParams.xDtypeSize -
        betaNum * baseNDtypeAlign * tilingParams.xDtypeSize -
        scalesNum * baseNDtypeAlign * tilingParams.quantDtypeSize -
        zeroPointsNum * baseNDtypeAlign * tilingParams.zeroPointDtypeSize -
        V2_ALIGN_SPACE;

    int64_t mutilBaseM = V2_DOUBLE_BUFFER * 3 * baseNDtypeAlign * tilingParams.xDtypeSize +
                         baseNDtypeAlign * sizeof(float) +
                         V2_DOUBLE_BUFFER * yNum * baseNB8Align * ge::GetSizeByDataType(context_->GetOutputDesc(Y1_INDEX)->GetDataType()) +
                         sizeof(float) +
                         firstVcaddLength * sizeof(float);

    if (tilingParams.hasResOut) {
        mutilBaseM += V2_DOUBLE_BUFFER * baseNDtypeAlign * tilingParams.xDtypeSize;
    }

    int64_t fullLoadBaseM = LastUbSize / mutilBaseM;
    return fullLoadBaseM;
}

ge::graphStatus AddRmsNormQuantV2RegbaseTiling::SetTilingParamsV2()
{
    OP_LOGD(nodeName.c_str(), "Enter AddRmsNormQuantV2RegbaseTiling SetTilingParamsV2.");
    uint64_t tmpUBSize;
    tilingParams.powerLoop = 1;

    int64_t tmpPower = 0;
    int64_t fullLoadBaseM = CalFullLoadBaseMV2(tilingParams.numN, tmpPower);
    if (fullLoadBaseM >= 1 && tilingParams.numN <= V2_FULL_LOAD_R_MAX) {
        tilingParams.baseN = tilingParams.numN;
        tilingParams.baseM = std::min(fullLoadBaseM, static_cast<int64_t>(tilingParams.mPerCore));
        tilingParams.powerSplit = tmpPower;
        tilingParams.tilingType = TILING_TYPE_PERF;
        return ge::GRAPH_SUCCESS;
    }

    tmpUBSize = CalUBTotalSizeV2(1, tilingParams.numN, TILING_TYPE_NORMAL);
    if (tmpUBSize <= tilingParams.maxUbSize) {
        tilingParams.baseN = tilingParams.numN;
        uint64_t justNUBSize = CalUBTotalSizeV2(0, tilingParams.baseN, TILING_TYPE_NORMAL);
        uint64_t rstdRemainUBSize = V2_BLOCK_SIZE_CONST;
        uint64_t rstdCount = 1;
        tilingParams.baseM = 1;
        if (rstdRemainUBSize + justNUBSize <= tilingParams.maxUbSize) {
            tilingParams.baseM = (tilingParams.maxUbSize - rstdRemainUBSize - justNUBSize) /
                                 (tmpUBSize - rstdRemainUBSize - justNUBSize + rstdCount * sizeof(float));
            tilingParams.baseM = std::min(tilingParams.baseM, tilingParams.mPerCore);
        }
        tilingParams.tilingType = TILING_TYPE_NORMAL;
        return ge::GRAPH_SUCCESS;
    }

    tmpUBSize = CalUBTotalSizeV2(1, tilingParams.xReduceAlignNum, TILING_TYPE_SPILT);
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
        return ge::GRAPH_SUCCESS;
    }

    OP_LOGE(nodeName.c_str(), "Can not find one tiling.");
    return ge::GRAPH_FAILED;
}

ge::graphStatus AddRmsNormQuantV2RegbaseTiling::DoOpTiling()
{
    OP_LOGD(nodeName.c_str(), "Enter AddRmsNormQuantV2RegbaseTiling DoOpTiling.");
    if (tilingParams.needGetCompileInfo) {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
        tilingParams.totalCoreNum = ascendcPlatform.GetCoreNumAiv();
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, tilingParams.maxUbSize);
    }

    CheckResOut();

    tilingParams.mPerCore = Ops::Base::CeilDiv(tilingParams.numM, tilingParams.totalCoreNum);
    tilingParams.usedCoreNum = Ops::Base::CeilDiv(tilingParams.numM, tilingParams.mPerCore);
    tilingParams.mLastCore = tilingParams.numM - (tilingParams.usedCoreNum - 1) * tilingParams.mPerCore;

    uint64_t resOutBufSize = 0;
    if (tilingParams.hasResOut) {
        uint64_t numNB8Align = Ops::Base::CeilAlign(tilingParams.numN, static_cast<uint64_t>(V2_BLOCK_SIZE));
        resOutBufSize = numNB8Align * tilingParams.xDtypeSize;
        tilingParams.maxUbSize -= resOutBufSize;
    }

    ge::graphStatus res = SetTilingParamsV2();
    OP_CHECK_IF(ge::GRAPH_SUCCESS != res, , return res);

    if (tilingParams.hasResOut) {
        tilingParams.maxUbSize += resOutBufSize;
    }

    tilingParams.baseNDtypeAlign = Ops::Base::CeilAlign(tilingParams.baseN, tilingParams.xDtypeAlignNum);
    tilingParams.baseNQuantAlign = Ops::Base::CeilAlign(tilingParams.baseN, tilingParams.quantDtypeAlignNum);
    tilingParams.baseNB8Align = Ops::Base::CeilAlign(tilingParams.baseN, static_cast<uint64_t>(V2_BLOCK_SIZE));
    tilingParams.baseNReduceAlign = Ops::Base::CeilAlign(tilingParams.baseN, tilingParams.xReduceAlignNum);
    uint64_t reduceBufLen = tilingParams.baseNReduceAlign / (2 * tilingParams.vecLength);
    tilingParams.reduceBufLenAlign = Ops::Base::CeilAlign(reduceBufLen, static_cast<uint64_t>(V2_B32_BLOCK_NUM));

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
    tilingData.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
    size_t usrWorkspaceSize = tilingParams.workspaceSize;
    size_t sysWorkSpaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    currentWorkspace[0] = usrWorkspaceSize + sysWorkSpaceSize;
    return ge::GRAPH_SUCCESS;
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
