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

namespace optiling {
using namespace NormCheck;

constexpr uint32_t V2_BLOCK_SIZE = 32;
constexpr uint32_t V2_B32_BLOCK_NUM = 8;

void AddRmsNormQuantV2RegbaseTiling::CheckResOut()
{
    OP_LOGD(nodeName.c_str(), "Enter AddRmsNormQuantV2RegbaseTiling CheckResOut.");
    const gert::StorageShape* resOutShape = context_->GetOutputShape(RES_OUT_INDEX);
    tilingParams.hasResOut = (resOutShape != nullptr);
}

uint64_t AddRmsNormQuantV2RegbaseTiling::CalUBTotalSizeV2(
    uint64_t baseM, uint64_t baseN, const uint32_t tilingType)
{
    // Start with V1's UB calculation
    uint64_t totalSize = CalUBTotalSize(baseM, baseN, tilingType);

    // Add res_out buffer if needed
    if (tilingParams.hasResOut) {
        uint64_t baseNB8Align = Ops::Base::CeilAlign(baseN, static_cast<uint64_t>(V2_BLOCK_SIZE));
        totalSize += 1 * baseNB8Align * tilingParams.xDtypeSize; // res_out buffer (T_X type)
    }

    return totalSize;
}

ge::graphStatus AddRmsNormQuantV2RegbaseTiling::DoOpTiling()
{
    OP_LOGD(nodeName.c_str(), "Enter AddRmsNormQuantV2RegbaseTiling DoOpTiling.");
    if (tilingParams.needGetCompileInfo) {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
        tilingParams.totalCoreNum = ascendcPlatform.GetCoreNumAiv();
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, tilingParams.maxUbSize);
    }

    // Check res_out output
    CheckResOut();

    tilingParams.mPerCore = Ops::Base::CeilDiv(tilingParams.numM, tilingParams.totalCoreNum);
    tilingParams.usedCoreNum = Ops::Base::CeilDiv(tilingParams.numM, tilingParams.mPerCore);
    tilingParams.mLastCore = tilingParams.numM - (tilingParams.usedCoreNum - 1) * tilingParams.mPerCore;

    // Temporarily reduce available UB to account for res_out buffer
    uint64_t resOutBufSize = 0;
    if (tilingParams.hasResOut) {
        uint64_t numNB8Align = Ops::Base::CeilAlign(tilingParams.numN, static_cast<uint64_t>(V2_BLOCK_SIZE));
        resOutBufSize = numNB8Align * tilingParams.xDtypeSize;
        tilingParams.maxUbSize -= resOutBufSize;
    }

    ge::graphStatus res = SetTilingParams();
    OP_CHECK_IF(ge::GRAPH_SUCCESS != res, , return res);

    // Restore maxUbSize
    if (tilingParams.hasResOut) {
        tilingParams.maxUbSize += resOutBufSize;
    }

    // Set align params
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
    auto rawTilingData = context_->GetRawTilingData();
    OP_CHECK_IF(
        sizeof(tilingData) > rawTilingData->GetCapacity(),
        OP_LOGE(context_->GetNodeName(), "actual tiling data size %zu > context tiling data size %zu",
            sizeof(tilingData), rawTilingData->GetCapacity()),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        memcpy_s(rawTilingData->GetData(), rawTilingData->GetCapacity(),
            static_cast<void*>(&tilingData), sizeof(tilingData)) != 0,
        OP_LOGE(context_->GetNodeName(), "Set tiling data is failed!"), return ge::GRAPH_FAILED);
    rawTilingData->SetDataSize(sizeof(tilingData));
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
    size_t usrWorkspaceSize = tilingParams.workspaceSize;
    size_t sysWorkSpaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    currentWorkspace[0] = usrWorkspaceSize + sysWorkSpaceSize;
    return ge::GRAPH_SUCCESS;
}

uint64_t AddRmsNormQuantV2RegbaseTiling::GetTilingKey() const
{
    // Start with V1's tiling key
    uint64_t tilingKey = AddRmsNormQuantRegbaseTiling::GetTilingKey();

    // Add res_out offset
    if (tilingParams.hasResOut) {
        tilingKey += TILING_OFFSET_HAS_RES_OUT;
    }

    OP_LOGI(nodeName.c_str(), "V2 TilingKey is %lu.", tilingKey);
    return tilingKey;
}

ge::graphStatus Tiling4AddRmsNormQuantV2Regbase(gert::TilingContext* context)
{
    AddRmsNormQuantV2RegbaseTiling v2Tiling(context);
    return v2Tiling.DoTiling();
}

} // namespace optiling
