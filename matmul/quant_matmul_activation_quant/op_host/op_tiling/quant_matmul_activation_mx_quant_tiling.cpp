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
 * \file quant_matmul_activation_mx_quant_tiling.cpp
 * \brief MX matmul activation quantization tiling and serialization.
 */
#include <algorithm>
#include <cinttypes>
#include <string>
#include <vector>
#include "base/err_msg.h"
#include "quant_matmul_activation_mx_quant_tiling.h"
#include "op_host/tiling_templates_registry.h"
#include "../../op_kernel/arch35/quant_matmul_activation_quant_tiling_key.h"
#include "op_common/op_host/util/op_const_def.h"

using namespace QuantMatmulActivationQuantArch35TilingKey;

namespace {
constexpr int32_t MX_BASIC_API_TILING_PRIORITY = 0;
const std::vector<int32_t> supportedNpuArch = {static_cast<int32_t>(Ops::Base::DAV_3510),
                                               static_cast<int32_t>(Ops::Base::DAV_9201),
                                               static_cast<int32_t>(Ops::Base::DAV_9202)};
} // namespace

namespace optiling {

QuantMatmulActivationQuantMXBasicAPITiling::QuantMatmulActivationQuantMXBasicAPITiling(gert::TilingContext* context)
    : QuantMatmulActivationQuantHelper<AdaptiveSlidingWindowMXBasicAPITiling>(context)
{
    Reset();
}

void QuantMatmulActivationQuantMXBasicAPITiling::Reset()
{
    tilingData_ = {};
    withoutBatchTilingData_ = {};
    arch92TilingData_ = {};
    useWithoutBatchTilingData_ = false;
    tilingDataSize_ = sizeof(QMMAQ::QMMAQTilingData);
}

bool QuantMatmulActivationQuantMXBasicAPITiling::IsCapable() { return IsMxQuant(); }

bool QuantMatmulActivationQuantMXBasicAPITiling::UsesSingleVector() const
{
    return compileInfo_.npuArch == Ops::Base::DAV_9201 || compileInfo_.npuArch == Ops::Base::DAV_9202;
}

bool QuantMatmulActivationQuantMXBasicAPITiling::CheckCoreNum() const
{
    // CoreNum==0 is rejected by the common platform-info checks before DoOpTiling().
    const uint32_t vectorsPerCube = UsesSingleVector() ? 1U : qmmv3_tiling_const::CORE_RATIO;
    if (compileInfo_.aivNum != vectorsPerCube * compileInfo_.aicNum) {
        const std::string msg = "QuantMatmulActivationQuant MX tiling requires aicNum:aivNum = 1:" +
                                std::to_string(vectorsPerCube) + "; got aicNum=" + std::to_string(compileInfo_.aicNum) +
                                ", aivNum=" + std::to_string(compileInfo_.aivNum) +
                                ", npuArch=" + std::to_string(static_cast<int32_t>(compileInfo_.npuArch)) + ".";
        OP_LOGE_WITHOUT_REPORT(inputParams_.opName, "%s", msg.c_str());
        const std::vector<const char*> msgKey = {"opName", "reason"};
        const std::vector<const char*> msgValue = {inputParams_.opName, msg.c_str()};
        REPORT_PREDEFINED_ERR_MSG("EZ1009", msgKey, msgValue);
        return false;
    }
    return true;
}

const void* QuantMatmulActivationQuantMXBasicAPITiling::GetTilingData() const
{
    if (UsesSingleVector()) {
        return &arch92TilingData_;
    }
    return GetBatchMode() == TPL_WITHOUT_BATCH ? static_cast<const void*>(&withoutBatchTilingData_) :
                                                 static_cast<const void*>(&tilingData_);
}

bool QuantMatmulActivationQuantMXBasicAPITiling::CalcBasicBlock()
{
    if (!QuantMatmulActivationQuantHelper<AdaptiveSlidingWindowMXBasicAPITiling>::CalcBasicBlock()) {
        return false;
    }
    if (!UsesSingleVector()) {
        return true;
    }

    adaptiveWin_.baseM = std::min<uint64_t>(adaptiveWin_.baseM, QMMAQ::ARCH92_MAX_TILE_ROWS);
    adaptiveWin_.baseN = std::min<uint64_t>(adaptiveWin_.baseN, QMMAQ::ARCH92_MAX_CUBE_TILE_COLUMNS);
    // The 1:1 kernel uses the ordinary L0A/L0B buffers on both architectures.
    adaptiveWin_.baseK = std::min<uint64_t>(adaptiveWin_.baseK, QMMAQ::ARCH92_MAX_TILE_BASE_K);
    const auto aBytes = GetSizeWithDataType(adaptiveWin_.baseM * adaptiveWin_.baseK, inputParams_.aDtype);
    const auto bBytes = GetSizeWithDataType(adaptiveWin_.baseN * adaptiveWin_.baseK, inputParams_.bDtype);
    const uint64_t accBytes = adaptiveWin_.baseM * adaptiveWin_.baseN * sizeof(float);
    const auto activationType = GetActivationType();
    const bool isDav9201Sigmoid = compileInfo_.npuArch == Ops::Base::DAV_9201 &&
                                  activationType == QMMAQ::ActivationAlg::SIGMOID;
    const uint32_t requiredUbBytes = isDav9201Sigmoid ? QMMAQ::DAV9201_SIGMOID_EPILOGUE_UB_BYTES :
                                                        QMMAQ::ARCH92_EPILOGUE_UB_BYTES;
    const uint64_t availableL0A = compileInfo_.l0aSize / qmmv3_tiling_const::DOUBLE_BUFFER_NUM;
    const uint64_t availableL0B = compileInfo_.l0bSize / qmmv3_tiling_const::DOUBLE_BUFFER_NUM;
    if (aBytes > availableL0A || bBytes > availableL0B || accBytes > compileInfo_.l0cSize ||
        compileInfo_.ubSize < requiredUbBytes) {
        OP_LOGE(inputParams_.opName,
                "Tile exceeds buffer capacity. npuArch=%d activation=%d baseM/N/K=%" PRIu64 "/%" PRIu64 "/%" PRIu64
                ". Required/available bytes: L0A (per buffer)=%" PRIu64 "/%" PRIu64 ", L0B (per buffer)=%" PRIu64
                "/%" PRIu64 ", L0C=%" PRIu64 "/%" PRIu64 ", UB=%u/%" PRIu64 ".",
                static_cast<int32_t>(compileInfo_.npuArch), static_cast<int32_t>(activationType), adaptiveWin_.baseM,
                adaptiveWin_.baseN, adaptiveWin_.baseK, aBytes, availableL0A, bBytes, availableL0B, accBytes,
                compileInfo_.l0cSize, requiredUbBytes, compileInfo_.ubSize);
        return false;
    }
    return true;
}

void QuantMatmulActivationQuantMXBasicAPITiling::AnalyseFullLoadInfo()
{
    if (!UsesSingleVector()) {
        AdaptiveSlidingWindowMXBasicAPITiling::AnalyseFullLoadInfo();
        return;
    }
    // Keep regular tile origins for both SwiGLU halves and for the scale groups.
    LoadBalanceDataReset();
    isAFullLoad_ = false;
    isBFullLoad_ = false;
    isABFullLoad_ = false;
}

void QuantMatmulActivationQuantMXBasicAPITiling::CalcTailRoundBasicBlockSplit()
{
    if (UsesSingleVector()) {
        adaptiveWin_.mTailTile = 1UL;
        adaptiveWin_.nTailTile = 1UL;
        return;
    }
    QuantMatmulActivationQuantHelper<AdaptiveSlidingWindowMXBasicAPITiling>::CalcTailRoundBasicBlockSplit();
}

ge::graphStatus QuantMatmulActivationQuantMXBasicAPITiling::DoLibApiTiling()
{
    // 调用QBMM的Tiling
    auto ret = AdaptiveSlidingWindowMXBasicAPITiling::DoLibApiTiling();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    // Base tile sizes and L1 buffer counts are finalized by DoLibApiTiling.
    // Validate and serialize only now, and propagate any failure to the caller.
    return UpdateTilingData();
}

ge::graphStatus QuantMatmulActivationQuantMXBasicAPITiling::UpdateTilingData()
{
    const auto ret = CopyMatmulTilingData(AdaptiveSlidingWindowMXBasicAPITiling::tilingData_, tilingData_);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    SetQuantParams(tilingData_);
    const auto validateRet = ValidateTilingData();
    if (validateRet != ge::GRAPH_SUCCESS) {
        return validateRet;
    }
    SetFinalTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QuantMatmulActivationQuantMXBasicAPITiling::ValidateTilingData() const
{
    const bool isSwiglu = tilingData_.activationType == QMMAQ::ActivationAlg::SWIGLU;
    const uint64_t baseNAlign = GetMinBaseNAlignSize();
    OP_TILING_CHECK(
        tilingData_.baseN % baseNAlign != 0,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opName, "baseN", std::to_string(tilingData_.baseN).c_str(),
                                              "Invalid base block, "
                                              "baseN should be aligned to the required vector/MMAD boundary."),
        return ge::GRAPH_FAILED);

    if (compileInfo_.npuArch == Ops::Base::DAV_9201 && tilingData_.activationType == QMMAQ::ActivationAlg::SIGMOID) {
        const uint64_t baseM = tilingData_.baseM;
        const uint64_t paddedBaseN = ops::CeilAlign(static_cast<uint64_t>(tilingData_.baseN),
                                                    static_cast<uint64_t>(QMMAQ::DAV9201_SIGMOID_N_ALIGN));
        // The sigmoid epilogue lays out its UB buffers for at most 128 rows by 256 padded columns.
        OP_TILING_CHECK(baseM == 0UL || baseM > QMMAQ::ARCH92_MAX_TILE_ROWS || paddedBaseN == 0UL ||
                            paddedBaseN > QMMAQ::ARCH92_MAX_CUBE_TILE_COLUMNS,
                        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                            inputParams_.opName, "baseM and padded baseN",
                            (std::to_string(baseM) + ", " + std::to_string(paddedBaseN)).c_str(),
                            "The tile exceeds the fixed SigmoidMul UB layout or has an empty dimension."),
                        return ge::GRAPH_FAILED);
    }

    if (!isSwiglu && tilingData_.nTailTile != 0U) {
        const uint64_t ceilDiv = ops::CeilDiv(static_cast<uint64_t>(tilingData_.baseN),
                                              static_cast<uint64_t>(tilingData_.nTailTile));
        OP_TILING_CHECK(ceilDiv % baseNAlign != 0,
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opName, "CeilDiv(baseN, nTailTile)",
                                                              std::to_string(ceilDiv).c_str(),
                                                              "Tail split should align to the required N boundary."),
                        return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

void QuantMatmulActivationQuantMXBasicAPITiling::SetFinalTilingData()
{
    if (UsesSingleVector()) {
        const auto& matmulTiling = AdaptiveSlidingWindowMXBasicAPITiling::tilingData_;
        CopyBatchTilingData(matmulTiling.params, tilingData_);
        arch92TilingData_.matmul = tilingData_;
        arch92TilingData_.windowLen = matmulTiling.adaptiveSlidingWin.windowLen;
        tilingDataSize_ = sizeof(QMMAQ::QMMAQArch92TilingData);
    } else if (GetBatchMode() == TPL_WITHOUT_BATCH) {
        withoutBatchTilingData_ = {tilingData_.m,
                                   tilingData_.n,
                                   tilingData_.k,
                                   tilingData_.kL1,
                                   tilingData_.scaleKL1,
                                   tilingData_.dstTypeMax,
                                   tilingData_.baseM,
                                   tilingData_.baseN,
                                   tilingData_.baseK,
                                   tilingData_.mTailTile,
                                   tilingData_.nTailTile,
                                   tilingData_.mBaseTailSplitCnt,
                                   tilingData_.nBaseTailSplitCnt,
                                   tilingData_.mTailMain,
                                   tilingData_.nTailMain,
                                   tilingData_.nBufferNum,
                                   tilingData_.isBias,
                                   tilingData_.dbL0C,
                                   tilingData_.weightMustHitL2,
                                   tilingData_.activationType,
                                   tilingData_.scaleAlg,
                                   tilingData_.roundMode};
        tilingDataSize_ = sizeof(QMMAQ::QMMAQWithoutBatchTilingData);
    } else {
        CopyBatchTilingData(AdaptiveSlidingWindowMXBasicAPITiling::tilingData_.params, tilingData_);
        tilingDataSize_ = sizeof(QMMAQ::QMMAQTilingData);
    }
}

uint64_t QuantMatmulActivationQuantMXBasicAPITiling::GetFullLoadMode() const
{
    return isAFullLoad_ ? TPL_A_FULLLOAD : TPL_NO_FULLLOAD;
}

uint64_t QuantMatmulActivationQuantMXBasicAPITiling::GetEpilogueType() const
{
    if (tilingData_.activationType == QMMAQ::ActivationAlg::SWIGLU) {
        return TPL_EPILOGUE_SWIGLU;
    }
    if (tilingData_.activationType == QMMAQ::ActivationAlg::SILU) {
        return TPL_EPILOGUE_SILU;
    }
    if (tilingData_.activationType == QMMAQ::ActivationAlg::SIGMOID) {
        return TPL_EPILOGUE_SIGMOID_MUL;
    }
    return TPL_EPILOGUE_GELU;
}

uint64_t QuantMatmulActivationQuantMXBasicAPITiling::GetTilingKey() const
{
    return GET_TPL_TILING_KEY(static_cast<uint64_t>(inputParams_.transA), static_cast<uint64_t>(inputParams_.transB),
                              GetBatchMode(), GetFullLoadMode(), GetEpilogueType());
}

uint64_t QuantMatmulActivationQuantMXBasicAPITiling::GetBatchMode() const
{
    return !UsesSingleVector() && inputParams_.batchA == 1UL && inputParams_.batchB == 1UL &&
                   inputParams_.batchC == 1UL ?
               TPL_WITHOUT_BATCH :
               TPL_WITH_BATCH;
}

// 为算子QuantMatmulActivationQuant注册Tiling类QuantMatmulActivationQuantMXBasicAPITiling，唯一Tiling实现
REGISTER_TILING_TEMPLATE_WITH_ARCH(QuantMatmulActivationQuant, QuantMatmulActivationQuantMXBasicAPITiling,
                                   supportedNpuArch, MX_BASIC_API_TILING_PRIORITY);

} // namespace optiling
