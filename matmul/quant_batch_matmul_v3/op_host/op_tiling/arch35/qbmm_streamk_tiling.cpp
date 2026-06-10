/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file qbmm_streamk_tiling.cpp
 * \brief
 */
#include "qbmm_streamk_tiling.h"

#include <algorithm>

#include "base_block_calculator.h"
#include "common/op_host/op_tiling/tiling_type.h"
#include "error_util.h"
#include "l1_tiling_data_calculator.h"
#include "log/log.h"
#include "op_host/tiling_templates_registry.h"
#include "quant_batch_matmul_v3_tiling_strategy.h"

using namespace QuantBatchMatmulV3Arch35TilingKey;

namespace {
constexpr uint64_t BASIC_BLOCK_SIZE_256 = 256UL;
constexpr uint64_t BASIC_BLOCK_K_128_BYTE = 128UL;
constexpr uint64_t BASIC_BLOCK_K_256_BYTE = 256UL;
constexpr uint64_t STREAM_K_MIN_K_THRESHOLD = 8192UL;
constexpr uint64_t MX_GROUP_SIZE = 32UL;
constexpr uint64_t RPC_WORKSIZE = 16UL;
constexpr uint32_t DATA_SIZE_L0C = 4U;
constexpr uint32_t DB_SIZE = 2U;
constexpr uint32_t L1_TWO_BUFFER = 2U;
constexpr uint32_t L1_FOUR_BUFFER = 4U;
constexpr uint32_t SCALER_FACTOR_MIN = 1U;
constexpr uint32_t SCALER_FACTOR_MAX = 127U;

const std::vector<int32_t> supportedNpuArch = {static_cast<int32_t>(NpuArch::DAV_3510)};
constexpr int32_t TILING_PRIORITY = optiling::strategy::MX_STREAMK;
} // namespace

namespace optiling {

QBMMV3StreamKTiling::QBMMV3StreamKTiling(gert::TilingContext* context)
    : QuantBatchMatmulV3TilingBase(context, false), tilingData_(tilingDataSelf_)
{
    Reset();
}

void QBMMV3StreamKTiling::Reset()
{
    isBf16Opt_ = false;
    isUbQuant_ = false;
    if (!isTilingOut_) {
        tilingData_ = DequantBmm::QuantBatchMatmulV3BasicAPITilingData();
        if (context_ != nullptr && context_->GetRawTilingData() != nullptr &&
            context_->GetRawTilingData()->GetData() != nullptr) {
            (void)memset_s(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity(), 0,
                           context_->GetRawTilingData()->GetCapacity());
        }
    }
}

ge::graphStatus QBMMV3StreamKTiling::GetPlatformInfo()
{
    OP_LOGE_IF(!SetPlatformInfoForTiling(), ge::GRAPH_FAILED, inputParams_.opName, "SetPlatformInfo failed.");
    OP_TILING_CHECK(
        aicoreParams_.aicNum == 0UL || aicoreParams_.l1Size == 0UL || aicoreParams_.l0cSize == 0UL,
        CUBE_INNER_ERR_REPORT(
            inputParams_.opName, "CoreNum/L1Size/L0cSize should not be 0. CoreNum: %lu, L1Size: %lu, L0cSize: %lu.",
            aicoreParams_.aicNum, aicoreParams_.l1Size, aicoreParams_.l0cSize),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QBMMV3StreamKTiling::GetShapeAttrsInfo()
{
    inputParams_.Reset();
    tilingDataSize_ = sizeof(DequantBmm::QuantBatchMatmulV3BasicAPITilingData);
    return QuantBatchMatmulV3TilingBase::GetShapeAttrsInfo();
}

bool QBMMV3StreamKTiling::CheckDtype() const
{
    return QuantBatchMatMulV3TilingUtil::CheckDtype(context_, inputParams_, compileInfo_);
}

bool QBMMV3StreamKTiling::CheckShape(const std::vector<gert::Shape*>& mandatoryShape,
                                    const gert::StorageShape* biasShape,
                                    const gert::StorageShape* pertokenShape,
                                    const std::vector<int64_t>& dimValueOfMKN) const
{
    return QuantBatchMatMulV3TilingUtil::CheckShape(
        context_, inputParams_, compileInfo_, mandatoryShape, biasShape, pertokenShape, dimValueOfMKN);
}

bool QBMMV3StreamKTiling::IsMxInput() const
{
    bool isMxfp8 = (inputParams_.aDtype == ge::DT_FLOAT8_E4M3FN || inputParams_.aDtype == ge::DT_FLOAT8_E5M2) &&
                   (inputParams_.bDtype == ge::DT_FLOAT8_E4M3FN || inputParams_.bDtype == ge::DT_FLOAT8_E5M2) &&
                   inputParams_.isMxPerGroup;
    bool isMxfp4 = inputParams_.isMxPerGroup && inputParams_.aDtype == ge::DT_FLOAT4_E2M1 &&
                   inputParams_.bDtype == ge::DT_FLOAT4_E2M1;
    return isMxfp8 || isMxfp4;
}

bool QBMMV3StreamKTiling::CheckStreamKSKTiling() const
{
    uint64_t dtypeSize = static_cast<uint64_t>(ge::GetSizeByDataType(inputParams_.aDtype));
    if (inputParams_.aDtype == ge::DT_FLOAT4_E2M1 || inputParams_.aDtype == ge::DT_FLOAT4_E1M2) {
        dtypeSize = 1UL;
    }
    OP_TILING_CHECK(dtypeSize == 0UL, CUBE_INNER_ERR_REPORT(inputParams_.opName, "Invalid StreamK dtype size."),
                    return false);
    uint64_t kThreshold = std::max(STREAM_K_MIN_K_THRESHOLD, aicoreParams_.aicNum * BASIC_BLOCK_K_256_BYTE) / dtypeSize;
    if (ops::CeilAlign(inputParams_.kSize, BASIC_BLOCK_SIZE_256) < kThreshold) {
        OP_LOGD(inputParams_.opName, "QBMM StreamK SK reject: kSize=%lu threshold=%lu.", inputParams_.kSize, kThreshold);
        return false;
    }
    uint64_t mCnt = ops::CeilDiv(inputParams_.mSize, BASIC_BLOCK_SIZE_256);
    uint64_t nCnt = ops::CeilDiv(inputParams_.nSize, BASIC_BLOCK_SIZE_256);
    uint64_t totalMNCnt = inputParams_.batchC * mCnt * nCnt;
    if (totalMNCnt > aicoreParams_.aicNum / DB_SIZE) {
        OP_LOGD(inputParams_.opName, "QBMM StreamK SK reject: totalMNCnt=%lu coreHalf=%lu.", totalMNCnt,
                aicoreParams_.aicNum / DB_SIZE);
        return false;
    }
    OP_LOGI(inputParams_.opName, "QBMM StreamK SK capable: mCnt=%lu nCnt=%lu batch=%lu totalMNCnt=%lu k=%lu.",
            mCnt, nCnt, inputParams_.batchC, totalMNCnt, inputParams_.kSize);
    return true;
}

bool QBMMV3StreamKTiling::CheckStreamKDPSKTiling() const
{
    uint64_t dtypeSize = static_cast<uint64_t>(ge::GetSizeByDataType(inputParams_.aDtype));
    if (inputParams_.aDtype == ge::DT_FLOAT4_E2M1 || inputParams_.aDtype == ge::DT_FLOAT4_E1M2) {
        dtypeSize = 1UL;
    }
    OP_TILING_CHECK(dtypeSize == 0UL, CUBE_INNER_ERR_REPORT(inputParams_.opName, "Invalid StreamK dtype size."),
                    return false);
    uint64_t kThreshold = std::max(STREAM_K_MIN_K_THRESHOLD, aicoreParams_.aicNum * BASIC_BLOCK_K_128_BYTE) / dtypeSize;
    if (inputParams_.mSize % BASIC_BLOCK_SIZE_256 != 0UL || inputParams_.nSize % BASIC_BLOCK_SIZE_256 != 0UL ||
        inputParams_.kSize < kThreshold) {
        OP_LOGD(inputParams_.opName, "QBMM StreamK tail reject: M/N not 256-aligned or kSize=%lu threshold=%lu.",
                inputParams_.kSize, kThreshold);
        return false;
    }
    uint64_t mCnt = ops::CeilDiv(inputParams_.mSize, BASIC_BLOCK_SIZE_256);
    uint64_t nCnt = ops::CeilDiv(inputParams_.nSize, BASIC_BLOCK_SIZE_256);
    uint64_t totalMNCnt = inputParams_.batchC * mCnt * nCnt;
    uint64_t tailMnCnt = totalMNCnt % aicoreParams_.aicNum;
    bool capable = totalMNCnt >= aicoreParams_.aicNum && tailMnCnt != 0UL && tailMnCnt <= aicoreParams_.aicNum / DB_SIZE;
    OP_LOGI(inputParams_.opName,
            "QBMM StreamK tail check: capable=%d mCnt=%lu nCnt=%lu batch=%lu totalMNCnt=%lu tailMnCnt=%lu.",
            capable, mCnt, nCnt, inputParams_.batchC, totalMNCnt, tailMnCnt);
    return capable;
}

bool QBMMV3StreamKTiling::IsCapable()
{
    if (!IsMxInput()) {
        OP_LOGD(inputParams_.opName, "QBMM StreamK only supports MX per-group input.");
        return false;
    }
    if (inputParams_.aFormat != ge::FORMAT_ND || inputParams_.bFormat != ge::FORMAT_ND ||
        inputParams_.cFormat != ge::FORMAT_ND) {
        OP_LOGD(inputParams_.opName, "QBMM StreamK only supports ND A/B/C format.");
        return false;
    }
    if (compileInfo_.aivNum != compileInfo_.aicNum * DB_SIZE) {
        OP_LOGD(inputParams_.opName, "QBMM StreamK only supports aivNum == aicNum * 2, aiv=%lu aic=%lu.",
                compileInfo_.aivNum, compileInfo_.aicNum);
        return false;
    }
    OP_LOGI(inputParams_.opName, "QBMM StreamK capability gate bypassed for debug: force MX StreamK template after support checks.");
    return true;
}

bool QBMMV3StreamKTiling::CalcBaseBlock()
{
    BaseBlockCalculator calculator(inputParams_, compileInfo_, inputParams_.batchC);
    if (!calculator.Compute(BaseBlockMode::STREAMK)) {
        return false;
    }
    const BaseBlockRes& baseBlockRes = calculator.GetOutput();
    basicTiling_.baseM = static_cast<uint32_t>(baseBlockRes.baseM);
    basicTiling_.baseN = static_cast<uint32_t>(baseBlockRes.baseN);
    basicTiling_.baseK = static_cast<uint32_t>(baseBlockRes.baseK);
    basicTiling_.singleCoreM = std::min(inputParams_.mSize, baseBlockRes.baseM);
    basicTiling_.singleCoreN = std::min(inputParams_.nSize, baseBlockRes.baseN);
    basicTiling_.singleCoreK = static_cast<uint32_t>(baseBlockRes.singleCoreK);
    mCnt_ = baseBlockRes.mCnt;
    nCnt_ = baseBlockRes.nCnt;
    mnCnt_ = baseBlockRes.mnCnt;
    streamKCnt_ = baseBlockRes.streamKCnt;
    basicTiling_.usedCoreNum = static_cast<uint32_t>(aicoreParams_.aicNum);
    basicTiling_.stepM = 1U;
    basicTiling_.stepN = 1U;
    basicTiling_.iterateOrder = 0U;
    basicTiling_.dbL0c =
        basicTiling_.baseM * basicTiling_.baseN * DATA_SIZE_L0C * DB_SIZE <= aicoreParams_.l0cSize ? DB_SIZE : 1U;
    OP_LOGI(inputParams_.opName,
            "QBMM StreamK CalcBaseBlock: usedCore=%u baseM=%u baseN=%u baseK=%u singleCoreK=%u mCnt=%lu nCnt=%lu mnCnt=%lu streamKCnt=%lu dbL0c=%u.",
            basicTiling_.usedCoreNum, basicTiling_.baseM, basicTiling_.baseN, basicTiling_.baseK,
            basicTiling_.singleCoreK, mCnt_, nCnt_, mnCnt_, streamKCnt_, basicTiling_.dbL0c);
    return true;
}

bool QBMMV3StreamKTiling::CalcL1Tiling()
{
    L1TilingDataCalculator l1Calculator(inputParams_, compileInfo_, basicTiling_.baseM, basicTiling_.baseN,
                                        basicTiling_.baseK, basicTiling_.singleCoreK);
    if (!l1Calculator.Compute(L1TilingMode::STREAMK)) {
        return false;
    }
    const L1TilingData& l1TilingData = l1Calculator.GetOutput();
    basicTiling_.depthA1 = static_cast<uint32_t>(l1TilingData.depthKa_);
    basicTiling_.depthB1 = static_cast<uint32_t>(l1TilingData.depthKb_);
    basicTiling_.stepKa = static_cast<uint32_t>(l1TilingData.stepKa_);
    basicTiling_.stepKb = static_cast<uint32_t>(l1TilingData.stepKb_);
    basicTiling_.scaleFactorA = static_cast<uint32_t>(l1TilingData.scaleFactorA_);
    basicTiling_.scaleFactorB = static_cast<uint32_t>(l1TilingData.scaleFactorB_);
    kL1_ = std::min(static_cast<uint64_t>(basicTiling_.stepKa) * basicTiling_.baseK,
                    static_cast<uint64_t>(basicTiling_.singleCoreK));
    OP_LOGI(inputParams_.opName,
            "QBMM StreamK CalcL1Tiling: depthA1=%u depthB1=%u stepKa=%u stepKb=%u kL1=%lu scaleFactorA=%u scaleFactorB=%u.",
            basicTiling_.depthA1, basicTiling_.depthB1, basicTiling_.stepKa, basicTiling_.stepKb, kL1_,
            basicTiling_.scaleFactorA, basicTiling_.scaleFactorB);
    return true;
}

ge::graphStatus QBMMV3StreamKTiling::DoOpTiling()
{
    if (!CalcBaseBlock()) {
        OP_LOGE(inputParams_.opName, "QBMM StreamK CalcBaseBlock failed.");
        return ge::GRAPH_FAILED;
    }
    if (!CalcL1Tiling()) {
        OP_LOGE(inputParams_.opName, "QBMM StreamK CalcL1Tiling failed.");
        return ge::GRAPH_FAILED;
    }
    SetTilingData();
    return ge::GRAPH_SUCCESS;
}

void QBMMV3StreamKTiling::CalculateNBufferNum4MX()
{
    uint64_t usedL1Size = GetSizeWithDataType(static_cast<uint64_t>(basicTiling_.baseN) * kL1_, inputParams_.bDtype) *
                          L1_FOUR_BUFFER;
    usedL1Size += GetSizeWithDataType(
                      static_cast<uint64_t>(basicTiling_.baseN) * ops::CeilDiv(kL1_, MX_GROUP_SIZE),
                      inputParams_.scaleDtype) *
                  L1_TWO_BUFFER;
    if (inputParams_.hasBias) {
        usedL1Size += GetSizeWithDataType(static_cast<uint64_t>(basicTiling_.baseN), inputParams_.biasDtype) *
                      L1_TWO_BUFFER;
    }
    usedL1Size += GetSizeWithDataType(static_cast<uint64_t>(basicTiling_.baseM) * kL1_, inputParams_.aDtype) *
                  L1_FOUR_BUFFER;
    usedL1Size += GetSizeWithDataType(
                      static_cast<uint64_t>(basicTiling_.baseM) * ops::CeilDiv(kL1_, MX_GROUP_SIZE),
                      inputParams_.perTokenScaleDtype) *
                  L1_TWO_BUFFER;
    tilingData_.matmulTiling.nBufferNum = usedL1Size < aicoreParams_.l1Size ? L1_FOUR_BUFFER : L1_TWO_BUFFER;
    OP_LOGI(inputParams_.opName, "QBMM StreamK nBufferNum=%u usedL1Size=%lu l1Size=%lu.",
            tilingData_.matmulTiling.nBufferNum, usedL1Size, aicoreParams_.l1Size);
}

void QBMMV3StreamKTiling::SetTilingData()
{
    QuantBatchMatMulV3TilingUtil::SetCommonTilingData(inputParams_, tilingData_);
    tilingData_.params.x1QuantMode = static_cast<uint32_t>(BasicQuantMode::MX_PERGROUP_MODE);
    tilingData_.params.x2QuantMode = static_cast<uint32_t>(BasicQuantMode::MX_PERGROUP_MODE);
    tilingData_.matmulTiling.m = static_cast<uint32_t>(inputParams_.mSize);
    tilingData_.matmulTiling.n = static_cast<uint32_t>(inputParams_.nSize);
    tilingData_.matmulTiling.k = static_cast<uint32_t>(inputParams_.kSize);
    tilingData_.matmulTiling.baseM = basicTiling_.baseM;
    tilingData_.matmulTiling.baseN = basicTiling_.baseN;
    tilingData_.matmulTiling.baseK = basicTiling_.baseK;
    tilingData_.matmulTiling.singleCoreK = basicTiling_.singleCoreK;
    tilingData_.matmulTiling.kL1 = static_cast<uint32_t>(kL1_);
    tilingData_.matmulTiling.usedCoreNum = basicTiling_.usedCoreNum;
    tilingData_.matmulTiling.isBias = inputParams_.hasBias ? 1U : 0U;
    tilingData_.matmulTiling.dbL0C = static_cast<uint8_t>(basicTiling_.dbL0c);
    tilingData_.matmulTiling.stepKa = static_cast<uint16_t>(std::min(basicTiling_.stepKa, basicTiling_.stepKb));
    tilingData_.matmulTiling.stepKb = tilingData_.matmulTiling.stepKa;
    tilingData_.matmulTiling.scaleKL1 = static_cast<uint32_t>(kL1_);
    tilingData_.matmulTiling.scaleFactorA =
        basicTiling_.scaleFactorA >= SCALER_FACTOR_MIN && basicTiling_.scaleFactorA <= SCALER_FACTOR_MAX ?
            static_cast<uint16_t>(basicTiling_.scaleFactorA) :
            static_cast<uint16_t>(SCALER_FACTOR_MIN);
    tilingData_.matmulTiling.scaleFactorB =
        basicTiling_.scaleFactorB >= SCALER_FACTOR_MIN && basicTiling_.scaleFactorB <= SCALER_FACTOR_MAX ?
            static_cast<uint16_t>(basicTiling_.scaleFactorB) :
            static_cast<uint16_t>(SCALER_FACTOR_MIN);
    CalculateNBufferNum4MX();
    tilingData_.adaptiveSlidingWin.mTailTile = 1U;
    tilingData_.adaptiveSlidingWin.nTailTile = 1U;
    tilingData_.adaptiveSlidingWin.mBaseTailSplitCnt = 1U;
    tilingData_.adaptiveSlidingWin.nBaseTailSplitCnt = 1U;
    tilingData_.adaptiveSlidingWin.mTailMain = 0U;
    tilingData_.adaptiveSlidingWin.nTailMain = 0U;
    OP_LOGI(inputParams_.opName,
            "QBMM StreamK SetTilingData: M=%u N=%u K=%u baseM=%u baseN=%u baseK=%u singleCoreK=%u kL1=%u usedCore=%u stepK=%u nBuffer=%u.",
            tilingData_.matmulTiling.m, tilingData_.matmulTiling.n, tilingData_.matmulTiling.k,
            tilingData_.matmulTiling.baseM, tilingData_.matmulTiling.baseN, tilingData_.matmulTiling.baseK,
            tilingData_.matmulTiling.singleCoreK, tilingData_.matmulTiling.kL1,
            tilingData_.matmulTiling.usedCoreNum, tilingData_.matmulTiling.stepKa,
            tilingData_.matmulTiling.nBufferNum);
}

ge::graphStatus QBMMV3StreamKTiling::DoLibApiTiling()
{
    SetTilingData();
    return ge::GRAPH_SUCCESS;
}

uint64_t QBMMV3StreamKTiling::GetBiasMode() const
{
    return QuantBatchMatMulV3TilingUtil::GetBiasMode(inputParams_);
}

uint64_t QBMMV3StreamKTiling::GetKernelType() const
{
    return QuantBatchMatMulV3TilingUtil::GetKernelType(inputParams_, basicTiling_, false, false, false, false);
}

uint64_t QBMMV3StreamKTiling::GetTilingKey() const
{
    return GET_TPL_TILING_KEY(static_cast<uint64_t>(inputParams_.transA), static_cast<uint64_t>(inputParams_.transB),
                              GetBiasMode(), GetKernelType());
}

ge::graphStatus QBMMV3StreamKTiling::GetWorkspaceSize()
{
    workspaceSize_ = inputParams_.libApiWorkSpaceSize +
                     aicoreParams_.aicNum * BASIC_BLOCK_SIZE_256 * BASIC_BLOCK_SIZE_256 * DATA_SIZE_L0C +
                     RPC_WORKSIZE * MB_SIZE;
    OP_LOGI(inputParams_.opName, "QBMM StreamK workspace size is %zu.", workspaceSize_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QBMMV3StreamKTiling::PostTiling()
{
    OP_TILING_CHECK(tilingDataSize_ % sizeof(uint64_t) != 0UL,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName, "Tiling data size[%zu] is not aligned to 8.",
                                          tilingDataSize_),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(context_->GetRawTilingData()->GetCapacity() < tilingDataSize_,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                          "context tiling data capacity %zu < actual tiling data size %zu.",
                                          context_->GetRawTilingData()->GetCapacity(), tilingDataSize_),
                    return ge::GRAPH_FAILED);
    errno_t ret = memcpy_s(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity(),
                           reinterpret_cast<void*>(&tilingData_), tilingDataSize_);
    if (ret != EOK) {
        OP_LOGE(context_->GetNodeName(), "Failed to copy memory with memcpy_s, ret=%d.", ret);
        return ge::GRAPH_FAILED;
    }
    context_->SetBlockDim(basicTiling_.usedCoreNum);
    context_->GetRawTilingData()->SetDataSize(tilingDataSize_);
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = workspaceSize_;
    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE_WITH_ARCH(QuantBatchMatmulV3, QBMMV3StreamKTiling, supportedNpuArch, TILING_PRIORITY);
} // namespace optiling
