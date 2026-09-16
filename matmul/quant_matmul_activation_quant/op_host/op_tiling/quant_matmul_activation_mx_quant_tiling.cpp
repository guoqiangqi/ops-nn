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
 * \brief MX matmul activation quantization tiling and epilogue resource validation.
 */
#include <algorithm>
#include <vector>
#include "quant_matmul_activation_mx_quant_tiling.h"
#include "op_host/tiling_templates_registry.h"
#include "../../op_kernel/arch35/quant_matmul_activation_quant_tiling_key.h"

using namespace QuantMatmulActivationQuantArch35TilingKey;

namespace {
constexpr int32_t MX_BASIC_API_TILING_PRIORITY = 0;
constexpr uint64_t SWIGLU_SCALE_ROW_BYTES = 32UL;
constexpr uint64_t SWIGLU_BIAS_TABLE_BYTES = 4UL * 1024UL; // Ascend950 BiasTable capacity.
// BlockEpilogueSwigluMxQuant's fixed input/output, BF16 scratch and scale buffers.
// The FP32 path keeps activation intermediates in registers; bias is handled by Cube.
constexpr uint64_t SWIGLU_FIXED_UB_BYTES = QuantMatmulActivationQuantTilingConstant::SWIGLU_MX_MAX_SINGLE_MN *
                                               (QuantMatmulActivationQuantTilingConstant::SWIGLU_BRANCH_COUNT *
                                                    sizeof(float) +
                                                sizeof(uint8_t) + sizeof(uint16_t)) +
                                           QuantMatmulActivationQuantTilingConstant::SWIGLU_MX_MAX_SINGLE_MN /
                                               optiling::qmmv3_tiling_const::MX_GROUP_SIZE *
                                               (sizeof(uint8_t) + sizeof(uint16_t) + sizeof(uint16_t));
const std::vector<int32_t> supportedNpuArch = {static_cast<int32_t>(NpuArch::DAV_3510)};
} // namespace

namespace optiling {

QuantMatmulActivationQuantMXBasicAPITiling::QuantMatmulActivationQuantMXBasicAPITiling(gert::TilingContext* context)
    : QuantMatmulActivationQuantHelper<AdaptiveSlidingWindowMXBasicAPITiling>(context)
{
    Reset();
}

void QuantMatmulActivationQuantMXBasicAPITiling::Reset()
{
    ResetActivationQuantTilingData(tilingData_);
    withoutBatchTilingData_ = {};
    useWithoutBatchTilingData_ = false;
    tilingDataSize_ = sizeof(QMMAQ::QMMAQTilingData);
}

bool QuantMatmulActivationQuantMXBasicAPITiling::IsCapable() { return IsMxQuant(); }

bool QuantMatmulActivationQuantMXBasicAPITiling::CheckCoreNum() const
{
    // CoreNum==0 is rejected by the common platform-info checks before DoOpTiling().
    if (compileInfo_.aivNum != qmmv3_tiling_const::CORE_RATIO * compileInfo_.aicNum) {
        OP_LOGE(inputParams_.opName,
                "For QuantMatmulActivationQuant MX template, aicNum:aivNum should be 1:2, actual aicNum: %u, "
                "aivNum: %u.",
                compileInfo_.aicNum, compileInfo_.aivNum);
        return false;
    }
    return true;
}

const void* QuantMatmulActivationQuantMXBasicAPITiling::GetTilingData() const
{
    return GetBatchMode() == TPL_WITHOUT_BATCH ? static_cast<const void*>(&withoutBatchTilingData_) :
                                                 static_cast<const void*>(&tilingData_);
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
    // Keep only the fields consumed by the activation/quantization kernels.
    const auto ret = CopyMatmulTilingData(AdaptiveSlidingWindowMXBasicAPITiling::tilingData_, tilingData_);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    tilingDataSize_ = sizeof(QMMAQ::QMMAQTilingData);

    // 设置Quant部分的TilingData
    SetQuantParams(tilingData_);

    const bool isSwiglu = tilingData_.activationType == QMMAQ::ActivationAlg::SWIGLU;
    const uint64_t baseNAlign = isSwiglu ? SWIGLU_BASEN_ALIGN : GELU_BASEN_ALIGN;
    OP_TILING_CHECK(
        tilingData_.baseN % baseNAlign != 0,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opName, "baseN", std::to_string(tilingData_.baseN).c_str(),
                                              "Invalid base block, "
                                              "baseN should be aligned to the required vector/MMAD boundary."),
        return ge::GRAPH_FAILED);

    OP_TILING_CHECK(isSwiglu && static_cast<uint64_t>(tilingData_.baseM) *
                                        (static_cast<uint64_t>(tilingData_.baseN) / SWIGLU_BRANCH_COUNT) >
                                    SWIGLU_MX_MAX_SINGLE_MN,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opName, "baseM*baseN/2", "too large",
                                                          "SwiGLU MX vector epilogue UB capacity is exceeded"),
                    return ge::GRAPH_FAILED);

    if (isSwiglu) {
        const auto& mm = tilingData_;
        const uint64_t rowsPerAiv = ops::CeilDiv(static_cast<uint64_t>(mm.baseM), qmmv3_tiling_const::CORE_RATIO);
        const uint64_t outputBaseN = static_cast<uint64_t>(mm.baseN) / SWIGLU_BRANCH_COUNT;
        const uint64_t ubRequired = SWIGLU_FIXED_UB_BYTES + rowsPerAiv * SWIGLU_SCALE_ROW_BYTES;
        OP_TILING_CHECK(outputBaseN > SWIGLU_MX_MAX_SINGLE_MN / CUBE_BLOCK || ubRequired > aicoreParams_.ubSize,
                        OP_LOGE(inputParams_.opName,
                                "SwiGLU epilogue exceeds UB capacity: baseM=%u, baseN=%u, "
                                "required=%lu, available=%lu",
                                mm.baseM, mm.baseN, ubRequired, aicoreParams_.ubSize),
                        return ge::GRAPH_FAILED);
        const uint64_t inputTileElements = ops::CeilAlign(static_cast<uint64_t>(mm.baseM),
                                                          qmmv3_tiling_const::CORE_RATIO) *
                                           mm.baseN;
        OP_TILING_CHECK(
            inputTileElements > SWIGLU_MX_MAX_SINGLE_MN * SWIGLU_BRANCH_COUNT,
            OP_LOGE(inputParams_.opName, "SwiGLU input UB exceeds capacity: baseM=%u, baseN=%u", mm.baseM, mm.baseN),
            return ge::GRAPH_FAILED);
        const uint64_t l0bPerBuffer = ops::CeilAlign(static_cast<uint64_t>(mm.baseK),
                                                     qmmv3_tiling_const::MXFP_DIVISOR_SIZE) *
                                      mm.baseN;
        OP_TILING_CHECK(l0bPerBuffer > compileInfo_.l0bSize / qmmv3_tiling_const::DOUBLE_BUFFER_NUM,
                        OP_LOGE(inputParams_.opName, "SwiGLU B tile exceeds L0B capacity"), return ge::GRAPH_FAILED);
        const uint64_t l0cPerBuffer = ops::CeilAlign(static_cast<uint64_t>(mm.baseM), CUBE_BLOCK) * mm.baseN *
                                      sizeof(float);
        OP_TILING_CHECK(l0cPerBuffer > aicoreParams_.l0cSize / qmmv3_tiling_const::DOUBLE_BUFFER_NUM,
                        OP_LOGE(inputParams_.opName, "SwiGLU concat-N L0C buffer exceeds capacity"),
                        return ge::GRAPH_FAILED);
        OP_TILING_CHECK(mm.nBufferNum < qmmv3_tiling_const::L1_TWO_BUFFER ||
                            mm.nBufferNum > qmmv3_tiling_const::L1_FOUR_BUFFER || mm.kL1 == 0 || mm.scaleKL1 < mm.kL1 ||
                            mm.scaleKL1 % mm.kL1 != 0,
                        OP_LOGE(inputParams_.opName, "Invalid SwiGLU QBMM L1 tiling"), return ge::GRAPH_FAILED);
        // The QBMM L1 estimate uses baseN. With N divisible by 64, the two WeightNZ halves
        // occupy at most baseN columns; only A full-load needs an extra M alignment check.
        if (isAFullLoad_ && mm.baseM % CUBE_BLOCK != 0) {
            const uint64_t alignedK = ops::CeilAlign(static_cast<uint64_t>(mm.k),
                                                     qmmv3_tiling_const::MXFP_DIVISOR_SIZE);
            const uint64_t fullLoadA = ops::CeilAlign(static_cast<uint64_t>(mm.baseM), CUBE_BLOCK) * alignedK +
                                       static_cast<uint64_t>(mm.baseM) * alignedK /
                                           qmmv3_tiling_const::MXFP_DIVISOR_SIZE * MXFP_MULTI_BASE_SIZE;
            const uint64_t dataPerBuffer = static_cast<uint64_t>(mm.baseN) * mm.kL1;
            const uint64_t scaleK = ops::CeilDiv(static_cast<uint64_t>(mm.scaleKL1),
                                                 qmmv3_tiling_const::MXFP_DIVISOR_SIZE) *
                                    MXFP_MULTI_BASE_SIZE;
            const uint64_t scaleAndBias = static_cast<uint64_t>(mm.baseN) *
                                          (scaleK + (mm.isBias ? sizeof(float) : 0UL));
            const uint64_t frontL1 = dataPerBuffer * ((mm.nBufferNum + 1UL) / qmmv3_tiling_const::NUM_HALF) +
                                     scaleAndBias + fullLoadA;
            const uint64_t backL1 = dataPerBuffer * (mm.nBufferNum / qmmv3_tiling_const::NUM_HALF) + scaleAndBias;
            OP_TILING_CHECK(
                std::max(aicoreParams_.l1Size / qmmv3_tiling_const::NUM_HALF, frontL1) + backL1 > aicoreParams_.l1Size,
                OP_LOGE(inputParams_.opName, "SwiGLU A full-load L1 buffers exceed capacity"), return ge::GRAPH_FAILED);
        }
        OP_TILING_CHECK(
            mm.isBias && static_cast<uint64_t>(mm.baseN) * sizeof(float) * qmmv3_tiling_const::DOUBLE_BUFFER_NUM >
                             SWIGLU_BIAS_TABLE_BYTES,
            OP_LOGE(inputParams_.opName, "SwiGLU concat-N bias exceeds double-buffered BiasTable capacity"),
            return ge::GRAPH_FAILED);
        OP_LOGD(inputParams_.opName, "SwiGLU tile baseM=%u baseN=%u baseNOut=%lu m_aiv=%lu UB=%lu", mm.baseM, mm.baseN,
                outputBaseN, rowsPerAiv, ubRequired);
    }

    if (!isSwiglu && tilingData_.nTailTile != 0) {
        uint64_t nTailTile = tilingData_.nTailTile;
        uint64_t baseN = tilingData_.baseN;
        uint64_t ceilDiv = ops::CeilDiv(baseN, nTailTile);
        OP_TILING_CHECK(ceilDiv % GELU_BASEN_ALIGN != 0,
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opName, "CeilDiv(baseN, nTailTile)",
                                                              std::to_string(ceilDiv).c_str(),
                                                              "CeilDiv(baseN, nTailTile) should be aligned to 32."),
                        return ge::GRAPH_FAILED);
    }

    if (GetBatchMode() == TPL_WITHOUT_BATCH) {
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
    return ge::GRAPH_SUCCESS;
}

uint64_t QuantMatmulActivationQuantMXBasicAPITiling::GetKernelType() const
{
    if (tilingData_.activationType == QMMAQ::ActivationAlg::SWIGLU) {
        return isAFullLoad_ ? TPL_SWIGLU_FULLLOAD : TPL_SWIGLU_NO_FULLLOAD;
    }
    return isAFullLoad_ ? TPL_GELU_FULLLOAD : TPL_GELU_NO_FULLLOAD;
}

uint64_t QuantMatmulActivationQuantMXBasicAPITiling::GetTilingKey() const
{
    return GET_TPL_TILING_KEY(static_cast<uint64_t>(inputParams_.transA), static_cast<uint64_t>(inputParams_.transB),
                              GetBatchMode(), GetKernelType());
}

uint64_t QuantMatmulActivationQuantMXBasicAPITiling::GetBatchMode() const
{
    return inputParams_.batchA == 1UL && inputParams_.batchB == 1UL && inputParams_.batchC == 1UL ? TPL_WITHOUT_BATCH :
                                                                                                    TPL_WITH_BATCH;
}

// 为算子QuantMatmulActivationQuant注册Tiling类QuantMatmulActivationQuantMXBasicAPITiling，唯一Tiling实现
REGISTER_TILING_TEMPLATE_WITH_ARCH(QuantMatmulActivationQuant, QuantMatmulActivationQuantMXBasicAPITiling,
                                   supportedNpuArch, MX_BASIC_API_TILING_PRIORITY);

} // namespace optiling
