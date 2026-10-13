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
 * \file quant_batch_matmul_inplace_add_mx_basic_api_tiling.cpp
 * \brief
 */
#include <vector>
#include "quant_batch_matmul_inplace_add_mx_basic_api_tiling.h"
#include "op_host/tiling_templates_registry.h"
#include "../../op_kernel/arch35/quant_batch_matmul_inplace_add_tiling_key.h"

using namespace QuantBatchMatmulInplaceAddArch35TilingKey;

namespace {
constexpr int32_t MX_BASIC_API_TILING_PRIORITY = 0;
const std::vector<int32_t> supportedNpuArch = {static_cast<int32_t>(NpuArch::DAV_3510)};

struct MxInplaceTilingConfig {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint16_t baseM;
    uint32_t scaleKL1;
};

// Validated with 32 Cube cores and the original atomic-output L2 policy.
constexpr uint32_t TUNED_AIC_NUM = 32;
constexpr uint16_t TUNED_BASE_MN = 256;
constexpr uint16_t TUNED_BASE_K = 128;
constexpr uint32_t TUNED_L1_K = 256;
constexpr uint8_t TUNED_L1_BUFFER_NUM = 3;
constexpr uint32_t MX_SCALE_GROUP_SIZE = 32;
constexpr MxInplaceTilingConfig MX_INPLACE_TILING_CONFIGS[] = {
    {8064, 5120, 12288, 256, 4096}, {5120, 4032, 12288, 256, 4096}, {5120, 1792, 3072, 256, 3072},
    {5120, 2048, 12288, 256, 4096}, {5120, 10240, 3072, 256, 3072}, {2112, 5120, 3072, 192, 3072},
    {3584, 5120, 3072, 256, 3072},
};
} // namespace

namespace optiling {

QuantBatchMatmulInplaceAddMXBasicAPITiling::QuantBatchMatmulInplaceAddMXBasicAPITiling(gert::TilingContext* context)
    : QuantBatchMatmulInplaceAddHelper<AdaptiveSlidingWindowMXBasicAPITiling>(context)
{
    Reset();
}

void QuantBatchMatmulInplaceAddMXBasicAPITiling::Reset()
{
    ResetInplaceTilingData(withoutBatchTilingData_);
    tilingDataSize_ = sizeof(QMMIA::QbmmiaWithoutBatchTilingData);
}

bool QuantBatchMatmulInplaceAddMXBasicAPITiling::IsCapable() { return IsMxQuant() && inputParams_.batchC == 1UL; }

const void* QuantBatchMatmulInplaceAddMXBasicAPITiling::GetTilingData() const { return &withoutBatchTilingData_; }

void QuantBatchMatmulInplaceAddMXBasicAPITiling::SetTilingData()
{
    AdaptiveSlidingWindowMXBasicAPITiling::SetTilingData();
    UpdateTilingData();
}

ge::graphStatus QuantBatchMatmulInplaceAddMXBasicAPITiling::DoLibApiTiling()
{
    auto ret = AdaptiveSlidingWindowMXBasicAPITiling::DoLibApiTiling();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    UpdateTilingData();
    return ge::GRAPH_SUCCESS;
}

uint64_t QuantBatchMatmulInplaceAddMXBasicAPITiling::GetKernelType() const
{
    return isAFullLoad_ ? TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI_WITHOUT_BATCH :
                          TPL_NO_VEC_EPILOGUE_WITH_MMAPI_WITHOUT_BATCH;
}

uint64_t QuantBatchMatmulInplaceAddMXBasicAPITiling::GetTilingKey() const
{
    return GET_TPL_TILING_KEY(static_cast<uint64_t>(inputParams_.transA), static_cast<uint64_t>(inputParams_.transB),
                              GetKernelType());
}

REGISTER_TILING_TEMPLATE_WITH_ARCH(QuantBatchMatmulInplaceAdd, QuantBatchMatmulInplaceAddMXBasicAPITiling,
                                   supportedNpuArch, MX_BASIC_API_TILING_PRIORITY);

void QuantBatchMatmulInplaceAddMXBasicAPITiling::UpdateTilingData()
{
    CopyV3WithoutBatchTilingData(AdaptiveSlidingWindowMXBasicAPITiling::withoutBatchTilingData_,
                                 withoutBatchTilingData_);
    ApplyTunedMxTiling();
    tilingDataSize_ = sizeof(QMMIA::QbmmiaWithoutBatchTilingData);
}

void QuantBatchMatmulInplaceAddMXBasicAPITiling::ApplyTunedMxTiling()
{
    auto& tiling = withoutBatchTilingData_;
    if (aicoreParams_.aicNum != TUNED_AIC_NUM || isAFullLoad_ || inputParams_.aDtype != ge::DT_FLOAT8_E4M3FN ||
        inputParams_.bDtype != ge::DT_FLOAT8_E4M3FN || tiling.baseM != TUNED_BASE_MN || tiling.baseN != TUNED_BASE_MN ||
        tiling.baseK != TUNED_BASE_K || tiling.kAL1 != TUNED_L1_K || tiling.kBL1 != TUNED_L1_K || tiling.dbL0C != 1 ||
        (tiling.nBufferNum != 2 && tiling.nBufferNum != TUNED_L1_BUFFER_NUM)) {
        return;
    }

    for (const auto& config : MX_INPLACE_TILING_CONFIGS) {
        if (tiling.m != config.m || tiling.n != config.n || tiling.k != config.k) {
            continue;
        }
        // FP8 A/B use three buffers; E8M0 scales retain two buffers. For these
        // tiles the front L1 region exceeds half of L1, so the regions are packed.
        const uint64_t abBytes = static_cast<uint64_t>(config.baseM + tiling.baseN) * TUNED_L1_K;
        const uint64_t scaleBytes = static_cast<uint64_t>(config.baseM + tiling.baseN) * config.scaleKL1 /
                                    MX_SCALE_GROUP_SIZE;
        const uint64_t usedL1Bytes = TUNED_L1_BUFFER_NUM * abBytes + 2 * scaleBytes;
        if (usedL1Bytes <= aicoreParams_.l1Size) {
            tiling.baseM = config.baseM;
            tiling.scaleKL1 = config.scaleKL1;
            tiling.nBufferNum = TUNED_L1_BUFFER_NUM;
        }
        return;
    }
}

} // namespace optiling
