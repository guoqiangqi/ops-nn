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
 * \file weight_quant_batch_matmul_v2_asw_single_batch_tiling.cpp
 * \brief
 */

#include "weight_quant_batch_matmul_v2_asw_single_batch_tiling.h"

#include "../weight_quant_batch_matmul_v2_tiling_key.h"
#include "matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h"
#include "../../../op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h"

using namespace platform_ascendc;

namespace optiling {
namespace weight_quant_batch_matmul_v2 {
namespace {
constexpr int32_t ASW_SINGLE_BATCH_PRIORITY = 10;
// 与 kernel 侧 cmct QuantMode（quant_batch_matmul_constant.h）取值保持一致：
// host 一次算好 x2QuantMode，kernel 侧零换算
constexpr uint32_t X2_QUANT_MODE_PERTENSOR = 1;  // QuantMode::PERTENSOR_MODE
constexpr uint32_t X2_QUANT_MODE_PERCHANNEL = 2; // QuantMode::PERCHANNEL_MODE
constexpr uint32_t N_BUFFER_NUM = 2;             // A/B L1 双 buffer
} // namespace

bool WeightQuantBatchMatmulV2TilingAswSingleBatch::IsCapable()
{
    // supportMmadS8S4 为防御性检查：ArchNotSupportMmadS8S4 的 910B 分支会无列表遍历全部模板，避免误命中
    return compileInfoPtr_->supportMmadS8S4 && matmulInfoPtr_->batchX == 1UL && matmulInfoPtr_->batchWeight == 1UL;
}

ge::graphStatus WeightQuantBatchMatmulV2TilingAswSingleBatch::DoOpTiling()
{
    OP_LOGD(opName_, "DoOpTiling of ASW single batch tiling strategy.");
    OP_TILING_CHECK(InstantiateTilingData() == ge::GRAPH_FAILED,
                    OP_LOGE(opName_, "unable to get pointer of tiling data"), return ge::GRAPH_FAILED);

    // 滑窗分析与 L1 切分完全复用 ASW 基类，结果一致；无 batch 字段要填，不再调用 SetBatchParams()
    AnalyseSlidingWinInfo();
    CalL1Tiling();
    SetTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus WeightQuantBatchMatmulV2TilingAswSingleBatch::InstantiateTilingData()
{
    if (tilingData_ == nullptr) {
        try {
            // make_unique不会返回空指针，只会返回异常，无需在后面加空指针校验
            tilingData_ = std::make_unique<wqbmmv2_tiling::WeightQuantBatchMatmulV2AswCmctTilingData>();
        } catch (std::bad_alloc&) {
            OP_LOGE(opName_, "tiling data memory allocation failed");
            return ge::GRAPH_FAILED;
        }
    }
    OP_TILING_CHECK(context_->GetRawTilingData()->GetCapacity() < tilingDataSize_,
                    OP_LOGE(opName_, "tiling data capacity %zu < actual tiling data size %zu",
                            context_->GetRawTilingData()->GetCapacity(), tilingDataSize_),
                    return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

void WeightQuantBatchMatmulV2TilingAswSingleBatch::SetTilingData()
{
    tilingData_->mSize = matmulInfoPtr_->mSize;
    tilingData_->nSize = matmulInfoPtr_->nSize;
    tilingData_->kSize = matmulInfoPtr_->kSize;

    tilingData_->schParams.baseM = basicTiling_.baseM;
    tilingData_->schParams.baseN = basicTiling_.baseN;
    tilingData_->schParams.mTailTile = adaptiveWin_.mTailTile;
    tilingData_->schParams.nTailTile = adaptiveWin_.nTailTile;

    auto& wqTiling = tilingData_->wqTiling;
    wqTiling.x2QuantMode = matmulInfoPtr_->antiQuantType == QuantType::PER_CHANNEL ? X2_QUANT_MODE_PERCHANNEL :
                                                                                     X2_QUANT_MODE_PERTENSOR;
    wqTiling.kAL1 = basicTiling_.stepKa * basicTiling_.baseK;
    wqTiling.kBL1 = basicTiling_.stepKb * basicTiling_.baseK;
    wqTiling.nBufferNum = N_BUFFER_NUM;
    wqTiling.baseM = basicTiling_.baseM;
    wqTiling.baseN = basicTiling_.baseN;
    wqTiling.baseK = basicTiling_.baseK;
    wqTiling.isBias = matmulInfoPtr_->hasBias ? 1U : 0U;
    wqTiling.dbL0C = basicTiling_.dbL0c;
    wqTiling.shiftValue = shiftValue_;
    wqTiling.l2CacheDisable = static_cast<uint32_t>(SetDisableL2cache(basicTiling_.baseM,
                                                                       basicTiling_.stepKa * basicTiling_.baseK,
                                                                       basicTiling_.stepKb * basicTiling_.baseK,
                                                                       basicTiling_.baseN));

    OP_LOGI(opName_,
            "WeightQuantBatchMatmulV2AswCmctTilingData fields:\n"
            "  mSize=%llu, nSize=%llu, kSize=%llu\n"
            "  schParams: baseM=%lld, baseN=%lld, mTailTile=%lld, nTailTile=%lld\n"
            "  wqTiling: x2QuantMode=%u, kAL1=%u, kBL1=%u, nBufferNum=%u, baseM=%u, baseN=%u, baseK=%u, "
            "isBias=%u, dbL0C=%u, shiftValue=%u, l2CacheDisable=%u, reserved=%u",
            tilingData_->mSize, tilingData_->nSize, tilingData_->kSize,
            tilingData_->schParams.baseM, tilingData_->schParams.baseN, tilingData_->schParams.mTailTile,
            tilingData_->schParams.nTailTile,
            wqTiling.x2QuantMode, wqTiling.kAL1, wqTiling.kBL1, wqTiling.nBufferNum, wqTiling.baseM, wqTiling.baseN,
            wqTiling.baseK, wqTiling.isBias, wqTiling.dbL0C, wqTiling.shiftValue, wqTiling.l2CacheDisable,
            wqTiling.reserved);
}

ge::graphStatus WeightQuantBatchMatmulV2TilingAswSingleBatch::DoLibApiTiling()
{
    // 新 tiling 结构体不含 TCubeTiling，cmct kernel 所需字段已在 SetTilingData 中全部扁平化
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus WeightQuantBatchMatmulV2TilingAswSingleBatch::PostTiling()
{
    OP_LOGD(opName_, "final tiling data size: %zu", tilingDataSize_);
    OP_TILING_CHECK(tilingDataSize_ % sizeof(uint64_t) != 0,
                    OP_LOGE(opName_, "tiling data size[%zu] is not aligned to 8", tilingDataSize_),
                    return ge::GRAPH_FAILED);
    errno_t ret = memcpy_s(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity(),
                           reinterpret_cast<void*>(tilingData_.get()), tilingDataSize_);
    if (ret != EOK) {
        OP_LOGE(context_->GetNodeName(), "memcpy_s failed, ret=%d", ret);
        return ge::GRAPH_FAILED;
    }
    context_->SetBlockDim(basicTiling_.usedCoreNum);
    context_->GetRawTilingData()->SetDataSize(tilingDataSize_);
    return ge::GRAPH_SUCCESS;
}

uint64_t WeightQuantBatchMatmulV2TilingAswSingleBatch::GetTilingKey() const
{
    uint64_t socVersionType = WQBMMV2_SOC_SUPPORT_MMAD_S8S4;
    uint64_t subSocVersionType = WQBMMV2_DEFAULT;
    uint64_t antiquantScenario = WQBMMV2_DEFAULT;
    uint64_t algorithm = WQBMMV2_ALGO_FIXPIPE_ANTIQUANT;
    uint64_t subAlgorithm = static_cast<uint64_t>(OptimizationAlgorithmSubCategory::ASW_SINGLE_BATCH);
    uint64_t templateCustom = static_cast<uint64_t>(Mte2Configuration::MTE2_INNER_SIZE_512_BUF_NUM_2);
    uint64_t apiConstexpr = 0UL;
    bool transA = matmulInfoPtr_->transA;
    bool transB = matmulInfoPtr_->transB;
    uint64_t antiquantType = static_cast<uint64_t>(matmulInfoPtr_->antiQuantType);
    uint64_t quantType = static_cast<uint64_t>(matmulInfoPtr_->quantType);
    bool hasAntiquantOffset = matmulInfoPtr_->hasAntiQuantOffset;
    bool hasBias = matmulInfoPtr_->hasBias;
    bool isBiasFp32 = matmulInfoPtr_->biasDtype == ge::DT_FLOAT && matmulInfoPtr_->hasBias;
    bool isWeightNz = false;
    uint64_t tilingKey = GET_TPL_TILING_KEY(socVersionType, subSocVersionType, antiquantScenario, algorithm,
                                            subAlgorithm, templateCustom, apiConstexpr, transA, transB, antiquantType,
                                            quantType, hasAntiquantOffset, hasBias, isBiasFp32, isWeightNz);
    return tilingKey;
}
REGISTER_TILING_TEMPLATE("WeightQuantBatchMatmulV2", WeightQuantBatchMatmulV2TilingAswSingleBatch,
                         ASW_SINGLE_BATCH_PRIORITY);
} // namespace weight_quant_batch_matmul_v2
} // namespace optiling
