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
 * \file weight_quant_batch_matmul_v2_asw_vc_tiling.cpp
 * \brief ASW-VC 模板 tiling：复用 ASW tiling 主体（baseM/baseN/baseK 搜索、L1/L0 预算、
 *        尾块与 batch 参数），差异点：
 *        1. B 侧反量化后为 fp16，L1/L0 估算口径与 ASW 的 aDtype 口径一致，无需修改；
 *        2. L1 预算不再为 per-channel scale 预留（scale 由 AIV 在 UB 消费）；
 *        3. groupSize 写入 tiling data，供 AIV 按 group 定位 scale；
 *        4. NZ 场景尾块重切分（mTailCnt/nTailCnt）无法保证 n 方向 16 对齐（NZ n1 块边界），
 *           v1 固定 1x1 不重切，避免 NZ 偏移越界（性能优化项，见设计文档 5.2/第 6 节）。
 */

#include "weight_quant_batch_matmul_v2_asw_vc_tiling.h"

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "../weight_quant_batch_matmul_v2_tiling_key.h"
#include "matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h"
#include "../../../op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h"

namespace optiling {
namespace weight_quant_batch_matmul_v2 {
namespace {
constexpr int32_t ASW_VC_PRIORITY = 10; // 介于 ITERBATCH(9) 与 ASW(11) 之间
constexpr int32_t FIX_SHIFT_VAL_LEN_A16W8 = 29;
constexpr int32_t FIX_SHIFT_VAL_LEN_A16W16 = 58;
constexpr int32_t FIX_SHIFT_VAL_MIN_F16XF16 = 34;
constexpr int32_t FIX_SHIFT_VAL_MAX_F16XF16 = 43;
}

// ASW-VC 仅承接 A16W4 pergroup：weight int4 FRACTAL_NZ + scale fp16 + 无转置
bool WeightQuantBatchMatmulV2TilingASWVC::IsCapable()
{
    if (matmulInfoPtr_->bDtype != ge::DT_INT4 || matmulInfoPtr_->bFormat != ge::FORMAT_FRACTAL_NZ ||
        matmulInfoPtr_->antiQuantType != QuantType::PER_GROUP ||
        matmulInfoPtr_->antiQuantScaleDtype != ge::DT_FLOAT16 || matmulInfoPtr_->transA || matmulInfoPtr_->transB) {
        OP_LOGI(opName_,
                "the ASW-VC template only supports A16W4 pergroup with FRACTAL_NZ weight, fp16 scale and no transpose");
        return false;
    }
    return true;
}

ge::graphStatus WeightQuantBatchMatmulV2TilingASWVC::InstantiateTilingData()
{
    if (vcTilingData_ == nullptr) {
        try {
            vcTilingData_ = std::make_unique<wqbmmv2_tiling::WeightQuantBatchMatmulV2ASWVCTilingDataParams>();
        } catch (std::bad_alloc&) {
            OP_LOGE(opName_, "tiling data memory allocation failed");
            return ge::GRAPH_FAILED;
        }
    }
    OP_TILING_CHECK(context_->GetRawTilingData()->GetCapacity() < vcTilingDataSize_,
                    OP_LOGE(opName_, "tiling data capacity %zu < actual tiling data size %zu",
                            context_->GetRawTilingData()->GetCapacity(), vcTilingDataSize_),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus WeightQuantBatchMatmulV2TilingASWVC::DoOpTiling()
{
    OP_LOGD(opName_, "DoOpTiling of ASW-VC tiling strategy.");
    OP_TILING_CHECK(InstantiateTilingData() == ge::GRAPH_FAILED,
                    OP_LOGE(opName_, "unable to get pointer of tiling data"), return ge::GRAPH_FAILED);

    // 复用 ASW tiling 主体：baseM/baseN/baseK/stepK/L1 buffer/滑窗参数等全部由基类完成
    // （基类使用自身的 ASWCustom tilingData_ 与 basicTiling_/runInfo_ 中间结果）
    OP_TILING_CHECK(WeightQuantBatchMatmulV2TilingASW::DoOpTiling() == ge::GRAPH_FAILED,
                    OP_LOGE(opName_, "failed to run ASW base tiling"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus WeightQuantBatchMatmulV2TilingASWVC::DoLibApiTiling()
{
    // 基类将 m/n/k/baseM/... 写入 ASWCustom tilingData_，随后平铺映射到 ASW-VC 结构
    OP_TILING_CHECK(WeightQuantBatchMatmulV2TilingASW::DoLibApiTiling() == ge::GRAPH_FAILED,
                    OP_LOGE(opName_, "failed to run ASW base lib api tiling"), return ge::GRAPH_FAILED);
    MapToVcTilingData();
    return ge::GRAPH_SUCCESS;
}

void WeightQuantBatchMatmulV2TilingASWVC::MapToVcTilingData()
{
    const auto* base = tilingData_.get();
    vcTilingData_->usedCoreNum = base->usedCoreNum;
    vcTilingData_->m = base->m;
    vcTilingData_->n = base->n;
    vcTilingData_->k = base->k;
    vcTilingData_->baseM = base->baseM;
    vcTilingData_->baseN = base->baseN;
    vcTilingData_->baseK = base->baseK;
    // NZ n1 块边界约束：尾块重切分无法保证 16 对齐，v1 固定不重切
    vcTilingData_->mTailCnt = 1;
    vcTilingData_->nTailCnt = 1;
    const int32_t a16w8Shift = static_cast<int32_t>(base->mmadParam);
    int32_t vcFixShift = FIX_SHIFT_VAL_LEN_A16W16 - (FIX_SHIFT_VAL_LEN_A16W8 - a16w8Shift);
    if (vcFixShift <FIX_SHIFT_VAL_MIN_F16XF16 || vcFixShift > FIX_SHIFT_VAL_MAX_F16XF16) {
        OP_LOGW(opName_, "asw-vc fixShiftVal %d converted from a16w8 shift %d is out of valid range [%d, %d], clamped for f16xf16 mmad", vcFixShift, a16w8Shift, FIX_SHIFT_VAL_MIN_F16XF16, FIX_SHIFT_VAL_MAX_F16XF16);
        vcFixShift = vcFixShift < FIX_SHIFT_VAL_MIN_F16XF16 ? FIX_SHIFT_VAL_MIN_F16XF16 : FIX_SHIFT_VAL_MAX_F16XF16;
    }
    vcTilingData_->mmadParam = static_cast<uint8_t>(vcFixShift);
    vcTilingData_->l1BufferNum = base->l1BufferNum;
    vcTilingData_->l0cDB = base->l0cDB;
    vcTilingData_->l2CacheDisable = base->l2CacheDisable;
    vcTilingData_->batchDimAll = base->batchDimAll;
    vcTilingData_->stepKa = base->stepKa;
    vcTilingData_->stepKb = base->stepKb;
    vcTilingData_->isBias = base->isBias;
    vcTilingData_->groupSize = static_cast<uint32_t>(matmulInfoPtr_->groupSize);
    vcTilingData_->batchA1 = base->batchA1;
    vcTilingData_->batchA2 = base->batchA2;
    vcTilingData_->batchA3 = base->batchA3;
    vcTilingData_->batchA4 = base->batchA4;
    vcTilingData_->batchB1 = base->batchB1;
    vcTilingData_->batchB2 = base->batchB2;
    vcTilingData_->batchB3 = base->batchB3;
    vcTilingData_->batchB4 = base->batchB4;
    vcTilingData_->batchC1 = base->batchC1;
    vcTilingData_->batchC2 = base->batchC2;
    vcTilingData_->batchC3 = base->batchC3;
    vcTilingData_->batchC4 = base->batchC4;
    vcTilingData_->biasWithBatch = base->biasWithBatch;

    std::cout << "==== WeightQuantBatchMatmulV2ASWVC TilingData ====" << std::endl;
    std::cout << "usedCoreNum: " << vcTilingData_->usedCoreNum << std::endl;
    std::cout << "m: " << vcTilingData_->m << ", n: " << vcTilingData_->n << ", k: " << vcTilingData_->k << std::endl;
    std::cout << "baseM: " << vcTilingData_->baseM << ", baseN: " << vcTilingData_->baseN
              << ", baseK: " << vcTilingData_->baseK << std::endl;
    std::cout << "mTailCnt: " << vcTilingData_->mTailCnt << ", nTailCnt: " << vcTilingData_->nTailCnt << std::endl;
    std::cout << "mmadParam: " << static_cast<uint32_t>(vcTilingData_->mmadParam) << std::endl;
    std::cout << "l1BufferNum: " << static_cast<uint32_t>(vcTilingData_->l1BufferNum)
              << ", l0cDB: " << static_cast<uint32_t>(vcTilingData_->l0cDB)
              << ", l2CacheDisable: " << static_cast<uint32_t>(vcTilingData_->l2CacheDisable) << std::endl;
    std::cout << "batchDimAll: " << vcTilingData_->batchDimAll << std::endl;
    std::cout << "stepKa: " << vcTilingData_->stepKa << ", stepKb: " << vcTilingData_->stepKb << std::endl;
    std::cout << "isBias: " << vcTilingData_->isBias << ", groupSize: " << vcTilingData_->groupSize << std::endl;
    std::cout << "batchA1: " << vcTilingData_->batchA1 << ", batchA2: " << vcTilingData_->batchA2
              << ", batchA3: " << vcTilingData_->batchA3 << ", batchA4: " << vcTilingData_->batchA4 << std::endl;
    std::cout << "batchB1: " << vcTilingData_->batchB1 << ", batchB2: " << vcTilingData_->batchB2
              << ", batchB3: " << vcTilingData_->batchB3 << ", batchB4: " << vcTilingData_->batchB4 << std::endl;
    std::cout << "batchC1: " << vcTilingData_->batchC1 << ", batchC2: " << vcTilingData_->batchC2
              << ", batchC3: " << vcTilingData_->batchC3 << ", batchC4: " << vcTilingData_->batchC4 << std::endl;
    std::cout << "biasWithBatch: " << vcTilingData_->biasWithBatch << std::endl;
    std::cout << "tilingKey: " << GetTilingKey() << ", tilingDataSize: " << vcTilingDataSize_ << std::endl;
    std::cout << "=================================================" << std::endl;
}

uint64_t WeightQuantBatchMatmulV2TilingASWVC::GetTilingKey() const
{
    uint64_t socVersionType = WQBMMV2_SOC_SUPPORT_MMAD_S8S4;
    uint64_t subSocVersionType = WQBMMV2_DEFAULT;
    uint64_t antiquantScenario = WQBMMV2_DEFAULT;
    // 反量化在 vector 核完成（ASW 为 FIXPIPE_ANTIQUANT），算法大类归 VECTOR_ANTIQUANT
    uint64_t algorithm = WQBMMV2_ALGO_VECTOR_ANTIQUANT;
    uint64_t subAlgorithm = WQBMMV2_SUB_ALGO_ASW_VC;
    uint64_t templateCustom = static_cast<uint64_t>(Mte2Configuration::MTE2_INNER_SIZE_512_BUF_NUM_2);
    uint64_t apiConstexpr = 0UL;
    bool transA = false; // 场景约束：int4 NZ pergroup 不支持转置（IsCapable 已保证）
    bool transB = false;
    uint64_t antiquantType = static_cast<uint64_t>(matmulInfoPtr_->antiQuantType);
    uint64_t quantType = static_cast<uint64_t>(QuantType::NONE);
    bool hasAntiquantOffset = matmulInfoPtr_->hasAntiQuantOffset;
    bool hasBias = matmulInfoPtr_->hasBias;
    bool isBiasFp32 = matmulInfoPtr_->biasDtype == ge::DT_FLOAT && matmulInfoPtr_->hasBias;
    bool isWeightNz = true;
    uint64_t tilingKey = GET_TPL_TILING_KEY(socVersionType, subSocVersionType, antiquantScenario, algorithm,
                                            subAlgorithm, templateCustom, apiConstexpr, transA, transB, antiquantType,
                                            quantType, hasAntiquantOffset, hasBias, isBiasFp32, isWeightNz);
    return tilingKey;
}

ge::graphStatus WeightQuantBatchMatmulV2TilingASWVC::PostTiling()
{
    OP_LOGD(opName_, "final tiling data size: %zu", vcTilingDataSize_);
    OP_TILING_CHECK(vcTilingDataSize_ % sizeof(uint64_t) != 0,
                    OP_LOGE(opName_, "tiling data size[%zu] is not aligned to 8", vcTilingDataSize_),
                    return ge::GRAPH_FAILED);
    errno_t ret = memcpy_s(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity(),
                           static_cast<const void*>(vcTilingData_.get()), vcTilingDataSize_);
    if (ret != EOK) {
        OP_LOGE(context_->GetNodeName(), "memcpy_s failed, ret=%d", ret);
        return ge::GRAPH_FAILED;
    }
    // 本平台每个 block 含 1 AIC + 1 AIV（MIX_AIC_1_1），blockDim 与 ASW 一致为 usedCoreNum 个 block
    context_->SetBlockDim(basicTiling_.usedCoreNum);
    context_->GetRawTilingData()->SetDataSize(vcTilingDataSize_);
    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE("WeightQuantBatchMatmulV2", WeightQuantBatchMatmulV2TilingASWVC, ASW_VC_PRIORITY);
} // namespace weight_quant_batch_matmul_v2
} // namespace optiling
