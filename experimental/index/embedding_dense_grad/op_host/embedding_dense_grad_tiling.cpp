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
 * \file embedding_dense_grad_tiling.cpp
 * \brief EmbeddingDenseGrad tiling，ascend310p（8 AI Core，无 DataCopyPad）
 *
 * 分核：按 grad 行均分，跨核同索引段由 GM SetAtomicAdd<float> 保证正确。
 * D%8==0 走 32B 对齐主路径；非对齐 D fallback 单核标量路径（正确性优先）。
 * scale_grad_by_freq=true（key 1）：counts workspace + 两次 SyncAll + 第二阶段 Muls(1/count)。
 */

#include <cstring>
#include "register/op_def_registry.h"
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/embedding_dense_grad_tiling_data.h"
#include "../op_kernel/embedding_dense_grad_tiling_key.h"

namespace optiling {

constexpr uint64_t BLOCK_ALIGN_FP32 = 8;   // 32B / sizeof(float)
constexpr uint64_t MAX_DIM_CHUNK = 4096;   // 单块最大列数（fp32 16KB）
constexpr uint64_t GRAD_BUF_ELEMS = 16384; // grad 批量缓冲 64KB
constexpr uint64_t IDX_PER_LOOP = 2048;
constexpr uint64_t SYNC_BYTES_PER_CORE = 32;

struct EmbeddingDenseGradCompileInfo {};

// 多核行切分 + UB 列块切分，结果写回 tiling，并设置 usedCoreNum。
static void ComputeRowDimSplit(EmbeddingDenseGradTilingData* tiling, uint64_t coreNumPlat, bool scaleGradByFreq)
{
    uint64_t coreNum;
    if (tiling->tailDim != 0 || tiling->gradRow == 0 || scaleGradByFreq) {
        // 非 32B 对齐 D：单核标量 fallback（正确性优先）；空 indices 也单核
        coreNum = 1;
        tiling->formerRowNum = tiling->gradRow;
        tiling->tailRowNum = tiling->gradRow;
        tiling->formerRowRepTime = 0;
        // 列块宽不要求对齐，仅限 UB 容量
        tiling->formerEmbeddingDim = (tiling->embeddingDim < MAX_DIM_CHUNK) ? tiling->embeddingDim : MAX_DIM_CHUNK;
        tiling->formerDimRepTime = tiling->embeddingDim / tiling->formerEmbeddingDim;
        tiling->tailEmbeddingDim = tiling->embeddingDim % tiling->formerEmbeddingDim;
        tiling->rowsPerLoop = 1;
    } else {
        coreNum = (tiling->gradRow < coreNumPlat) ? tiling->gradRow : coreNumPlat;
        tiling->formerRowNum = tiling->gradRow / coreNum + 1;
        tiling->tailRowNum = tiling->gradRow / coreNum;
        tiling->formerRowRepTime = tiling->gradRow % coreNum;
        tiling->formerEmbeddingDim = (tiling->embeddingDim < MAX_DIM_CHUNK) ? tiling->embeddingDim : MAX_DIM_CHUNK;
        tiling->formerDimRepTime = tiling->embeddingDim / tiling->formerEmbeddingDim;
        tiling->tailEmbeddingDim = tiling->embeddingDim % tiling->formerEmbeddingDim; // 8 对齐
        tiling->rowsPerLoop = GRAD_BUF_ELEMS / tiling->formerEmbeddingDim;
        if (tiling->rowsPerLoop == 0) {
            tiling->rowsPerLoop = 1;
        }
        if (tiling->formerEmbeddingDim >= MAX_DIM_CHUNK) {
            // 310P DataCopy of a full 64KB row batch can drop partial lanes on
            // the last row of a multi-row batch. Keep large-D copies row-wise.
            tiling->rowsPerLoop = 1;
        }
    }
    tiling->usedCoreNum = coreNum;
}

// scale 第二阶段 + workspace 长度。
static void ComputeScaleWorkspace(EmbeddingDenseGradTilingData* tiling, uint64_t coreNum, bool scaleGradByFreq)
{
    // coreNum 由 ComputeRowDimSplit 保证 >= 1；显式守卫除零，满足 G.EXP.22-CPP。
    if (coreNum == 0) {
        coreNum = 1;
    }
    // numWeights 按核均分，8 行对齐保证 DataCopy 偏移 32B 对齐
    uint64_t per = (tiling->numWeights + coreNum - 1) / coreNum;
    tiling->scaleWeightPerCore = (per + BLOCK_ALIGN_FP32 - 1) / BLOCK_ALIGN_FP32 * BLOCK_ALIGN_FP32;
    // workspace：counts (numWeights+8) fp32 + 同步区
    tiling->countWsLen =
        scaleGradByFreq ?
            (((tiling->numWeights + BLOCK_ALIGN_FP32 - 1) / BLOCK_ALIGN_FP32 + 1) * BLOCK_ALIGN_FP32) * sizeof(float) :
            0;
    tiling->syncWsLen = scaleGradByFreq ? coreNum * SYNC_BYTES_PER_CORE : 0;
}

// 选择 tiling key：scale / 近唯一索引快路径 / 默认。
static uint64_t SelectSchMode(const EmbeddingDenseGradTilingData* tiling, bool scaleGradByFreq)
{
    if (scaleGradByFreq) {
        return EDG_SCH_MODE_SCALE;
    }
    // UNIQUE fast path: aligned, no-scale, near-unique sorted indices (avg segment <= 2).
    // The kernel's per-row singleton early-out is compiled out unless this key is set,
    // so the scalar-bound common path keeps baseline cost.
    if (tiling->tailDim == 0 && tiling->gradRow > 0 && tiling->gradRow <= tiling->numWeights * 2) {
        return EDG_SCH_MODE_UNIQUE;
    }
    return EDG_SCH_MODE_DEFAULT;
}

// 解析 grad/sort_indices shape 与属性，校验后填入 tiling 基本字段。
static ge::graphStatus ParseInputsAndFillTiling(gert::TilingContext* context, EmbeddingDenseGradTilingData* tiling)
{
    auto gradShapePtr = context->GetInputShape(0);
    auto idxShapePtr = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradShapePtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, idxShapePtr);
    auto gradShape = gradShapePtr->GetStorageShape();
    auto idxShape = idxShapePtr->GetStorageShape();

    const size_t gradRank = gradShape.GetDimNum();
    OP_CHECK_IF(gradRank < 1, OP_LOGE(context, "grad rank < 1"), return ge::GRAPH_FAILED);
    const int64_t embeddingDim = gradShape.GetDim(gradRank - 1);
    OP_CHECK_IF(embeddingDim <= 0, OP_LOGE(context, "embeddingDim <= 0"), return ge::GRAPH_FAILED);
    const int64_t gradRow = idxShape.GetShapeSize();
    OP_CHECK_IF(
        gradRank >= 1 && gradShape.GetShapeSize() != gradRow * embeddingDim,
        OP_LOGE(context, "grad rows mismatch sort_indices size"), return ge::GRAPH_FAILED);

    const auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* numWeightsPtr = attrs->GetInt(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, numWeightsPtr);
    OP_CHECK_IF(*numWeightsPtr <= 0, OP_LOGE(context, "numWeights <= 0"), return ge::GRAPH_FAILED);
    const int64_t* paddingIdxPtr = attrs->GetInt(1);
    const bool* scalePtr = attrs->GetBool(2);
    const int64_t paddingIdx = (paddingIdxPtr != nullptr) ? *paddingIdxPtr : -1;
    const bool scaleGradByFreq = (scalePtr != nullptr) ? *scalePtr : false;

    tiling->gradRow = static_cast<uint64_t>(gradRow);
    tiling->numWeights = static_cast<uint64_t>(*numWeightsPtr);
    tiling->embeddingDim = static_cast<uint64_t>(embeddingDim);
    tiling->paddingIdx = paddingIdx;
    tiling->scaleGradByFreq = scaleGradByFreq ? 1 : 0;
    tiling->tailDim = static_cast<uint64_t>(embeddingDim) % BLOCK_ALIGN_FP32;
    tiling->alignedDim = static_cast<uint64_t>(embeddingDim) - tiling->tailDim;
    tiling->idxPerLoop = IDX_PER_LOOP;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus EmbeddingDenseGradTilingFunc(gert::TilingContext* context)
{
    EmbeddingDenseGradTilingData* tiling = context->GetTilingData<EmbeddingDenseGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(EmbeddingDenseGradTilingData), 0, sizeof(EmbeddingDenseGradTilingData)) != EOK,
        OP_LOGE(context, "memset tiling data failed"), return ge::GRAPH_FAILED);

    auto plat = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t coreNumPlat = plat.GetCoreNum();
    OP_CHECK_IF(coreNumPlat == 0, OP_LOGE(context, "platform core num is 0"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        ParseInputsAndFillTiling(context, tiling) != ge::GRAPH_SUCCESS, OP_LOGE(context, "parse inputs failed"),
        return ge::GRAPH_FAILED);
    const bool scaleGradByFreq = tiling->scaleGradByFreq != 0;

    ComputeRowDimSplit(tiling, coreNumPlat, scaleGradByFreq);
    const uint64_t coreNum = tiling->usedCoreNum;
    ComputeScaleWorkspace(tiling, coreNum, scaleGradByFreq);

    size_t* ws = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, ws);
    ws[0] = plat.GetLibApiWorkSpaceSize() + tiling->countWsLen + tiling->syncWsLen;

    context->SetBlockDim(coreNum);
    context->SetNeedAtomic(true);
    // 运行期选路径 → 模板 tiling key（GET_TPL_TILING_KEY 取编译期常量，匹配 kernel 模板实例化）。
    const uint64_t schMode = SelectSchMode(tiling, scaleGradByFreq);
    uint64_t tilingKey = GET_TPL_TILING_KEY(EDG_SCH_MODE_DEFAULT);
    if (schMode == EDG_SCH_MODE_SCALE) {
        tilingKey = GET_TPL_TILING_KEY(EDG_SCH_MODE_SCALE);
    } else if (schMode == EDG_SCH_MODE_UNIQUE) {
        tilingKey = GET_TPL_TILING_KEY(EDG_SCH_MODE_UNIQUE);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForEmbeddingDenseGrad([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(EmbeddingDenseGrad)
    .Tiling(EmbeddingDenseGradTilingFunc)
    .TilingParse<EmbeddingDenseGradCompileInfo>(TilingParseForEmbeddingDenseGrad);
} // namespace optiling
