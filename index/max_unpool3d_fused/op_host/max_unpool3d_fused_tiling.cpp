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
 * \file max_unpool3d_fused_tiling.cpp
 * \brief tiling: 行分核 + 输出 tile(2 的幂) 划分
 */
#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../op_kernel/max_unpool3d_fused_tiling_data.h"
#include "../op_kernel/max_unpool3d_fused_tiling_key.h"

namespace optiling {
using namespace Ops::NN::OpTiling;

constexpr uint32_t WS_SYS_SIZE = 512U;
constexpr uint32_t UPD_CHUNK = 8192U; // 与 kernel 一致
constexpr uint32_t UB_MARGIN = 8192U; // 预留余量
struct MaxUnpool3dFusedCompileInfo {};

static ge::graphStatus MaxUnpool3dFusedTilingFunc(gert::TilingContext* context)
{
    // 平台
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    int64_t coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);

    // shape: self/indices 末轴=k，前面所有维乘积=rows（支持 2D[rows,k] 或 3D[N,C,k]）
    auto selfShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, selfShape);
    auto ss = selfShape->GetStorageShape();
    int64_t nd = ss.GetDimNum();
    int64_t k = (nd >= 1) ? ss.GetDim(nd - 1) : 1;
    int64_t total = ss.GetShapeSize();
    int64_t rows = (k > 0) ? (total / k) : 0;

    // attr outLen = m
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* outLenPtr = attrs->GetAttrPointer<int64_t>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outLenPtr);
    int64_t m = *outLenPtr;
    OP_CHECK_IF(rows <= 0 || k <= 0 || m <= 0, OP_LOGE(context, "invalid shape rows=%ld k=%ld m=%ld", rows, k, m),
                return ge::GRAPH_FAILED);

    // value 位宽（self dtype）
    uint32_t vBytes = 0;
    ge::TypeUtils::GetDataTypeLength(context->GetInputDesc(0)->GetDataType(), vBytes);
    if (vBytes == 0)
        vBytes = 2;

    // tileLen: 在 UB 预算内取 2 的幂
    // UB = tile(tileLen*vBytes) + idxBuf(UPD_CHUNK*4) + valBuf(UPD_CHUNK*vBytes) + margin
    uint64_t budgetBytes = ubSize;
    uint64_t fixedBytes = (uint64_t)UPD_CHUNK * 4 + (uint64_t)UPD_CHUNK * vBytes + UB_MARGIN;
    uint64_t tileBytesMax = (budgetBytes > fixedBytes) ? (budgetBytes - fixedBytes) : (uint64_t)vBytes;
    uint64_t tileLenMax = tileBytesMax / vBytes;
    if (tileLenMax < 1)
        tileLenMax = 1;
    int64_t tileLen = 1;
    int64_t shift = 0;
    while ((tileLen * 2) <= (int64_t)tileLenMax) {
        tileLen *= 2;
        shift++;
    }
    int64_t numTiles = (m + tileLen - 1) / tileLen;

    // 每桶 FIFO 深度 D：numTiles*D*6 <= 24KB，16 的倍数，[16,64]
    int64_t fifoBudget = 24576;
    int64_t fifoDepth = fifoBudget / (numTiles * 6);
    fifoDepth = (fifoDepth / 16) * 16;
    if (fifoDepth < 16)
        fifoDepth = 16;
    if (fifoDepth > 64)
        fifoDepth = 64;
    // 每核 GM 桶区容量(条目数)：每桶 ceil(cnt,16)+16，最坏 k + 16*numTiles
    int64_t bktStride = k + 16 * numTiles;

    // 行分核
    int64_t usedCore = rows < coreNum ? rows : coreNum;
    if (usedCore < 1)
        usedCore = 1;
    int64_t rowsPerCore = rows / usedCore;
    int64_t frontCoreNum = rows % usedCore;

    // 写 tiling
    MaxUnpool3dFusedTilingData* tiling = context->GetTilingData<MaxUnpool3dFusedTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(MaxUnpool3dFusedTilingData), 0, sizeof(MaxUnpool3dFusedTilingData)) != EOK,
                OP_LOGE(context, "memset tiling failed"), return ge::GRAPH_FAILED);
    tiling->rows = rows;
    tiling->m = m;
    tiling->k = k;
    tiling->tileLen = tileLen;
    tiling->numTiles = numTiles;
    tiling->shift = shift;
    tiling->usedCoreNum = usedCore;
    tiling->frontCoreNum = frontCoreNum;
    tiling->rowsPerCore = rowsPerCore;
    tiling->fifoDepth = fifoDepth;
    tiling->bktStride = bktStride;

    context->SetBlockDim(usedCore);

    // workspace: GM 桶区(每核 bktStride 条目: int32 idx + int16 val) + 系统
    size_t* ws = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, ws);
    uint64_t bktBytes = (uint64_t)usedCore * (uint64_t)bktStride * (sizeof(int32_t) + sizeof(int16_t));
    ws[0] = WS_SYS_SIZE + bktBytes + ascendcPlatform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForMaxUnpool3dFused([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MaxUnpool3dFused)
    .Tiling(MaxUnpool3dFusedTilingFunc)
    .TilingParse<MaxUnpool3dFusedCompileInfo>(TilingParseForMaxUnpool3dFused);
} // namespace optiling
