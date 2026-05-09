/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/*!
 * \file fused_mul_apply_keras_momentum_tiling.cpp
 * \brief FusedMulApplyKerasMomentum tiling
 *
 * 策略:
 *   - 1D 连续切分 var 到 AIV cores，按 UB block 向上对齐。
 *   - 每核 slice 再按 ub_size / bytesPerElem 切 UB tile。
 *   - lr / momentum / x2 是 (1,) 标量 tensor，kernel Init 时直接从 GM 读，
 *     不进 TilingData。
 *   - use_nesterov 以 int32 形式下发；use_locking 是 op_proto 接口预留属性，
 *     kernel 层 no-op，但属性顺序须保持 (use_locking idx 0, use_nesterov idx 1)
 *     与 op_proto REG_OP 一致。
 *
 * Bytes-per-element 预算（与 fused_mul_apply_momentum 一致）:
 *   fp16/bf16 cast 路径: 5 IO * sizeof(T) + 6 fp32 staging * 4B
 *                       = 10 + 24 = 34 B/elem
 *   fp32 直接路径:        5 IO * 4B + 2 fp32 scratch * 4B = 28 B/elem
 */

#include <cstdint>
#include <cstring>
#include <algorithm>
#include <set>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/fused_mul_apply_keras_momentum_tiling_data.h"
#include "../op_kernel/fused_mul_apply_keras_momentum_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr size_t INPUT_IDX_VAR = 0;

// op_proto: ATTR(use_locking, Bool, false) idx 0; ATTR(use_nesterov, Bool, false) idx 1
constexpr size_t ATTR_IDX_USE_LOCKING  = 0;
constexpr size_t ATTR_IDX_USE_NESTEROV = 1;

constexpr uint32_t WS_SYS_SIZE = 0U;

struct PlatformResource {
    int64_t coreNum = 0;
    uint64_t ubSize = 0;
    int64_t ubBlockSize = 0;
};

static int64_t EstimateBytesPerElem(ge::DataType dtype)
{
    int64_t typeSize = (dtype == ge::DT_FLOAT) ? 4 : 2;
    bool isCastBranch = (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16);
    if (isCastBranch) {
        // 5 IO buffers x typeSize + 6 fp32 staging buffers x 4
        return 5 * typeSize + 6 * 4;
    }
    // fp32 direct: 5 IO + 2 fp32 scratch (gBuf, nesterovBuf) -> 7 x 4
    return 7 * 4;
}

static ge::graphStatus FetchPlatform(gert::TilingContext* context, PlatformResource& res)
{
    auto* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    res.coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(res.coreNum == 0,
                OP_LOGE(context, "FusedMulApplyKerasMomentum: coreNum is 0"),
                return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, res.ubSize);
    OP_CHECK_IF(res.ubSize == 0,
                OP_LOGE(context, "FusedMulApplyKerasMomentum: ubSize is 0"),
                return ge::GRAPH_FAILED);
    res.ubBlockSize = GetUbBlockSize(context);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus FetchAttrs(gert::TilingContext* context,
                                  FusedMulApplyKerasMomentumTilingData* td)
{
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    // use_locking 仅作接口对齐，kernel 不读
    const bool* useNesterovPtr = attrs->GetAttrPointer<bool>(ATTR_IDX_USE_NESTEROV);
    td->useNesterov = (useNesterovPtr != nullptr && *useNesterovPtr) ? 1 : 0;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ComputeSplit(gert::TilingContext* context, ge::DataType dtype,
                                    int64_t totalLength, const PlatformResource& res,
                                    FusedMulApplyKerasMomentumTilingData* td)
{
    int64_t typeSize = (dtype == ge::DT_FLOAT) ? 4 : 2;
    OP_CHECK_IF(typeSize == 0 || res.ubBlockSize == 0,
                OP_LOGE(context, "FusedMulApplyKerasMomentum: invalid typeSize/ubBlockSize"),
                return ge::GRAPH_FAILED);
    int64_t elemPerBlock = res.ubBlockSize / typeSize;
    OP_CHECK_IF(elemPerBlock == 0,
                OP_LOGE(context, "FusedMulApplyKerasMomentum: elemPerBlock is 0"),
                return ge::GRAPH_FAILED);

    int64_t blockLength = CeilAlign(CeilDiv(totalLength, res.coreNum), elemPerBlock);
    OP_CHECK_IF(blockLength == 0,
                OP_LOGE(context, "FusedMulApplyKerasMomentum: blockLength is 0"),
                return ge::GRAPH_FAILED);
    int64_t usedCoreNum = CeilDiv(totalLength, blockLength);
    int64_t lastBlockLength = totalLength - blockLength * (usedCoreNum - 1);
    if (lastBlockLength <= 0) lastBlockLength = blockLength;

    int64_t bytesPerElem = EstimateBytesPerElem(dtype);
    OP_CHECK_IF(bytesPerElem <= 0,
                OP_LOGE(context, "FusedMulApplyKerasMomentum: bytesPerElem=%ld invalid",
                        (long)bytesPerElem),
                return ge::GRAPH_FAILED);
    int64_t safeBytesPerElem = std::max<int64_t>(bytesPerElem, 1);
    int64_t maxTileElems = FloorAlign(static_cast<int64_t>(res.ubSize) / safeBytesPerElem,
                                      elemPerBlock);
    OP_CHECK_IF(maxTileElems <= 0,
                OP_LOGE(context, "FusedMulApplyKerasMomentum: maxTileElems=%ld invalid",
                        (long)maxTileElems),
                return ge::GRAPH_FAILED);

    int64_t tileLength = maxTileElems;
    if (tileLength > blockLength) tileLength = CeilAlign(blockLength, elemPerBlock);
    if (tileLength > maxTileElems) tileLength = maxTileElems;

    int64_t tileNum = CeilDiv(blockLength, tileLength);
    int64_t lastTileLength = blockLength - tileLength * (tileNum - 1);
    if (lastTileLength <= 0) lastTileLength = tileLength;

    int64_t lastBlockTileNum = CeilDiv(lastBlockLength, tileLength);
    int64_t lastBlockLastTileLength = lastBlockLength - tileLength * (lastBlockTileNum - 1);
    if (lastBlockLastTileLength <= 0) lastBlockLastTileLength = tileLength;

    td->totalLength             = totalLength;
    td->blockLength             = blockLength;
    td->lastBlockLength         = lastBlockLength;
    td->tileLength              = tileLength;
    td->tileNum                 = tileNum;
    td->lastTileLength          = lastTileLength;
    td->lastBlockTileNum        = lastBlockTileNum;
    td->lastBlockLastTileLength = lastBlockLastTileLength;
    td->usedCoreNum             = static_cast<int32_t>(usedCoreNum);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus FinalizeTiling(gert::TilingContext* context, ge::DataType dtype,
                                      uint32_t blockDim)
{
    size_t* workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
    workspaces[0] = WS_SYS_SIZE;
    context->SetBlockDim(blockDim);
    uint32_t dTypeVar = static_cast<uint32_t>(dtype);
    ASCENDC_TPL_SEL_PARAM(context, dTypeVar);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus FusedMulApplyKerasMomentumTilingFunc(gert::TilingContext* context)
{
    PlatformResource res;
    if (FetchPlatform(context, res) != ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;

    auto* td = context->GetTilingData<FusedMulApplyKerasMomentumTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, td);
    OP_CHECK_IF(memset_s(td, sizeof(FusedMulApplyKerasMomentumTilingData), 0,
                         sizeof(FusedMulApplyKerasMomentumTilingData)) != EOK,
                OP_LOGE(context, "FusedMulApplyKerasMomentum: memset tiling failed"),
                return ge::GRAPH_FAILED);

    auto varDesc = context->GetInputDesc(INPUT_IDX_VAR);
    OP_CHECK_NULL_WITH_CONTEXT(context, varDesc);
    ge::DataType dtype = varDesc->GetDataType();
    const std::set<ge::DataType> supported = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
    OP_CHECK_IF(supported.count(dtype) == 0,
                OP_LOGE(context, "FusedMulApplyKerasMomentum: unsupported dtype=%d",
                        static_cast<int>(dtype)),
                return ge::GRAPH_FAILED);

    auto varShape = context->GetInputShape(INPUT_IDX_VAR);
    OP_CHECK_NULL_WITH_CONTEXT(context, varShape);
    int64_t totalLength = varShape->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(totalLength < 0,
                OP_LOGE(context, "FusedMulApplyKerasMomentum: totalLength=%ld invalid",
                        (long)totalLength),
                return ge::GRAPH_FAILED);

    if (FetchAttrs(context, td) != ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;

    if (totalLength == 0) {
        OP_LOGI(context, "FusedMulApplyKerasMomentum: empty tensor, skip computation");
        return FinalizeTiling(context, dtype, 1U);
    }

    if (ComputeSplit(context, dtype, totalLength, res, td) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    OP_LOGI(context,
        "FusedMulApplyKerasMomentum Tiling: dtype=%d total=%ld block=%ld lastBlock=%ld "
        "tile=%ld tileNum=%ld lastTile=%ld lastBlockTileNum=%ld lastBlockLastTile=%ld "
        "cores=%d useNesterov=%d",
        (int)dtype, (long)td->totalLength, (long)td->blockLength, (long)td->lastBlockLength,
        (long)td->tileLength, (long)td->tileNum, (long)td->lastTileLength,
        (long)td->lastBlockTileNum, (long)td->lastBlockLastTileLength,
        (int)td->usedCoreNum, (int)td->useNesterov);

    return FinalizeTiling(context, dtype, static_cast<uint32_t>(td->usedCoreNum));
}

static ge::graphStatus TilingParseForFusedMulApplyKerasMomentum(
    [[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct FusedMulApplyKerasMomentumCompileInfo {};

IMPL_OP_OPTILING(FusedMulApplyKerasMomentum)
    .Tiling(FusedMulApplyKerasMomentumTilingFunc)
    .TilingParse<FusedMulApplyKerasMomentumCompileInfo>(TilingParseForFusedMulApplyKerasMomentum);

}  // namespace optiling
