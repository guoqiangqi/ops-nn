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
 * \file foreach_acos_tiling_arch35.cpp
 * \brief arch35 (ascend950/ascend350) tiling for foreach_acos.
 *        Uses the shared flat RegBase tiling (ForeachFlatRegbaseTiling::Build), which flattens
 *        the whole tensor list into one element range and sends it down in a single dispatch
 *        instead of issuing per-tensor descriptors.
 */

#include "log/log.h"
#include "util/math_util.h"
#include "util/platform_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../../op_kernel/arch35/foreach_acos_tiling_key.h"
#include "../../../foreach_utils/op_host/foreach_flat_regbase_validator.h"
#include "../../../foreach_utils/op_host/foreach_flat_regbase_tiling.h"

namespace optiling {

using namespace Ops::NN::OpTiling;

struct ForeachAcosCompileInfo {};

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static bool IsForeachAcosDtype(ge::DataType dtype)
{
    return dtype == ge::DT_FLOAT || dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16;
}

static ge::graphStatus ForeachAcosRegbaseTiling(gert::TilingContext* context)
{
    auto rawTiling = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, rawTiling);
    OP_CHECK_IF(rawTiling->GetCapacity() < sizeof(ForeachFlatTilingData),
                OP_LOGE(context, "tiling capacity[%zu] is smaller than ForeachFlatTilingData[%zu]",
                        rawTiling->GetCapacity(), sizeof(ForeachFlatTilingData)),
                return ge::GRAPH_FAILED);

    if (ForeachFlatRegbaseTiling::Build<1>(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    auto xDesc = context->GetDynamicInputDesc(0, 0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);
    ge::DataType xDtype = xDesc->GetDataType();

    uint64_t tilingKey = 0;
    if (xDtype == ge::DT_FLOAT) {
        tilingKey = GET_TPL_TILING_KEY(FOREACH_ACOS_TPL_SCH_MODE_FLOAT);
    } else if (xDtype == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(FOREACH_ACOS_TPL_SCH_MODE_FLOAT16);
    } else if (xDtype == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(FOREACH_ACOS_TPL_SCH_MODE_BF16);
    } else {
        OP_LOGE(context, "Unsupported x dtype");
        return ge::GRAPH_FAILED;
    }
    context->SetTilingKey(tilingKey);

    size_t* wsSizes = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, wsSizes);
    wsSizes[0] = 0;

    ForeachFlatTilingData* tiling = context->GetTilingData<ForeachFlatTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    uint64_t ubSize = 0;
    int64_t maxCoreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, maxCoreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo failed"), return ge::GRAPH_FAILED);

    constexpr uint64_t TILING_RESERVE_BYTES = 16384U;
    constexpr uint64_t TILE_VL_ELEMS = 64U;
    constexpr uint64_t BUFFER_COPIES = 4U; // BUFFER_DEPTH(2) * (one input flow + one output)
    uint64_t budget = ubSize > TILING_RESERVE_BYTES ? ubSize - TILING_RESERVE_BYTES : 0U;
    uint64_t storageBytes = (xDtype == ge::DT_FLOAT16 || xDtype == ge::DT_BF16) ? 2U : 4U;
    uint64_t maxTileElems = budget / (BUFFER_COPIES * storageBytes);
    maxTileElems = maxTileElems / TILE_VL_ELEMS * TILE_VL_ELEMS;
    OP_CHECK_IF(maxTileElems == 0U, OP_LOGE(context, "UB[%lu] is too small for one vector tile", ubSize),
                return ge::GRAPH_FAILED);
    if (static_cast<uint64_t>(tiling->tileElems) > maxTileElems) {
        tiling->tileElems = static_cast<uint32_t>(maxTileElems);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ForeachAcosTilingFunc(gert::TilingContext* context)
{
    if (ForeachFlatRegbaseValidation::ValidateHomogeneous<1>(context, IsForeachAcosDtype) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ForeachAcosRegbaseTiling(context);
}

static ge::graphStatus TilingParseForForeachAcos([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ForeachAcos).Tiling(ForeachAcosTilingFunc).TilingParse<ForeachAcosCompileInfo>(TilingParseForForeachAcos);

} // namespace optiling