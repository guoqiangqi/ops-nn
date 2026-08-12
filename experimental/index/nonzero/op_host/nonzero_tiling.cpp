/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
/*!
 * \file nonzero_tiling.cpp
 * \brief NonZero tiling — computes rowsPerCore, colsAlign, and workspace size
 */
#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../op_kernel/nonzero_tiling_data.h"
#include "../op_kernel/nonzero_tiling_key.h"

namespace optiling {

constexpr int64_t WS_PER_CORE = 8;  // 8 int32s per core workspace

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    uint32_t coreNum = 0;
    ascendcPlatform.GetCoreNum(coreNum);
    size_t usrSize = coreNum * WS_PER_CORE * sizeof(int32_t);
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = usrSize + sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus NonzeroTilingFunc(gert::TilingContext* context)
{
    NonzeroTilingData* tiling = context->GetTilingData<NonzeroTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(NonzeroTilingData), 0, sizeof(NonzeroTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    // ---------- 1. Platform ----------
    uint64_t ubSize;
    uint32_t coreNum = 0;
    auto plat = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    plat.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    coreNum = plat.GetCoreNum();

    // ---------- 2. Input shape → 2D ----------
    auto shapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, shapePtr);
    auto xShape = shapePtr->GetStorageShape();
    int64_t ndim = static_cast<int64_t>(xShape.GetDimNum());
    int64_t totalRows = static_cast<int64_t>(xShape.GetDim(0));
    int64_t cols = 1;
    for (int64_t d = 1; d < ndim; d++) {
        cols *= static_cast<int64_t>(xShape.GetDim(d));
    }

    // ---------- 3. Dtype flag ----------
    int32_t dtypeFlag = 0;
    auto descPtr = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, descPtr);
    auto dt = descPtr->GetDataType();
    switch (dt) {
        case ge::DT_FLOAT:   dtypeFlag = 0; break;
        case ge::DT_FLOAT16: dtypeFlag = 0; break;  // cast to fp32 on host
        case ge::DT_BF16:    dtypeFlag = 0; break;  // cast to fp32 on host
        case ge::DT_INT32:   dtypeFlag = 1; break;
        default: break;
    }

    // ---------- 4. Core assignment ----------
    uint32_t usedCoreNum = coreNum;
    if (static_cast<uint32_t>(totalRows) < coreNum && totalRows > 0) {
        usedCoreNum = static_cast<uint32_t>(totalRows);
    }
    if (usedCoreNum == 0) usedCoreNum = 1;
    int64_t rowsPerCore = (totalRows + usedCoreNum - 1) / usedCoreNum;

    // ---------- 5. Alignment ----------
    int64_t elemSize = 4;  // fp32 or int32
    int64_t colsAlign = ((cols * elemSize + 31) / 32) * 32 / elemSize;

    // ---------- 6. Write tiling ----------
    tiling->totalRows   = totalRows;
    tiling->cols        = cols;
    tiling->rowsPerCore = rowsPerCore;
    tiling->tileRows    = 1;
    tiling->colsAlign   = colsAlign;
    tiling->rowStride   = cols;  // contiguous after reshape
    tiling->dtypeFlag   = dtypeFlag;

    // ---------- 7. Workspace / blockDim ----------
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);
    context->SetBlockDim(usedCoreNum);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForNonzero([[maybe_unused]] gert::TilingParseContext* context)
{ return ge::GRAPH_SUCCESS; }

IMPL_OP_OPTILING(Nonzero).Tiling(NonzeroTilingFunc).TilingParse(NonzeroTilingParseForCompileInfo, TilingParseForNonzero);
} // namespace optiling
