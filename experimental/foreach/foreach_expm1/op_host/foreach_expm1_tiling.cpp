/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 */

/*!
 * \file foreach_expm1_tiling.cpp
 * \brief Tiling delegation to foreach_utils ForeachCommonTiling framework
 */

#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "foreach_tiling_def.h"
#include "foreach_tiling_common.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

// Compile info for tiling parse
struct ForeachExpm1CompileInfo {};

static ge::graphStatus TilingParseForForeachExpm1(gert::TilingParseContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ForeachExpm1TilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // Get runtime info
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    int64_t coreNum = ascendcPlatform.GetCoreNum();
    if (coreNum == 0 || ubSize == 0) {
        return ge::GRAPH_FAILED;
    }

    // Use ForeachCommonTiling framework
    ForeachCommonTiling tilingObject(context);
    // 0 = FLOAT32 code, with tiling codes: HALF=1, FLOAT=2, BF16=4, INT16=5, INT8=7, UINT8=8
    uint32_t dataTypeLen = 0;
    ge::TypeUtils::GetDataTypeLength(context->GetInputDesc(0)->GetDataType(), dataTypeLen);

    int32_t tilingCode = 0;
    switch (context->GetInputDesc(0)->GetDataType()) {
        case ge::DT_FLOAT16: tilingCode = 1; break;
        case ge::DT_FLOAT:   tilingCode = 2; break;
        case ge::DT_BF16:    tilingCode = 4; break;
        case ge::DT_INT16:   tilingCode = 5; break;
        case ge::DT_INT8:    tilingCode = 7; break;
        case ge::DT_UINT8:   tilingCode = 8; break;
        default: tilingCode = 0; break;
    }

    if (tilingObject.Init(tilingCode, 0) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (tilingObject.RunBigScalarKernelTiling() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // Set workspace size
    auto ascendcPlatform2 = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform2.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = sysWorkspaceSize;

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ForeachExpm1)
    .Tiling(ForeachExpm1TilingFunc)
    .TilingParse<ForeachExpm1CompileInfo>(TilingParseForForeachExpm1);

} // namespace optiling