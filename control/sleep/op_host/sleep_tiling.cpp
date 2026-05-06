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
 * \file sleep_tiling.cpp
 * \brief Sleep operator tiling - passes cycles parameter to kernel
 */

#include "log/log.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "control/sleep/op_kernel/sleep_tiling_data.h"
#include "control/sleep/op_kernel/sleep_tiling_key.h"

namespace optiling {

constexpr uint32_t WS_SYS_SIZE = 0U;

struct SleepCompileInfo {
};

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SleepTilingFunc(gert::TilingContext* context)
{
    auto* attrs = context->GetAttrs();
    const int64_t* cyclesPtr = attrs->GetAttrPointer<int64_t>(0);
    OP_CHECK_IF(
        cyclesPtr == nullptr,
        OP_LOGE(context, "GetAttr cycles failed"),
        return ge::GRAPH_FAILED);
    int64_t cycles = *cyclesPtr;

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    SleepTilingData* tiling = context->GetTilingData<SleepTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    OP_CHECK_IF(
        memset_s(tiling, sizeof(SleepTilingData), 0, sizeof(SleepTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"),
        return ge::GRAPH_FAILED);

    tiling->cycles = cycles;

    context->SetBlockDim(1);

    uint64_t tilingKey = GET_TPL_TILING_KEY(SLEEP_TPL_SCH_MODE);
    context->SetTilingKey(tilingKey);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSleep([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Sleep).Tiling(SleepTilingFunc).TilingParse<SleepCompileInfo>(TilingParseForSleep);
} // namespace optiling
