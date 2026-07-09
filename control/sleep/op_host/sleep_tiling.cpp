/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sleep_tiling.cpp
 * \brief Sleep operator tiling — A5 SIMT cycle pass-through
 *
 * User semantic:  sleep(N) ⇒ wall time = N / AI_Core_freq seconds.
 *
 * A5 (Ascend 950): SIMT clock() returns core-cycle ticks in the same
 * domain as the user-supplied N.  Cycles are passed directly — no
 * conversion needed.  Other platforms are not yet supported.
 *
 * cycles 从 input tensor（INT64 标量）读取，而非属性。
 */

#include "log/log.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "platform/platform_info.h"
#include "tiling/platform/platform_ascendc.h"
#include "control/sleep/op_kernel/sleep_tiling_data.h"
#include "control/sleep/op_kernel/sleep_tiling_key.h"

namespace optiling {

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t CYCLES_UPPER_LIMIT = 100000000000LL; // 1e11 cycles, ~60s @ 1.6GHz

struct SleepCompileInfo {};

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SleepTilingFunc(gert::TilingContext* context)
{
    const gert::Tensor* cyclesTensor = context->GetInputTensor(0);
    OP_CHECK_IF(cyclesTensor == nullptr, OP_LOGE(context, "GetInputTensor cycles failed"), return ge::GRAPH_FAILED);

    const int64_t* cyclesPtr = cyclesTensor->GetData<int64_t>();
    OP_CHECK_IF(cyclesPtr == nullptr, OP_LOGE(context, "GetData cycles failed"), return ge::GRAPH_FAILED);
    int64_t cycles = *cyclesPtr;

    OP_CHECK_IF(cycles <= 0,
                OP_LOGE(context, "cycles must be positive, got: %ld", cycles),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(cycles > CYCLES_UPPER_LIMIT,
                OP_LOGE(context, "cycles exceeds upper limit %ld, got: %ld", CYCLES_UPPER_LIMIT, cycles),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    SleepTilingData* tiling = context->GetTilingData<SleepTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    OP_CHECK_IF(
        memset_s(tiling, sizeof(SleepTilingData), 0, sizeof(SleepTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    OP_CHECK_IF(platformInfo == nullptr, OP_LOGE(context, "GetPlatformInfo failed"), return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    auto socVersion = ascendcPlatform.GetSocVersion();

    int64_t kernelCycles = 0;
    if (socVersion == platform_ascendc::SocVersion::ASCEND950) {
        kernelCycles = cycles;
    } else {
        return ge::GRAPH_FAILED;
    }
    tiling->cycles = kernelCycles;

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
