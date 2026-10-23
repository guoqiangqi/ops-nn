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
 * \file l2_cache_transfer_tiling.cpp
 * \brief L2CacheTransfer Tiling 实现 (arch35 - Ascend950)
 *
 * 负责：
 *   1. 获取平台信息（UB 大小、AI Core 数量）
 *   2. 获取 addr/len 输入 shape（元素个数即搬运条目数）
 *   3. 读取 action/max 属性写入 TilingData（len > max 的截断在 kernel 内逐条目执行）
 *   4. 计算多核切分参数（blockFactor）和 UB 切分参数（ubFactor）
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/l2_cache_transfer_tiling_data.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::FloorAlign;
using Ops::Base::FloorDiv;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t BUFFER_NUM = 2;
constexpr int64_t INPUT_IDX_ADDR = 0;
constexpr int64_t INPUT_IDX_LEN = 1;
constexpr int64_t ATTR_IDX_ACTION = 0;
constexpr int64_t ATTR_IDX_MAX = 1;
constexpr int64_t UINT64_BYTE_SIZE = 8;
constexpr int64_t MAX_BURST_BYTE_SIZE = 65535;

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

static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, int64_t& totalNum, int64_t& action,
                                         int64_t& maxLen)
{
    auto addrInput = context->GetInputShape(INPUT_IDX_ADDR);
    OP_CHECK_NULL_WITH_CONTEXT(context, addrInput);
    auto lenInput = context->GetInputShape(INPUT_IDX_LEN);
    OP_CHECK_NULL_WITH_CONTEXT(context, lenInput);
    totalNum = addrInput->GetStorageShape().GetShapeSize();
    if (totalNum != lenInput->GetStorageShape().GetShapeSize()) {
        OP_LOGE(context, "L2CacheTransfer: addr and len shape size mismatch");
        return ge::GRAPH_FAILED;
    }

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* actionAttr = attrs->GetAttrPointer<int64_t>(ATTR_IDX_ACTION);
    OP_CHECK_NULL_WITH_CONTEXT(context, actionAttr);
    const int64_t* maxAttr = attrs->GetAttrPointer<int64_t>(ATTR_IDX_MAX);
    OP_CHECK_NULL_WITH_CONTEXT(context, maxAttr);
    action = *actionAttr;
    maxLen = *maxAttr;
    if (action != 0 && action != 1) {
        OP_LOGE(context, "L2CacheTransfer: invalid action %ld", action);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus L2CacheTransferTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    int64_t totalNum;
    int64_t action;
    int64_t maxLen;
    OP_CHECK_IF(GetShapeAttrsInfo(context, totalNum, action, maxLen) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetShapeAttrsInfo error"), return ge::GRAPH_FAILED);

    L2CacheTransferTilingData* tiling = context->GetTilingData<L2CacheTransferTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(L2CacheTransferTilingData), 0, sizeof(L2CacheTransferTilingData)) != EOK,
                OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    tiling->totalNum = totalNum;
    tiling->blockFactor = CeilDiv(totalNum, coreNum);
    tiling->action = action;
    tiling->maxLen = maxLen;

    int64_t ubCanUse = static_cast<int64_t>(ubSize);
    int64_t ubBlockSize = GetUbBlockSize(context);
    tiling->ubFactor = FloorAlign(FloorDiv(ubCanUse / UINT64_BYTE_SIZE, BUFFER_NUM), ubBlockSize);
    int64_t maxBurstFactor = FloorAlign(MAX_BURST_BYTE_SIZE / UINT64_BYTE_SIZE, ubBlockSize);
    if (tiling->ubFactor > maxBurstFactor) {
        tiling->ubFactor = maxBurstFactor;
    }
    if (maxLen > 0 && tiling->ubFactor > maxLen) {
        tiling->ubFactor = maxLen;
    }
    if (tiling->ubFactor <= 0) {
        OP_LOGE(context, "L2CacheTransfer: ubFactor is %ld after align, ubSize=%lu", tiling->ubFactor, ubSize);
        return ge::GRAPH_FAILED;
    }

    int64_t usedCoreNum = totalNum == 0 ? 1 : CeilDiv(totalNum, tiling->blockFactor);
    context->SetBlockDim(usedCoreNum);

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForL2CacheTransfer([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct L2CacheTransferCompileInfo {};

IMPL_OP_OPTILING(L2CacheTransfer)
    .Tiling(L2CacheTransferTilingFunc)
    .TilingParse<L2CacheTransferCompileInfo>(TilingParseForL2CacheTransfer);

} // namespace optiling
