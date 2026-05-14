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
 * \file dual_level_quant_batch_matmul_tiling_registry.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "dual_level_quant_batch_matmul_adaptive_sliding_window_tiling.h"
#include "dual_level_quant_batch_matmul_tiling_base.h"
#include "op_cache_tiling.h"
#include "platform/platform_infos_def.h"
#include "tiling/platform/platform_ascendc.h"
#include "error_util.h"

using Ops::NN::TilingPrepareForOpCache;
using Ops::NN::Optiling::TilingRegistry;

namespace {
// aiv和aic核数比例
constexpr uint32_t CORE_RATIO = 2U;
}  // namespace

namespace optiling {
using dual_level_quant_batch_matmul::DualLevelQuantBatchMatmulTilingASW;

// tiling模板查找的key
constexpr int32_t ASW_CUBE_BOUND_TEMPLATE = 0;
REGISTER_TILING_TEMPLATE("DualLevelQuantBatchMatmul", DualLevelQuantBatchMatmulTilingASW, ASW_CUBE_BOUND_TEMPLATE);

static ge::graphStatus DualLevelQuantBatchMatmulTilingFunc(gert::TilingContext* context)
{
    OP_LOGD("DualLevelQuantBatchMatmul TilingFunc called");
    OP_CHECK_IF(context == nullptr,
        OP_LOGE("DualLevelQuantBatchMatmul", "tilingContext is null"), return ge::GRAPH_FAILED);

    auto* compileInfoPtr = reinterpret_cast<const DualLevelQuantBatchMatmulCompileInfo*>(context->GetCompileInfo());
    OPS_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);
    NpuArch npuArch = compileInfoPtr->npuArch;
    if (npuArch != NpuArch::DAV_3510) {
        OP_LOGE(context->GetNodeName(), "Platform not supported");
        return ge::GRAPH_FAILED;
    }
    return TilingRegistry::GetInstance().DoTilingImpl(context);
}

static ge::graphStatus TilingParseForDualLevelQuantBatchMatmul(gert::TilingParseContext* context)
{
    OP_CHECK_IF(context == nullptr,
        OP_LOGE("DualLevelQuantBatchMatmul", "tilingParseContext is null"), return ge::GRAPH_FAILED);
    auto platformInfoPtr = context->GetPlatformInfo();
    // 在tilingParse获取不到GetPlatformInfo时，返回成功。会在之后的InitCompileInfo阶段设置compileInfo信息。
    if (platformInfoPtr == nullptr) {
        OP_LOGE(context->GetNodeName(), "platformInfoPtr is null");
        return ge::GRAPH_SUCCESS;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    auto compileInfoPtr = context->GetCompiledInfo<DualLevelQuantBatchMatmulCompileInfo>();
    OPS_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);

    compileInfoPtr->aivNum = ascendcPlatform.GetCoreNumAiv();
    compileInfoPtr->aicNum = ascendcPlatform.GetCoreNumAic();
    OP_CHECK_IF(
        compileInfoPtr->aicNum == 0,
        OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "aicNum", "0", ">0"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        compileInfoPtr->aivNum == 0,
        OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "aivNum", "0", ">0"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        compileInfoPtr->aivNum != CORE_RATIO * compileInfoPtr->aicNum,
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            context->GetNodeName(), "aicNum, aivNum",
            (std::to_string(compileInfoPtr->aicNum) + ", " + std::to_string(compileInfoPtr->aivNum)).c_str(),
            "aicNum:aivNum must be 1:2"),
        return ge::GRAPH_FAILED);

    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, compileInfoPtr->l1Size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, compileInfoPtr->l0cSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, compileInfoPtr->l0aSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, compileInfoPtr->l0bSize);
    compileInfoPtr->workspaceNum = ascendcPlatform.GetLibApiWorkSpaceSize();
    compileInfoPtr->npuArch = ascendcPlatform.GetCurNpuArch();

    TilingPrepareForOpCache(context);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(DualLevelQuantBatchMatmul)
    .Tiling(DualLevelQuantBatchMatmulTilingFunc)
    .TilingParse<optiling::DualLevelQuantBatchMatmulCompileInfo>(
        TilingParseForDualLevelQuantBatchMatmul); // 向框架注册入口函数
} // namespace optiling
